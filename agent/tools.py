"""
Feature 3 - Tools: the only things the LLM can do.

WHY TOOLS
    The LLM cannot touch GitHub or the disk. It can only ask for one of the
    functions below to be run. So this list IS the agent's set of abilities
    during an investigation: look at the log, look at the repository, and hand
    in a diagnosis. None of them changes anything; acting happens later, in
    code, after the guardrail.

    submit_diagnosis is how the LLM answers. Making the answer a tool call
    with typed fields (instead of free text to be parsed) means the result is
    always structured the same way.

Every tool returns text and never raises: an error comes back as "ERROR: ..."
so the LLM can react to it instead of the run crashing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from . import config
from .guardrail import apply_replacements, normalise_path

# Same noise removal as clean_and_anchor() in clean_and_label.py, applied to
# the WHOLE log instead of a 45-line window, so the LLM can look anywhere.
_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}T[\d:.]+Z")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def log_to_lines(raw_log: str) -> list[str]:
    lines = []
    for line in (raw_log or "").splitlines():
        line = _ANSI_RE.sub("", _TS_RE.sub("", line)).strip()
        if line:
            lines.append(line)
    return lines


@dataclass
class Context:
    """What the tools work on for one investigation."""
    log_lines: list = field(default_factory=list)
    gh: object = None                 # GitHubClient, or None in log-file mode
    ref: str | None = None            # commit / branch the files are read at
    files_read_full: set = field(default_factory=set)
    proposal: dict | None = None      # filled in by submit_diagnosis
    tree: list | None = None          # every file path at `ref`, once fetched
    read_counts: dict = field(default_factory=dict)   # whole-file reads per path
    coverage_warned: bool = False     # the one "another job also failed" reminder
    fitting_warned: bool = False      # the one "code bent to fit a test" question
    search_counts: dict = field(default_factory=dict)  # identical log searches
    job_name: str = ""                # the job being healed


class Replacement(BaseModel):
    old: str = Field(description="Text to replace, copied EXACTLY from the file "
                                 "(with its indentation). Must occur exactly once "
                                 "in the file; include neighbouring lines if needed. "
                                 "Prefer the smallest change - often ONE line.")
    new: str = Field(description="The text that takes its place (must differ "
                                 "from old; empty removes the text)")


class FileEdit(BaseModel):
    """One file to change. Give EITHER replacements OR content, not both."""
    path: str = Field(description="Repository-relative path, e.g. src/app.py")
    replacements: list[Replacement] = Field(
        default_factory=list,
        description="Preferred for an existing file: exact text replacements. "
                    "Works for files of any size.")
    content: str = Field(
        default="",
        description="Only for a NEW file, or a small file you read completely: "
                    "the COMPLETE new content of the file.")
    evidence: Literal["log", "code"] = Field(
        default="code",
        description="What backs this change. 'log': a line of the CI log shows "
                    "the problem this edit fixes (give log_lines). 'code': you "
                    "found it by reading the repository and no log line shows "
                    "it. Be honest: 'log' claims are checked against the log.")
    log_lines: str = Field(
        default="",
        description="For evidence='log': the log line numbers that show the "
                    "problem, e.g. '129-131' or '57, 212'.")
    why: str = Field(
        default="",
        description="One sentence: what is wrong in this file and how you know.")


def _cap(text: str, limit: int | None = None) -> str:
    limit = limit or config.MAX_TOOL_OUTPUT_CHARS
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated, {len(text) - limit} more characters]"


SKIP_DIRS = ("node_modules/", "vendor/", "target/", "build/", "dist/", ".git/",
             "__pycache__/", ".venv/", "venv/", ".gradle/", "bin/", "obj/")


ALSO_FAILED = re.compile(r"^===== ALSO FAILED IN THIS RUN: job '(.+?)'")


def other_job_sections(log_lines: list) -> list[tuple[str, int, int]]:
    """(job name, first line, last line) of each other failed job's log that
    was appended after the main log (1-based, as the tools number lines)."""
    starts = [(i + 1, m.group(1)) for i, line in enumerate(log_lines or [])
              if (m := ALSO_FAILED.match(str(line).strip()))]
    out = []
    for k, (start, name) in enumerate(starts):
        end = starts[k + 1][0] - 1 if k + 1 < len(starts) else len(log_lines)
        out.append((name, start, end))
    return out


def uncovered_jobs(ctx: Context, root_cause: str, explanation: str,
                   edits: list) -> list[tuple[str, int, int]]:
    """Other failed jobs that a fix_pr diagnosis neither names nor cites a log
    line of (3.59: cpp/scala hard fixed the test job and ignored lint)."""
    from .guardrail import parse_line_spec
    text = f"{root_cause} {explanation}".lower()
    cited = set()
    for e in edits:
        cited.update(parse_line_spec(str(e.get("log_lines") or ""), len(ctx.log_lines)))
        text += " " + str(e.get("why") or "").lower()
    missing = []
    for name, start, end in other_job_sections(ctx.log_lines):
        base = (ctx.job_name or "").split()[:1]
        if name.split()[:1] == base and base:   # a sibling of the healed job ("test",
            continue                            # "test (3.12)"): same failure, already the subject
        named = re.search(rf"\b{re.escape(name.lower())}\b", text) is not None
        if not named and not any(start <= n <= end for n in cited):
            missing.append((name, start, end))
    return missing


TEST_FITTING = re.compile(
    r"(?:as\s+|is\s+)?(?:expected|required|demanded)\s+by\s+(?:the\s+)?(?:unit\s+)?tests?"
    r"|to\s+(?:match|satisfy|fit|agree\s+with)\s+(?:the\s+)?(?:unit\s+)?tests?"
    r"|so\s+(?:that\s+)?the\s+tests?\s+pass", re.I)


def looks_like_test_path(path: str) -> bool:
    parts = str(path).lower().replace("\\", "/").split("/")
    return any(p in ("test", "tests", "spec", "specs", "__tests__") for p in parts[:-1]) \
        or any(w in parts[-1] for w in ("test", "spec"))


def fitted_to_test_edits(edits: list) -> list[tuple[str, str]]:
    """Edits to NON-test files that say they exist to satisfy a test
    (3.60: cpp medium twice invented "a 4% tax ... as expected by the tests"
    instead of correcting the test's wrong expected value). (path, phrase)."""
    found = []
    for e in edits:
        path = str(e.get("path") or "")
        if looks_like_test_path(path):
            continue
        texts = [str(e.get("why") or ""), str(e.get("content") or "")]
        texts += [str((r or {}).get("new") or "") for r in e.get("replacements") or []]
        for t in texts:
            m = TEST_FITTING.search(t)
            if m:
                found.append((path, m.group(0)))
                break
    return found


def repo_files(ctx: Context) -> list[str] | None:
    """Every file at ctx.ref (fetched once per investigation), without
    dependency and build folders. None if the client cannot list a tree."""
    if ctx.gh is None or not hasattr(ctx.gh, "list_tree"):
        return None
    if ctx.tree is None:
        try:
            paths = ctx.gh.list_tree(ctx.ref or "HEAD")
        except Exception:                            # noqa: BLE001
            return None
        ctx.tree = [p for p in paths
                    if not any(f"/{d}" in f"/{p}" for d in SKIP_DIRS)]
    return ctx.tree


def repo_map(ctx: Context, limit: int = 200) -> str | None:
    """The file list for the first message, so the model does not spend its
    steps walking folders (3.54)."""
    files = repo_files(ctx)
    if not files:
        return None
    shown = files[:limit]
    more = f"\n... and {len(files) - limit} more (use list_repo_files)" \
        if len(files) > limit else ""
    return "\n".join(shown) + more


def make_tools(ctx: Context) -> list:
    """Build the tool list bound to one investigation's context."""

    @tool
    def search_log(pattern: str, max_matches: int = 20) -> str:
        """Search the whole job log for a regular expression (case-insensitive).
        Returns matching lines with their line numbers."""
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)
        max_matches = max(1, min(int(max_matches), 50))
        hits = [f"{i}: {line[:400]}" for i, line in enumerate(ctx.log_lines, 1)
                if rx.search(line)]
        # 3.61: csharp medium ran search_log('LineTotal') eight times in a row.
        n = ctx.search_counts[pattern] = ctx.search_counts.get(pattern, 0) + 1
        note = (f"[You have now run this search {n} times in this investigation and "
                "the log has not changed. Use what you have: call submit_diagnosis.]\n"
                if n >= 3 else "")
        if not hits:
            return note + f"No lines match. The log has {len(ctx.log_lines)} lines."
        more = f"\n... {len(hits) - max_matches} more matches" if len(hits) > max_matches else ""
        return note + _cap("\n".join(hits[:max_matches]) + more)

    @tool
    def read_log_lines(start: int, end: int) -> str:
        """Read log lines start..end (1-based, inclusive, at most 120 lines)."""
        total = len(ctx.log_lines)
        start = max(1, int(start))
        end = min(total, int(end), start + 119)
        if start > total or end < start:
            return f"ERROR: nothing in that range. The log has {total} lines."
        return _cap("\n".join(f"{i}: {ctx.log_lines[i - 1][:400]}"
                              for i in range(start, end + 1)))

    @tool
    def list_repo_files(path: str = "") -> str:
        """List EVERY file under a repository folder, including all subfolders
        ("" is the whole repository)."""
        if ctx.gh is None:
            return "ERROR: no repository connected in this run."
        clean = normalise_path(path) if path.strip(" /.") else ""
        files = repo_files(ctx)
        if files is not None:
            prefix = clean.rstrip("/") + "/" if clean else ""
            under = [f for f in files if f.startswith(prefix)]
            if clean in files:
                return f"{clean} is a file; read it with read_repo_file."
            if not under:
                return f"ERROR: no folder {clean!r} in the repository."
            return _cap("\n".join(under[:300])
                        + (f"\n... and {len(under) - 300} more" if len(under) > 300 else ""))
        try:
            entries = ctx.gh.list_dir(clean, ref=ctx.ref)
        except Exception as e:                       # noqa: BLE001
            return f"ERROR: {e}"
        return _cap("\n".join(f"{e['type']:4s} {e['path']}" for e in entries[:300])
                    or "(empty directory)")

    def _fetch(path: str):
        """(clean path, text, error). The text of a file at the failing commit."""
        if ctx.gh is None:
            return "", None, "ERROR: no repository connected in this run."
        clean = normalise_path(path)
        if not clean:
            return "", None, f"ERROR: unacceptable path {path!r}"
        try:
            f = ctx.gh.get_file(clean, ref=ctx.ref)
        except Exception as e:                       # noqa: BLE001
            return clean, None, f"ERROR: {e}"
        if f is None:
            return clean, None, f"ERROR: {clean} does not exist."
        return clean, f["text"], None

    @tool
    def read_repo_file(path: str, start_line: int = 0, end_line: int = 0) -> str:
        """Read a file from the repository at the failing commit.

        Without start_line/end_line the whole file is returned if it is small
        enough; a large file returns its first part and its line count. Give
        start_line and end_line (1-based, inclusive) to read part of a file,
        for example the lines around the one named in a traceback.

        A first line in [square brackets] is a note from the tool, not part
        of the file."""
        clean, text, error = _fetch(path)
        if error:
            return error
        lines = text.splitlines(keepends=True)
        total = len(lines)
        start, end = int(start_line or 0), int(end_line or 0)
        if start <= 0 and end <= 0:
            if len(text) <= config.MAX_FILE_READ_CHARS:
                ctx.files_read_full.add(clean)       # may be replaced whole
                n = ctx.read_counts[clean] = ctx.read_counts.get(clean, 0) + 1
                if n >= 3:
                    # 3.57: ruby hard read the same two files 6 times in a row
                    # and ran out of steps. The content is the same; say so.
                    return (f"[You have now read {clean} {n} times in this "
                            "investigation and it has not changed. Use what you "
                            "have: call submit_diagnosis.]\n" + text)
                return text
            shown, size = 0, 0
            for line in lines:
                if size + len(line) > config.MAX_FILE_READ_CHARS:
                    break
                size, shown = size + len(line), shown + 1
            return (f"[{clean}: {total} lines, {len(text)} characters - too large "
                    f"to return whole. Below are lines 1-{shown}. Read other parts "
                    "with start_line and end_line. To change this file use "
                    "'replacements' in submit_diagnosis, not 'content'.]\n"
                    + "".join(lines[:shown]))
        start = max(1, start)
        end = min(total, end if end > 0 else start + config.MAX_FILE_READ_LINES - 1,
                  start + config.MAX_FILE_READ_LINES - 1)
        if start > total or end < start:
            return f"ERROR: nothing in that range. {clean} has {total} lines."
        part = "".join(lines[start - 1:end])
        if len(part) > config.MAX_FILE_READ_CHARS:
            return (f"ERROR: lines {start}-{end} of {clean} are more than "
                    f"{config.MAX_FILE_READ_CHARS} characters. Ask for fewer lines.")
        return f"[{clean} lines {start}-{end} of {total}]\n" + part

    @tool
    def submit_diagnosis(
        category: Literal["dependency", "flaky_infra", "lint_build",
                          "other_bot_infra", "test_failure", "config", "other"],
        root_cause: str,
        action: Literal["rerun", "fix_pr", "escalate"],
        explanation: str,
        file_edits: list[FileEdit] = Field(default_factory=list),
    ) -> str:
        """Hand in the final diagnosis and ONE proposed action. Call this
        exactly once, when the investigation is finished.

        category    : the kind of failure
        root_cause  : one or two sentences naming the actual cause
        action      : rerun (transient, no change needed), fix_pr (file edits),
                      or escalate (a human must handle it)
        explanation : the evidence, and for fix_pr what the change does
        file_edits  : for fix_pr only; one item per file. For an existing
                      file give 'replacements' (exact old text -> new text).
                      For a new file give 'content' (the complete file).
                      Every edit also says what backs it: evidence 'log'
                      (with log_lines) or 'code', and a one-sentence 'why'.
        """
        edits = [e.model_dump() if isinstance(e, BaseModel) else dict(e)
                 for e in (file_edits or [])]
        # Check replacements against the real file NOW, so a mis-quoted "old"
        # comes back as an error the LLM can correct. Without this, the
        # guardrail (which checks again, and is the authority) would turn a
        # one-character quoting slip straight into an escalation.
        if action == "fix_pr" and ctx.gh is not None:
            problems = []
            for e in edits:
                if not e.get("replacements"):
                    continue
                clean, text, error = _fetch(e.get("path", ""))
                if error:
                    problems.append(f"{e.get('path')}: {error}")
                    continue
                problems += [f"{clean}: {p}" for p in
                             apply_replacements(text, e["replacements"])[1]]
            if problems:
                return ("ERROR: the diagnosis was NOT accepted because an edit "
                        "cannot be applied:\n- " + "\n- ".join(problems)
                        + "\nRead the lines again, correct the edit and call "
                          "submit_diagnosis again, or escalate.")
            missing = [] if ctx.coverage_warned else \
                uncovered_jobs(ctx, root_cause, explanation, edits)
            if missing:
                ctx.coverage_warned = True               # asked once, never again
                jobs = "; ".join(f"'{n}' (log lines {a}-{b})" for n, a, b in missing)
                return ("ERROR: not accepted yet. This run ALSO FAILED in "
                        f"{jobs}, and your diagnosis neither names that job nor "
                        "cites any of its log lines. Read those lines. If that "
                        "job fails for a DIFFERENT reason, add its fix to the SAME "
                        "proposal; if your fix already makes it pass, say so in "
                        "the explanation. Then call submit_diagnosis again.")
            fitting = [] if ctx.fitting_warned else fitted_to_test_edits(edits)
            if fitting:
                ctx.fitting_warned = True                # asked once, never again
                where = "; ".join(f"{p} ('{w}')" for p, w in fitting)
                return ("ERROR: not accepted yet. Your change to " + where + " alters "
                        "the code's behaviour so that a test passes. First decide "
                        "whether the TEST is wrong: if the code does what its name, "
                        "comments and other tests say, correct the test's expected "
                        "value instead (that is allowed). Change the code only if "
                        "it is genuinely wrong - then say in the explanation where "
                        "the correct behaviour is specified - or escalate if you "
                        "cannot tell. Then call submit_diagnosis again.")
        ctx.proposal = {
            "category": category,
            "root_cause": root_cause,
            "action": action,
            "explanation": explanation,
            "file_edits": edits,
        }
        return "Diagnosis received."

    return [search_log, read_log_lines, list_repo_files, read_repo_file,
            submit_diagnosis]
