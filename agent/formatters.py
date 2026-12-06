"""
Run the repository's code formatter on the files a fix edits (PROJECT_LOG 3.67).

Why: on demo day (3.65) a fix put a missing line back in the right place but
left a blank line above it, so the formatting check (gofmt) still failed and
both attempts were used up. A formatter does that last step exactly.

What runs:
    .go                      gofmt     always (Go has one standard format)
    .rs                      rustfmt   always (+ the repo's rustfmt.toml)
    .py                      black     only if the repository uses black
    .js .ts .css .json ...   prettier  only if the repository has a prettier
                                       config in a data format (JSON/YAML/TOML)
A formatter that is not installed is skipped. Inside GitHub Actions, black
and prettier are fetched when first needed (pip / npx).

Safety:
- Only the formatter's changes NEAR the lines the fix changed are used
  (within NEAR lines). A repository formatted with other settings would
  otherwise get unrelated lines rewritten in the fix.
- At most MAX_CHANGED lines may change; otherwise the fix is kept as it was.
- Any error, timeout or missing tool keeps the fix as it was.
- The formatter runs in an empty folder holding only the repository's
  formatter settings and the file, with no tokens or API keys in its
  environment. Settings that are code (prettier.config.js) are not used.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

NEAR = 3                    # formatter changes within this many lines of the fix
MAX_CHANGED = 20            # most lines the formatter may change in one file
TIMEOUT = 60                # seconds per formatter run
INSTALL_TIMEOUT = 180       # seconds to fetch black / prettier in GitHub Actions

PRETTIER_EXTS = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts",
                 ".css", ".scss", ".less", ".json", ".vue")
PRETTIER_CONFIGS = (".prettierrc", ".prettierrc.json", ".prettierrc.yaml",
                    ".prettierrc.yml", ".prettierrc.json5", ".prettierrc.toml")
_SECRET = re.compile(r"TOKEN|KEY|SECRET|PASS|AUTH|CREDENTIAL", re.I)
_installed: dict[str, list | None] = {}       # tool -> command, found once per run


def _clean_env() -> dict:
    """The environment without anything that looks like a secret."""
    return {k: v for k, v in os.environ.items() if not _SECRET.search(k)}


def _in_actions() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def _command(tool: str) -> list | None:
    """How to start a formatter, or None if it is not available."""
    if tool in _installed:
        return _installed[tool]
    cmd = None
    if shutil.which(tool):
        cmd = [tool]
    elif tool == "black" and _in_actions():
        try:
            subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                            "--disable-pip-version-check", "black"],
                           env=_clean_env(), capture_output=True, timeout=INSTALL_TIMEOUT,
                           check=True)
            cmd = [sys.executable, "-m", "black"]
        except (OSError, subprocess.SubprocessError):
            cmd = None
    elif tool == "prettier" and _in_actions() and shutil.which("npx"):
        cmd = ["npx", "--yes", "prettier@3"]
    _installed[tool] = cmd
    return cmd


def _rust_edition(cargo_toml: str | None) -> str:
    m = re.search(r'^\s*edition\s*=\s*"(\d{4})"', cargo_toml or "", re.M)
    return m.group(1) if m else "2021"


def plan(path: str, read_repo_file) -> dict | None:
    """Which formatter to use for this file and with which settings files.
    read_repo_file(name) -> text or None (a file at the repository root).
    Returns {"tool", "args", "configs": {name: text}} or None."""
    ext = Path(path).suffix.lower()
    if ext == ".go":
        return {"tool": "gofmt", "args": [], "configs": {}}
    if ext == ".rs":
        configs = {n: t for n in ("rustfmt.toml", ".rustfmt.toml")
                   if (t := read_repo_file(n)) is not None}
        edition = _rust_edition(read_repo_file("Cargo.toml"))
        return {"tool": "rustfmt", "args": ["--edition", edition, "--emit", "stdout"],
                "configs": configs}
    if ext == ".py":
        pyproject = read_repo_file("pyproject.toml")
        precommit = read_repo_file(".pre-commit-config.yaml") or ""
        if (pyproject and "[tool.black]" in pyproject) or "psf/black" in precommit:
            return {"tool": "black", "args": ["-q", "--stdin-filename", path, "-"],
                    "configs": {"pyproject.toml": pyproject} if pyproject else {}}
        return None
    if ext in PRETTIER_EXTS:
        configs = {n: t for n in PRETTIER_CONFIGS if (t := read_repo_file(n)) is not None}
        if not configs:
            package = read_repo_file("package.json")
            try:
                if package and "prettier" in json.loads(package):
                    configs = {"package.json": package}
            except ValueError:
                pass
        if not configs:
            return None
        ignore = read_repo_file(".prettierignore")
        if ignore is not None:
            configs[".prettierignore"] = ignore
        return {"tool": "prettier", "args": ["--stdin-filepath", path], "configs": configs}
    return None


def run_formatter(p: dict, text: str) -> str | None:
    """The formatted text, or None if the formatter is missing or failed."""
    cmd = _command(p["tool"])
    if not cmd:
        return None
    with tempfile.TemporaryDirectory(prefix="sh-format-") as tmp:
        for name, content in p["configs"].items():
            (Path(tmp) / name).write_text(content, encoding="utf-8")
        try:
            r = subprocess.run(cmd + p["args"], input=text.encode("utf-8"), cwd=tmp,
                               env=_clean_env(), capture_output=True, timeout=TIMEOUT)
        except (OSError, subprocess.SubprocessError):
            return None
    if r.returncode != 0 or not r.stdout:
        return None
    return r.stdout.decode("utf-8", errors="replace")


def _edited_lines(original: list[str], fixed: list[str]) -> set[int]:
    """Indexes of the lines in `fixed` that the fix changed (or next to a
    deletion)."""
    out: set[int] = set()
    sm = difflib.SequenceMatcher(None, original, fixed, autojunk=False)
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if j2 > j1:
            out.update(range(j1, j2))
        else:                               # lines deleted: mark both sides
            out.update({max(j1 - 1, 0), j1})
    return out


def keep_near_changes(original: str | None, fixed: str, formatted: str) -> tuple[str, int, int]:
    """Apply only the formatter's changes that touch or sit next to the fix.
    Returns (text, lines changed, changes left out because they were far)."""
    a = fixed.splitlines(keepends=True)
    b = formatted.splitlines(keepends=True)
    if original is None:                    # a new file: all of it is the fix
        edited = set(range(len(a) + 1))
    else:
        edited = _edited_lines(original.splitlines(keepends=True), a)
    out: list[str] = []
    changed = far = 0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out.extend(a[i1:i2])
            continue
        lo, hi = (i1, i2 - 1) if i2 > i1 else (i1 - 1, i1)
        if any(lo - NEAR <= e <= hi + NEAR for e in edited):
            out.extend(b[j1:j2])
            changed += max(i2 - i1, j2 - j1)
        else:
            out.extend(a[i1:i2])
            far += 1
    return "".join(out), changed, far


def format_edit(path: str, original: str | None, fixed: str, read_repo_file) -> dict:
    """Format one edited file.
    Returns {"content", "tool", "status", "lines"}; status is one of
    formatted | unchanged | not_used (no formatter for this file) |
    unavailable (missing or failed) | too_big | far_only."""
    p = plan(path, read_repo_file)
    if p is None:
        return {"content": fixed, "tool": None, "status": "not_used", "lines": 0}
    formatted = run_formatter(p, fixed)
    if formatted is None:
        return {"content": fixed, "tool": p["tool"], "status": "unavailable", "lines": 0}
    if formatted == fixed:
        return {"content": fixed, "tool": p["tool"], "status": "unchanged", "lines": 0}
    text, changed, far = keep_near_changes(original, fixed, formatted)
    if changed == 0:
        return {"content": fixed, "tool": p["tool"], "status": "far_only", "lines": 0,
                "far": far}
    if changed > MAX_CHANGED:
        return {"content": fixed, "tool": p["tool"], "status": "too_big", "lines": changed}
    return {"content": text, "tool": p["tool"], "status": "formatted", "lines": changed,
            "far": far}
