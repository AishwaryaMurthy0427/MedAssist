"""Run before every commit: fail on local-only files, data, big files or tool traces."""

import re
import subprocess
import sys
from pathlib import Path

LOCAL_ONLY = ("PROJECT_SPEC.md", "CLAUDE.md", "notes/", ".claude/")
MAX_BYTES = 5 * 1024 * 1024
TRACES = re.compile(r"Co-Authored-By|Generated with|Claude|Anthropic|AI-generated")
MARKETING = re.compile(
    r"comprehensive|robust|seamless|leverage|cutting-edge|state-of-the-art|powerful|streamline|delve",
    re.I,
)


def git(*args):
    out = subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def main():
    tracked = git("ls-files")
    staged = git("diff", "--cached", "--name-only")
    errors, warnings = [], []

    for path in tracked + staged:
        if path.startswith(LOCAL_ONLY) or path in LOCAL_ONLY:
            errors.append(f"local-only file is tracked or staged: {path}")

    self_path = Path(__file__).resolve()
    for path in staged:
        p = Path(path)
        if path.startswith("data/") or p.name == ".env":
            errors.append(f"not allowed in the repo: {path}")
        if not p.exists():
            continue
        if p.stat().st_size > MAX_BYTES:
            errors.append(f"larger than 5 MB: {path}")
        if p.resolve() == self_path:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if TRACES.search(text):
            errors.append(f"tool trace found in: {path}")
        if MARKETING.search(text):
            warnings.append(f"marketing word in: {path}")

    for w in warnings:
        print("warning:", w)
    for e in errors:
        print("error:", e)
    print("staged files:")
    for path in staged:
        print(" ", path)
    if not staged:
        print("  (none)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
