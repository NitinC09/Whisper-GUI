#!/usr/bin/env python3
# Fails when a file looks like it holds an API key or other secret. The
# repository never stores keys; this is the check that keeps it so.
#
#   scripts/check_secrets.py            every tracked file
#   scripts/check_secrets.py --staged   what is about to be committed
#   scripts/check_secrets.py FILE...    just these files
#
# It prints where something was found, never the value itself.
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "OpenAI or Anthropic key": r"sk-(?:ant-)?[A-Za-z0-9_-]{20,}",
    "GitHub token": r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}",
    "AWS access key": r"AKIA[0-9A-Z]{16}",
    "Google API key": r"AIza[0-9A-Za-z_-]{30,}",
    "Slack token": r"xox[baprs]-[A-Za-z0-9-]{10,}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "key assigned in code": r"(?i)(api[_-]?key|secret|token|password)[\"']?\s*[:=]\s*[\"'][A-Za-z0-9_\-/+]{20,}[\"']",
    "password in a URL": r"://[^/\s:@]+:[^/\s:@]+@",
}
# files that should never be tracked at all
FORBIDDEN = re.compile(r"(^|/)(settings\.ini|\.env(\..*)?|id_(rsa|ed25519)|.*\.(pem|key|p12|pfx))$")
SKIP = {"uv.lock"}
# a line that deliberately shows a fake example can say so
ALLOW = "secrets-check: ignore"


def files(args: list[str]) -> list[str]:
    if args == ["--staged"]:
        cmd = ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"]
    elif args:
        return args
    else:
        cmd = ["git", "ls-files"]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.split()


def scan(paths: list[str]) -> list[str]:
    problems = []
    for name in paths:
        if Path(name).name in SKIP:
            continue
        if FORBIDDEN.search(name):
            problems.append(f"{name}: a file of this kind must not be committed")
            continue
        try:
            text = Path(name).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if ALLOW in line:
                continue
            for label, pattern in PATTERNS.items():
                if re.search(pattern, line):
                    problems.append(f"{name}:{lineno}: looks like a {label}")
    return problems


def main() -> int:
    problems = scan(files(sys.argv[1:]))
    for p in problems:
        print(p, file=sys.stderr)
    if problems:
        print("\nKeys belong in the shell environment or the system keyring, "
              "never in the repository.", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
