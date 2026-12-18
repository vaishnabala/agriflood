"""Fail if any given path (or any tracked path) is under interview_notes/."""

import subprocess
import sys


def bad(paths: list[str]) -> list[str]:
    return [p for p in paths if p.replace("\\", "/").startswith("interview_notes/")]


def main(argv: list[str]) -> int:
    paths = (
        argv
        or subprocess.run(
            ["git", "ls-files"], capture_output=True, text=True, check=True
        ).stdout.splitlines()
    )
    offenders = bad(paths)
    if offenders:
        print("Private interview notes must never be committed:", *offenders, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
