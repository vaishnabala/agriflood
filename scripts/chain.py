"""Run several commands one after another; stop at the first failure.

Usage: uv run python scripts/job.py start name -- python scripts/chain.py "cmd one" "cmd two"
"""

import shlex
import subprocess
import sys


def main(commands: list[str]) -> int:
    for text in commands:
        print(f"== {text}", flush=True)
        parts = shlex.split(text, posix=False)
        if parts[0] == "python":  # same interpreter as this script (the project venv)
            parts[0] = sys.executable
        code = subprocess.call(parts)
        if code != 0:
            print(f"== failed with exit code {code}", flush=True)
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
