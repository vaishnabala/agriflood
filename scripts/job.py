"""Run and watch detached jobs.

Usage: uv run python scripts/job.py start <name> -- <command...>
       uv run python scripts/job.py status <name>...
       uv run python scripts/job.py tail <name> [lines]
"""

import sys
from pathlib import Path

from agriflood.core import jobs


def main(argv: list[str]) -> None:
    cmd = argv[0]
    if cmd == "start":
        sep = argv.index("--")
        pid = jobs.start(argv[1], argv[sep + 1 :])
        print(f"started {argv[1]} pid {pid}; log {jobs.LOG_DIR / (argv[1] + '.log')}")
    elif cmd == "status":
        for name in argv[1:]:
            print(f"{name}: {jobs.status(name)}")
    elif cmd == "tail":
        lines = int(argv[2]) if len(argv) > 2 else 5
        text = Path(jobs.LOG_DIR / f"{argv[1]}.log").read_text(encoding="utf-8", errors="replace")
        print("\n".join(text.splitlines()[-lines:]))


if __name__ == "__main__":
    main(sys.argv[1:])
