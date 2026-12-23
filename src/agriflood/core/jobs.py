"""Detached background jobs that survive the parent shell/session (Windows and POSIX).

``start`` launches a command with its own process group, stdout+stderr in ``logs/<name>.log`` and
the process id in ``logs/<name>.pid``. ``status`` reports running / finished / failed from the pid
and an ``<name>.exit`` file written by a tiny wrapper when the command ends.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parents[3] / "logs"
_WRAPPER = (
    "import subprocess, sys; "
    "code = subprocess.call(sys.argv[2:]); "
    "open(sys.argv[1], 'w').write(str(code))"
)


def _paths(name: str, log_dir: Path) -> tuple[Path, Path, Path]:
    return log_dir / f"{name}.log", log_dir / f"{name}.pid", log_dir / f"{name}.exit"


def pid_alive(pid: int) -> bool:
    if sys.platform == "win32":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True, check=False
        ).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def start(name: str, command: list[str], log_dir: Path = LOG_DIR) -> int:
    """Start ``command`` detached. Refuses to start a second job with the same name."""
    log, pidfile, exitfile = _paths(name, log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    if command[0] == "python":  # the interpreter running us (the venv), not whatever is on PATH
        command = [sys.executable, *command[1:]]
    if pidfile.exists() and not exitfile.exists() and pid_alive(int(pidfile.read_text())):
        raise RuntimeError(f"job {name!r} is already running (pid {pidfile.read_text()})")
    exitfile.unlink(missing_ok=True)
    flags = 0
    if sys.platform == "win32":
        flags = (
            subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
            | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
        )
    with open(log, "ab") as out:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", _WRAPPER, str(exitfile), *command],
            stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=flags, start_new_session=sys.platform != "win32", close_fds=True,
        )  # fmt: skip
    pidfile.write_text(str(proc.pid))
    return proc.pid


def status(name: str, log_dir: Path = LOG_DIR) -> str:
    log, pidfile, exitfile = _paths(name, log_dir)

    def finished() -> str | None:
        if not exitfile.exists():
            return None
        code = exitfile.read_text().strip()
        return "finished" if code == "0" else f"failed (exit {code})"

    if (done := finished()) is not None:
        return done
    if not pidfile.exists():
        return "unknown job"
    if pid_alive(int(pidfile.read_text())):
        return "running"
    # the job may have written its exit record and quit between the two checks above
    return finished() or "died without an exit record"
