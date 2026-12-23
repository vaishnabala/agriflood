import sys
import time
from pathlib import Path

from agriflood.core import jobs


def _wait(name: str, log_dir: Path, seconds: float = 20) -> str:
    end = time.time() + seconds
    while time.time() < end:
        s = jobs.status(name, log_dir)
        if s != "running":
            return s
        time.sleep(0.2)
    return "timeout"


def test_job_runs_detached_and_records_exit(tmp_path: Path) -> None:
    jobs.start("ok", [sys.executable, "-c", "print('hello from job')"], tmp_path)
    assert _wait("ok", tmp_path) == "finished"
    assert "hello from job" in (tmp_path / "ok.log").read_text()


def test_failure_is_reported_with_exit_code(tmp_path: Path) -> None:
    jobs.start("bad", [sys.executable, "-c", "raise SystemExit(3)"], tmp_path)
    assert _wait("bad", tmp_path) == "failed (exit 3)"


def test_second_start_while_running_is_refused(tmp_path: Path) -> None:
    jobs.start("slow", [sys.executable, "-c", "import time; time.sleep(5)"], tmp_path)
    try:
        jobs.start("slow", [sys.executable, "-c", "print(1)"], tmp_path)
    except RuntimeError as exc:
        assert "already running" in str(exc)
    else:
        raise AssertionError("expected refusal")
    assert _wait("slow", tmp_path) == "finished"


def test_python_means_the_current_interpreter(tmp_path: Path) -> None:
    jobs.start("exe", ["python", "-c", "import sys; print(sys.executable)"], tmp_path)
    assert _wait("exe", tmp_path) == "finished"
    assert Path(sys.executable).name in (tmp_path / "exe.log").read_text()
    assert (tmp_path / "exe.log").read_text().strip().lower() == sys.executable.lower()
