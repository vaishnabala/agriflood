import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from check_no_interview_notes import bad, main  # noqa: E402


def test_interview_notes_not_tracked() -> None:
    out = subprocess.run(
        ["git", "ls-files", "interview_notes"], capture_output=True, text=True, check=True, cwd=ROOT
    ).stdout
    assert out.strip() == ""


def test_interview_notes_is_git_ignored() -> None:
    r = subprocess.run(
        ["git", "check-ignore", "interview_notes/x.md"], capture_output=True, text=True, cwd=ROOT
    )
    assert r.returncode == 0


def test_hook_flags_notes_paths() -> None:
    assert bad(["interview_notes/a.md", "src/x.py", "interview_notes\\b.md"]) == [
        "interview_notes/a.md",
        "interview_notes\\b.md",
    ]
    assert main(["src/x.py"]) == 0
    assert main(["interview_notes/a.md"]) == 1
