import hashlib
from pathlib import Path

import pytest
import requests

from agriflood.data.download import download_file, file_hash

PAYLOAD = b"agriflood" * 5000


class FakeResponse:
    def __init__(self, data: bytes, status: int) -> None:
        self._data, self.status_code = data, status

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *a: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400 and self.status_code != 416:
            raise requests.HTTPError(str(self.status_code))

    def iter_content(self, n: int) -> list[bytes]:
        return [self._data[i : i + n] for i in range(0, len(self._data), n)]


class FakeSession:
    """Serves PAYLOAD, honouring Range; optionally fails the first call."""

    def __init__(self, fail_first: bool = False, honour_range: bool = True) -> None:
        self.calls = 0
        self.fail_first, self.honour_range = fail_first, honour_range

    def get(self, url: str, headers: dict[str, str], **kw: object) -> FakeResponse:
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise requests.ConnectionError("boom")
        rng = headers.get("Range")
        if rng and self.honour_range:
            start = int(rng.split("=")[1].rstrip("-"))
            return FakeResponse(PAYLOAD[start:], 206)
        return FakeResponse(PAYLOAD, 200)


def test_download_and_verify(tmp_path: Path) -> None:
    md5 = hashlib.md5(PAYLOAD).hexdigest()
    s = FakeSession()
    out = download_file("http://x/f", tmp_path / "f.bin", expected={"md5": md5}, session=s)  # type: ignore[arg-type]
    assert out.read_bytes() == PAYLOAD
    assert file_hash(out, "md5") == md5


def test_idempotent_second_call_skips_network(tmp_path: Path) -> None:
    s = FakeSession()
    d = tmp_path / "f.bin"
    download_file("http://x/f", d, session=s)  # type: ignore[arg-type]
    n = s.calls
    exp = {"sha256": hashlib.sha256(PAYLOAD).hexdigest()}
    download_file("http://x/f", d, expected=exp, session=s)  # type: ignore[arg-type]
    assert s.calls == n


@pytest.mark.parametrize("honour", [True, False])
def test_resume_partial_file(tmp_path: Path, honour: bool) -> None:
    d = tmp_path / "f.bin"
    d.with_suffix(".bin.part").write_bytes(PAYLOAD[:1234])
    s = FakeSession(honour_range=honour)
    download_file("http://x/f", d, session=s)  # type: ignore[arg-type]
    assert d.read_bytes() == PAYLOAD


def test_retry_after_failure(tmp_path: Path) -> None:
    s = FakeSession(fail_first=True)
    download_file("http://x/f", tmp_path / "f.bin", session=s, retries=3)  # type: ignore[arg-type]
    assert s.calls == 2


def test_checksum_mismatch_raises_and_removes(tmp_path: Path) -> None:
    d = tmp_path / "f.bin"
    with pytest.raises(ValueError):
        download_file("http://x/f", d, expected={"md5": "0" * 32}, session=FakeSession())  # type: ignore[arg-type]
    assert not d.exists()
