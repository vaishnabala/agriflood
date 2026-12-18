"""Resumable, verified HTTP downloads (large public files are unreliable)."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import requests

CHUNK = 1 << 20


def file_hash(path: Path, algo: str = "sha256") -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def download_file(
    url: str,
    dest: Path,
    *,
    expected: dict[str, str] | None = None,
    retries: int = 5,
    timeout: float = 60.0,
    session: requests.Session | None = None,
) -> Path:
    """Download ``url`` to ``dest``, resuming a partial ``.part`` file with HTTP Range.

    ``expected`` maps a hashlib algorithm name to its hex digest, e.g. ``{"md5": "..."}``.
    A completed, verified file is not downloaded again (idempotent).
    """
    expected = expected or {}
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and _verify(dest, expected):
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    sess = session or requests.Session()
    last: Exception | None = None
    for attempt in range(retries):
        try:
            done = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={done}-"} if done else {}
            with sess.get(url, headers=headers, stream=True, timeout=timeout) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                mode = "ab" if r.status_code == 206 else "wb"  # 200 => server ignored Range
                with open(part, mode) as f:
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
            break
        except requests.RequestException as exc:
            last = exc
            time.sleep(min(2**attempt, 10))
    else:
        raise RuntimeError(f"download failed after {retries} attempts: {url}") from last
    part.replace(dest)
    if not _verify(dest, expected):
        dest.unlink()
        raise ValueError(f"checksum mismatch for {url}")
    return dest


def _verify(path: Path, expected: dict[str, str]) -> bool:
    return all(file_hash(path, algo) == digest.lower() for algo, digest in expected.items())
