from collections.abc import Iterator
from pathlib import Path
from typing import Any

import boto3
import pytest
from moto import mock_aws

from agriflood.data.storage import ensure_bucket, s3_uri, upload_file


@pytest.fixture
def s3() -> Iterator[Any]:
    with mock_aws():
        yield boto3.client("s3", region_name="us-east-1")


def test_ensure_bucket_idempotent(s3: Any) -> None:
    ensure_bucket(s3, "bkt-test")
    ensure_bucket(s3, "bkt-test")
    assert [b["Name"] for b in s3.list_buckets()["Buckets"]] == ["bkt-test"]


def test_upload_skips_identical_and_reuploads_changed(s3: Any, tmp_path: Path) -> None:
    ensure_bucket(s3, "bkt-test")
    f = tmp_path / "x.tif"
    f.write_bytes(b"abc")
    assert upload_file(s3, f, "k/x.tif", "bkt-test") is True
    assert upload_file(s3, f, "k/x.tif", "bkt-test") is False
    f.write_bytes(b"abcdef")
    assert upload_file(s3, f, "k/x.tif", "bkt-test") is True
    assert s3.head_object(Bucket="bkt-test", Key="k/x.tif")["ContentLength"] == 6


def test_s3_uri() -> None:
    assert s3_uri("a/b.tif") == "s3://agriflood/a/b.tif"
