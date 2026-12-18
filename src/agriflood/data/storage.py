"""S3-compatible object storage (MinIO locally) for analysis-ready COGs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import boto3
from botocore.client import Config
from botocore.exceptions import ClientError

BUCKET = "agriflood"


def make_client(**overrides: Any) -> Any:
    """S3 client from env: MINIO_ROOT_USER/PASSWORD and MINIO_PORT (see .env.example)."""
    port = os.environ.get("MINIO_PORT", "9000")
    kw: dict[str, Any] = {
        "endpoint_url": os.environ.get("S3_ENDPOINT_URL", f"http://localhost:{port}"),
        "aws_access_key_id": os.environ.get("MINIO_ROOT_USER", ""),
        "aws_secret_access_key": os.environ.get("MINIO_ROOT_PASSWORD", ""),
        "region_name": "us-east-1",
        "config": Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    }
    kw.update(overrides)
    return boto3.client("s3", **kw)


def ensure_bucket(client: Any, bucket: str = BUCKET) -> None:
    try:
        client.head_bucket(Bucket=bucket)
    except ClientError:
        client.create_bucket(Bucket=bucket)


def upload_file(client: Any, path: Path, key: str, bucket: str = BUCKET) -> bool:
    """Upload unless an object with the same key and size already exists. True if uploaded."""
    try:
        head = client.head_object(Bucket=bucket, Key=key)
        if head["ContentLength"] == path.stat().st_size:
            return False
    except ClientError:
        pass
    client.upload_file(str(path), bucket, key)
    return True


def s3_uri(key: str, bucket: str = BUCKET) -> str:
    return f"s3://{bucket}/{key}"
