"""The online copy of users' files, in an S3 bucket such as Neon's. Without BUCKET_NAME there is none."""

from collections.abc import Iterator
from functools import cache
from pathlib import Path
from typing import Any

from .config import settings


def is_used() -> bool:
    return bool(settings.bucket_name)


@cache
def client() -> Any:
    import boto3  # Only needed online.
    from botocore.config import Config

    needed = {
        "AWS_ENDPOINT_URL_S3": settings.aws_endpoint_url_s3,
        "AWS_REGION": settings.aws_region,
        "AWS_ACCESS_KEY_ID": settings.aws_access_key_id,
        "AWS_SECRET_ACCESS_KEY": settings.aws_secret_access_key,
    }
    if missing := [name for name, value in needed.items() if not value]:
        raise RuntimeError(f"BUCKET_NAME is set, but these are missing: {', '.join(missing)}")
    return boto3.client(
        "s3",
        endpoint_url=settings.aws_endpoint_url_s3,
        region_name=settings.aws_region,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        config=Config(
            s3={"addressing_style": "path"},
            retries={"mode": "standard", "total_max_attempts": 5},
            connect_timeout=10,
            read_timeout=60,
            # Newer checksums are not known to every S3 service.
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def check() -> None:
    """At startup, so that a wrong setting is noticed before anyone uploads a file."""
    client().head_bucket(Bucket=settings.bucket_name)


def put(key: str, path: Path) -> None:
    with path.open("rb") as file:
        client().put_object(Bucket=settings.bucket_name, Key=key, Body=file)


def exists(key: str) -> bool:
    from botocore.exceptions import ClientError

    try:
        client().head_object(Bucket=settings.bucket_name, Key=key)
    except ClientError as error:
        if error.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
            return False
        raise
    return True


def get(key: str, path: Path) -> bool:
    """False when there is no such file. A half-loaded file never gets the final name."""
    if not exists(key):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_name(path.name + ".new")
    client().download_file(settings.bucket_name, key, str(new))
    new.replace(path)
    return True


def delete(folder: str) -> None:
    """Deletes everything whose name starts with folder, which must end in a slash."""
    for keys in pages(folder):
        answer = client().delete_objects(
            Bucket=settings.bucket_name,
            Delete={"Objects": [{"Key": key} for key in keys], "Quiet": True},
        )
        if answer.get("Errors"):
            raise RuntimeError(f"{len(answer['Errors'])} files could not be deleted from the bucket")


def pages(folder: str) -> Iterator[list[str]]:
    listing = client().get_paginator("list_objects_v2")
    for page in listing.paginate(Bucket=settings.bucket_name, Prefix=folder):
        if keys := [item["Key"] for item in page.get("Contents", [])]:
            yield keys
