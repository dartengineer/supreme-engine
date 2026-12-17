"""Where rendered documents (PDF, DOCX) are kept: one interface, two backends.

- LocalStorage: a folder on disk, for development and tests. Its download links point at /files/... and are
  signed with SECRET_KEY and expire, so they behave like S3's presigned URLs.
- S3Storage: the private S3 bucket created by Terraform (infra/s3.tf). Downloads use presigned URLs that
  expire after a few minutes, so files never stream through the API and the bucket stays private.

Pick one with STORAGE_BACKEND=local|s3. Keys look like users/{user_id}/applications/{app_id}/documents/
{doc_id}/{template}.{pdf|docx}, so every file sits under its owner's prefix.
"""
import hashlib
import hmac
import time
from functools import lru_cache
from pathlib import Path
from typing import Protocol
from urllib.parse import quote, urlencode

from app.config import settings


class StorageError(Exception):
    """Storage isn't reachable or refused the request. The message is safe to show to the user."""


class Storage(Protocol):
    def exists(self, key: str) -> bool: ...
    def save(self, key: str, data: bytes, content_type: str) -> None: ...
    def download_url(self, key: str, filename: str, content_type: str) -> str: ...
    def delete_prefix(self, prefix: str) -> None: ...


def document_key(user_id: int, app_id: int, doc_id: int, template: str, ext: str) -> str:
    return f"users/{user_id}/applications/{app_id}/documents/{doc_id}/{template}.{ext}"


def _check_key(key: str) -> str:
    if not key or key.startswith("/") or ".." in key.split("/") or "\\" in key:
        raise ValueError(f"Invalid storage key: {key!r}")
    return key


# ---------------------------------------------------------------- local folder

def _signature(key: str, expires: int, filename: str) -> str:
    message = f"{key}\n{expires}\n{filename}".encode()
    return hmac.new(settings.secret_key.encode(), message, hashlib.sha256).hexdigest()


def verify_local_link(key: str, expires: int, filename: str, sig: str) -> bool:
    return expires >= time.time() and hmac.compare_digest(_signature(key, expires, filename), sig)


class LocalStorage:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def path(self, key: str) -> Path:
        path = (self.root / _check_key(key)).resolve()
        if self.root not in path.parents:
            raise ValueError(f"Invalid storage key: {key!r}")
        return path

    def exists(self, key: str) -> bool:
        return self.path(key).is_file()

    def save(self, key: str, data: bytes, content_type: str) -> None:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def download_url(self, key: str, filename: str, content_type: str) -> str:
        expires = int(time.time()) + settings.download_url_expiry_seconds
        query = urlencode({"expires": expires, "filename": filename, "sig": _signature(key, expires, filename)})
        return f"/files/{quote(key)}?{query}"

    def delete_prefix(self, prefix: str) -> None:
        folder = self.path(prefix.rstrip("/"))
        if folder.is_dir():
            for file in sorted(folder.rglob("*"), reverse=True):
                file.unlink() if file.is_file() else file.rmdir()
            folder.rmdir()


# ---------------------------------------------------------------- S3

class S3Storage:
    def __init__(self, bucket: str, region: str, profile: str | None = None):
        import boto3
        from botocore.config import Config

        session = boto3.Session(profile_name=profile, region_name=region)
        # The regional endpoint matters for presigned URLs: on the global one (bucket.s3.amazonaws.com) S3 expects
        # us-east-1 signatures and rejects a URL signed for eu-west-1 ("the region 'eu-west-1' is wrong").
        self.client = session.client(
            "s3", region_name=region, endpoint_url=f"https://s3.{region}.amazonaws.com",
            config=Config(signature_version="s3v4", s3={"addressing_style": "virtual"}, retries={"mode": "standard"}),
        )
        self.bucket = bucket

    def _call(self, fn, **kwargs):
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            return fn(**kwargs)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            raise StorageError(f"Document storage refused the request ({code}).") from e
        except BotoCoreError as e:  # no credentials, expired SSO login, network
            raise StorageError("Document storage isn't reachable. If you're running locally, "
                               "sign in with: aws sso login --profile <your profile>") from e

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self._call(self.client.head_object, Bucket=self.bucket, Key=_check_key(key))
            return True
        except StorageError as e:
            cause = e.__cause__
            if isinstance(cause, ClientError) and cause.response.get("Error", {}).get("Code") in ("404", "NoSuchKey", "NotFound"):
                return False  # not stored yet
            raise

    def save(self, key: str, data: bytes, content_type: str) -> None:
        self._call(self.client.put_object, Bucket=self.bucket, Key=_check_key(key), Body=data,
                   ContentType=content_type)

    def download_url(self, key: str, filename: str, content_type: str) -> str:
        return self._call(
            self.client.generate_presigned_url, ClientMethod="get_object",
            Params={"Bucket": self.bucket, "Key": _check_key(key),
                    "ResponseContentDisposition": f'attachment; filename="{filename}"',
                    "ResponseContentType": content_type},
            ExpiresIn=settings.download_url_expiry_seconds,
        )

    def delete_prefix(self, prefix: str) -> None:
        # Deletes the current files. In a versioned bucket the old versions stay until the lifecycle rule
        # expires them (90 days), which leaves time to recover from a mistaken delete.
        paginator = self.client.get_paginator("list_objects_v2")
        for page in self._call(paginator.paginate, Bucket=self.bucket, Prefix=_check_key(prefix)):
            objects = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if objects:
                self._call(self.client.delete_objects, Bucket=self.bucket, Delete={"Objects": objects})


@lru_cache(maxsize=1)
def get_storage() -> Storage:
    if settings.storage_backend == "s3":
        if not settings.s3_bucket:
            raise StorageError("STORAGE_BACKEND is s3 but S3_BUCKET isn't set.")
        return S3Storage(settings.s3_bucket, settings.aws_region, settings.aws_profile)
    return LocalStorage(settings.local_storage_dir)
