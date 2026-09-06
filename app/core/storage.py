"""Where uploaded documents live.

Local disk is the default and is right for a single instance.  It stops being
right the moment there are two: a document stored by one replica does not exist
for the other, so the OCR worker cannot read what the API just wrote, and a
container restart loses everything that was not on a mounted volume.

``STORAGE_BACKEND=s3`` moves the bytes to any S3-compatible service (AWS S3,
MinIO, Cloudflare R2, DigitalOcean Spaces) so every process sees the same files.
Nothing above this module knows which one is in use — services deal in opaque
storage keys, and :func:`get_storage` decides where those keys resolve.

The ``boto3`` import is deferred so the local backend needs nothing installed,
matching how the OCR and LlamaParse stacks are handled.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from starlette.concurrency import run_in_threadpool

from app.config import Settings, get_settings
from app.exceptions import ServiceUnavailableError

logger = logging.getLogger(__name__)


class Storage(Protocol):
    """Somewhere to put document bytes, addressed by an opaque key."""

    name: str

    async def write(self, key: str, data: bytes) -> None: ...

    async def read(self, key: str) -> bytes:
        """Raises FileNotFoundError when the key does not exist."""
        ...

    async def delete(self, key: str) -> None:
        """Removes the object; succeeds whether or not it was there."""
        ...

    async def exists(self, key: str) -> bool: ...


class LocalStorage:
    """Files under ``UPLOAD_DIR``, keyed by their relative path.

    Single-instance only — see the module docstring.
    """

    name = "local"

    def __init__(self, root: str) -> None:
        self._root = Path(root).expanduser().resolve()

    def path(self, key: str) -> Path:
        """Absolute path of a key, refusing anything that escapes the root."""
        candidate = (self._root / key).resolve()
        # A key is built by this application, but it reaches the database and
        # could be tampered with there; a traversal must not read /etc/passwd.
        if self._root != candidate and self._root not in candidate.parents:
            raise ValueError(f"Storage key '{key}' escapes the upload root.")
        return candidate

    async def write(self, key: str, data: bytes) -> None:
        target = self.path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        await run_in_threadpool(target.write_bytes, data)

    async def read(self, key: str) -> bytes:
        target = self.path(key)
        if not target.is_file():
            raise FileNotFoundError(key)
        return await run_in_threadpool(target.read_bytes)

    async def delete(self, key: str) -> None:
        target = self.path(key)
        try:
            await run_in_threadpool(target.unlink, True)  # missing_ok=True
        except OSError:
            logger.warning("Could not remove %s from local storage.", target)

    async def exists(self, key: str) -> bool:
        return self.path(key).is_file()


class S3Storage:
    """Objects in an S3-compatible bucket, keyed by ``S3_PREFIX/<key>``.

    boto3 is synchronous, so every call runs in a worker thread rather than
    blocking the event loop.
    """

    name = "s3"

    def __init__(self, settings: Settings) -> None:
        if not settings.s3_bucket:
            raise ServiceUnavailableError("STORAGE_BACKEND=s3 but S3_BUCKET is not set.")
        self._bucket = settings.s3_bucket
        self._prefix = settings.s3_prefix.strip("/")
        self._settings = settings
        self._client: Any = None

    def _object_key(self, key: str) -> str:
        return f"{self._prefix}/{key}" if self._prefix else key

    def _s3(self) -> Any:
        if self._client is None:
            try:
                import boto3  # deferred: only the s3 backend needs it
            except ImportError as exc:
                raise ServiceUnavailableError(
                    "STORAGE_BACKEND=s3 needs boto3: pip install -r requirements.txt"
                ) from exc

            s = self._settings
            self._client = boto3.client(
                "s3",
                # Empty endpoint = real AWS; set it for MinIO, R2, Spaces.
                endpoint_url=s.s3_endpoint_url or None,
                region_name=s.s3_region or None,
                aws_access_key_id=s.s3_access_key_id or None,
                aws_secret_access_key=s.s3_secret_access_key or None,
            )
            logger.info(
                "S3 storage ready (bucket=%s, endpoint=%s).",
                self._bucket, s.s3_endpoint_url or "aws",
            )
        return self._client

    async def write(self, key: str, data: bytes) -> None:
        await run_in_threadpool(
            lambda: self._s3().put_object(Bucket=self._bucket, Key=self._object_key(key), Body=data)
        )

    async def read(self, key: str) -> bytes:
        def _get() -> bytes:
            client = self._s3()
            try:
                return client.get_object(Bucket=self._bucket, Key=self._object_key(key))["Body"].read()
            except client.exceptions.NoSuchKey as exc:
                raise FileNotFoundError(key) from exc

        return await run_in_threadpool(_get)

    async def delete(self, key: str) -> None:
        # S3 delete is idempotent: removing an absent key is not an error.
        await run_in_threadpool(
            lambda: self._s3().delete_object(Bucket=self._bucket, Key=self._object_key(key))
        )

    async def exists(self, key: str) -> bool:
        def _head() -> bool:
            client = self._s3()
            try:
                client.head_object(Bucket=self._bucket, Key=self._object_key(key))
                return True
            except Exception:
                return False

        return await run_in_threadpool(_head)


@lru_cache(maxsize=1)
def get_storage() -> Storage:
    """The configured storage backend, built once per process."""
    settings = get_settings()
    if settings.storage_backend == "s3":
        return S3Storage(settings)
    return LocalStorage(settings.upload_dir)


def reset_storage_cache() -> None:
    """Forgets the cached backend (tests change settings between cases)."""
    get_storage.cache_clear()
