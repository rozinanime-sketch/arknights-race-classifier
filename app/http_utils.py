"""Request-body helpers shared by the authentication and prediction routes."""

from __future__ import annotations

from fastapi import Request, UploadFile
from starlette.datastructures import FormData
from starlette.formparsers import MultiPartException

from .errors import APIError


async def read_body_limited(
    request: Request,
    max_bytes: int,
    *,
    code: str = "payload_too_large",
    message: str = "Request body is too large",
) -> bytes:
    """Read a raw body while enforcing a hard byte limit."""
    data = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        data.extend(chunk)
        if len(data) > max_bytes:
            raise APIError(
                413,
                code,
                message,
                details={"max_bytes": max_bytes},
            )
    return bytes(data)


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file, reject oversize/empty input and close the handle."""
    try:
        declared_size = getattr(upload, "size", None)
        if isinstance(declared_size, int) and declared_size > max_bytes:
            raise APIError(
                413,
                "file_too_large",
                "Uploaded file exceeds the size limit",
                details={"max_bytes": max_bytes},
            )

        data = bytearray()
        while True:
            chunk = await upload.read(64 * 1024)
            if not chunk:
                break
            data.extend(chunk)
            if len(data) > max_bytes:
                raise APIError(
                    413,
                    "file_too_large",
                    "Uploaded file exceeds the size limit",
                    details={"max_bytes": max_bytes},
                )
        return bytes(data)
    finally:
        await upload.close()


async def parse_form_limited(
    request: Request,
    *,
    max_part_size: int,
    max_bytes: int | None = None,
    max_files: int = 2,
    max_fields: int = 8,
) -> FormData:
    """Parse multipart/urlencoded form data with a per-part limit.

    Starlette's default ``max_part_size`` is 1 MiB, which is smaller than our
    5 MiB file limit, so the parser must be called explicitly with a larger
    value.  Otherwise a valid 2 MiB image would be rejected before our own
    checks run.
    """
    try:
        return await request.form(
            max_files=max_files,
            max_fields=max_fields,
            max_part_size=max_part_size,
        )
    except MultiPartException as exc:
        text = str(exc).lower()
        if "exceeded" in text or "too large" in text or "maximum size" in text:
            raise APIError(
                413,
                "file_too_large",
                "Uploaded file exceeds the size limit",
                details={"max_bytes": max_bytes or max_part_size},
            ) from exc
        raise APIError(400, "invalid_multipart", "Malformed multipart body") from exc


def client_host(request: Request) -> str:
    if request.client is None:
        return "unknown"
    return request.client.host[:100]
