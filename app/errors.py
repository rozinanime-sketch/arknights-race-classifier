"""A single error envelope for every failure returned by the API."""

from __future__ import annotations

import logging
import re
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("app.errors")

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) and value else "unknown"


def valid_request_id(value: str | None) -> str | None:
    """Accept only a short, log-safe client supplied request id."""
    if value is None:
        return None
    value = value.strip()
    return value if _REQUEST_ID_RE.fullmatch(value) else None


def error_body(
    *,
    code: str,
    message: str,
    status_code: int,
    request_id_value: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the error envelope used by both handlers and middleware."""
    return {
        "error": {
            "code": code,
            "message": message,
            "status": status_code,
            "request_id": request_id_value,
            "details": details or {},
        }
    }


def make_error_response(
    request: Request,
    *,
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = error_body(
        code=code,
        message=message,
        status_code=status_code,
        request_id_value=request_id(request),
        details=details,
    )
    response_headers = {"X-Request-ID": request_id(request)}
    if headers:
        response_headers.update(headers)
    return JSONResponse(status_code=status_code, content=body, headers=response_headers)


class APIError(Exception):
    """An expected, client-facing error."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details or {}
        self.headers = headers or {}

    def to_response(self, request: Request) -> JSONResponse:
        return make_error_response(
            request,
            status_code=self.status_code,
            code=self.code,
            message=self.message,
            details=self.details,
            headers=self.headers,
        )


def _http_error_code(status_code: int) -> str:
    return {
        400: "bad_request",
        401: "unauthorized",
        403: "forbidden",
        404: "not_found",
        405: "method_not_allowed",
        409: "conflict",
        413: "payload_too_large",
        415: "unsupported_media_type",
        422: "validation_error",
        429: "rate_limited",
        500: "internal_error",
        503: "service_unavailable",
    }.get(status_code, "http_error")


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def _api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        return exc.to_response(request)

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Do not echo the submitted value: it can contain user data.
        errors = []
        for item in exc.errors():
            loc = ".".join(str(part) for part in item.get("loc", ()))
            errors.append(
                {
                    "location": loc,
                    "message": item.get("msg", "invalid value"),
                    "type": item.get("type", "value_error"),
                }
            )
        return make_error_response(
            request,
            status_code=422,
            code="validation_error",
            message="Request validation failed",
            details={"errors": errors},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        message = exc.detail if isinstance(exc.detail, str) else "HTTP error"
        if exc.status_code == 404:
            message = "Endpoint not found"
        elif exc.status_code == 405:
            message = "Method not allowed"
        return make_error_response(
            request,
            status_code=exc.status_code,
            code=_http_error_code(exc.status_code),
            message=message,
            headers=dict(exc.headers or {}),
        )

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "unhandled_exception",
            extra={"event": "unhandled_exception", "request_id": request_id(request)},
        )
        return make_error_response(
            request,
            status_code=500,
            code="internal_error",
            message="Internal server error",
        )
