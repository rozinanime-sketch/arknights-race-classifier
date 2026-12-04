"""JWT authentication with SQLite users, refresh rotation and jti revocation."""

from __future__ import annotations

import hmac
import json
import logging
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from fastapi import APIRouter, Depends, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import ExpiredSignatureError, InvalidTokenError

from .auth_store import AuthStore, UserRecord
from .errors import APIError
from .http_utils import client_host, parse_form_limited, read_body_limited
from .metrics import record_auth_failure, record_rate_limited
from .rate_limit import RateLimiter
from .schemas import ErrorResponse, TokenResponse

logger = logging.getLogger("app.auth")

router = APIRouter(tags=["auth"])
bearer_scheme = HTTPBearer(
    auto_error=False,
    description="JWT obtained from POST /auth/token",
)

_WWW_AUTHENTICATE = {"WWW-Authenticate": 'Bearer realm="api"'}


@dataclass(frozen=True, slots=True)
class CurrentUser:
    id: int
    username: str
    jti: str
    expires_at: int


def _store(request: Request) -> AuthStore:
    store = getattr(request.app.state, "auth_store", None)
    if store is None:
        raise APIError(503, "auth_unavailable", "Authentication store is not ready")
    return store


def _access_token(user: UserRecord, request: Request) -> tuple[str, int, str, int]:
    settings = request.app.state.settings
    now = datetime.now(UTC)
    expires_in = settings.jwt_expire_minutes * 60
    expires_at = int(now.timestamp()) + expires_in
    jti = uuid.uuid4().hex
    payload: dict[str, Any] = {
        "sub": user.username,
        "uid": user.id,
        "iss": settings.jwt_issuer,
        "iat": now,
        "exp": now + timedelta(seconds=expires_in),
        "jti": jti,
        "type": "access",
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, expires_in, jti, expires_at


def _refresh_token(user: UserRecord, request: Request) -> tuple[str, int, str, int]:
    settings = request.app.state.settings
    now = datetime.now(UTC)
    expires_at = int(now.timestamp()) + settings.refresh_token_expire_seconds
    jti = uuid.uuid4().hex
    payload: dict[str, Any] = {
        "sub": user.username,
        "uid": user.id,
        "iss": settings.jwt_issuer,
        "iat": now,
        "exp": now + timedelta(seconds=settings.refresh_token_expire_seconds),
        "jti": jti,
        "type": "refresh",
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, settings.refresh_token_expire_seconds, jti, expires_at


async def _issue_tokens(user: UserRecord, request: Request) -> TokenResponse:
    access_token, expires_in, _, _ = _access_token(user, request)
    refresh_token, refresh_expires_in, refresh_jti, refresh_expires_at = _refresh_token(
        user, request
    )
    await _store(request).store_refresh(
        jti=refresh_jti,
        user_id=user.id,
        token_hash=AuthStore.hash_token(refresh_token),
        expires_at=refresh_expires_at,
    )
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=expires_in,
        refresh_token=refresh_token,
        refresh_expires_in=refresh_expires_in,
    )


def _decode(token: str, request: Request, *, expected_type: str) -> dict[str, Any]:
    settings = request.app.state.settings
    payload = jwt.decode(
        token,
        settings.jwt_secret,
        algorithms=[settings.jwt_algorithm],
        issuer=settings.jwt_issuer,
        options={"require": ["exp", "iat", "sub", "iss", "jti"]},
        leeway=5,
    )
    if payload.get("type") != expected_type:
        raise InvalidTokenError("wrong token type")
    return payload


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> CurrentUser:
    if credentials is None:
        raise APIError(
            401,
            "missing_token",
            "Authorization header with a Bearer token is required",
            headers=_WWW_AUTHENTICATE,
        )
    if credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise APIError(
            401,
            "invalid_token",
            "Invalid authorization scheme",
            headers=_WWW_AUTHENTICATE,
        )

    try:
        payload = _decode(credentials.credentials, request, expected_type="access")
    except ExpiredSignatureError as exc:
        raise APIError(
            401,
            "token_expired",
            "Access token has expired",
            headers=_WWW_AUTHENTICATE,
        ) from exc
    except InvalidTokenError as exc:
        raise APIError(
            401,
            "invalid_token",
            "Access token is invalid",
            headers=_WWW_AUTHENTICATE,
        ) from exc

    user_id = payload.get("uid")
    jti = payload.get("jti")
    subject = payload.get("sub")
    expires_at = payload.get("exp")
    if (
        not isinstance(user_id, int)
        or not isinstance(jti, str)
        or not isinstance(subject, str)
        or not isinstance(expires_at, int)
    ):
        raise APIError(401, "invalid_token", "Access token is invalid", headers=_WWW_AUTHENTICATE)

    store = _store(request)
    if await store.is_access_revoked(jti):
        raise APIError(
            401,
            "token_revoked",
            "Access token has been revoked",
            headers=_WWW_AUTHENTICATE,
        )
    user = await store.get_user_by_id(user_id)
    if user is None or not user.is_active or user.username != subject:
        raise APIError(401, "invalid_token", "Access token is invalid", headers=_WWW_AUTHENTICATE)

    return CurrentUser(id=user.id, username=user.username, jti=jti, expires_at=expires_at)


def _unauthorized(message: str = "Invalid username or password") -> APIError:
    return APIError(401, "invalid_credentials", message, headers=_WWW_AUTHENTICATE)


async def _read_credentials(request: Request) -> tuple[str, str]:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    username: Any = None
    password: Any = None

    if content_type == "application/json":
        raw = await read_body_limited(
            request,
            64 * 1024,
            code="body_too_large",
            message="Authentication request is too large",
        )
        if not raw:
            raise _unauthorized("Username and password are required")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise APIError(400, "invalid_json", "Request body is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise _unauthorized("Username and password are required")
        username = payload.get("username")
        password = payload.get("password")

    elif content_type in {"application/x-www-form-urlencoded", "multipart/form-data"}:
        form = await parse_form_limited(
            request,
            max_part_size=64 * 1024,
            max_files=1,
            max_fields=8,
        )
        username = form.get("username")
        password = form.get("password")

    else:
        raise APIError(
            400,
            "unsupported_content_type",
            "Use application/x-www-form-urlencoded or application/json",
        )

    if not isinstance(username, str) or not isinstance(password, str):
        raise _unauthorized("Username and password are required")
    if not username or not password:
        raise _unauthorized("Username and password are required")
    if len(username) > 256 or len(password) > 1024:
        raise _unauthorized()
    return username, password


async def _read_refresh_token(request: Request, *, required: bool) -> str | None:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    token: Any = None

    if content_type == "application/json":
        raw = await read_body_limited(
            request,
            16 * 1024,
            code="body_too_large",
            message="Authentication request is too large",
        )
        if raw:
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise APIError(400, "invalid_json", "Request body is not valid JSON") from exc
            if isinstance(payload, dict):
                token = payload.get("refresh_token")
    elif content_type in {"application/x-www-form-urlencoded", "multipart/form-data"}:
        form = await parse_form_limited(
            request,
            max_part_size=16 * 1024,
            max_files=1,
            max_fields=4,
        )
        token = form.get("refresh_token")
    elif required:
        raise APIError(401, "invalid_refresh_token", "Refresh token is required")

    if token is None and not required:
        return None
    if not isinstance(token, str) or not token:
        raise APIError(401, "invalid_refresh_token", "Refresh token is required")
    return token


@router.post(
    "/auth/token",
    response_model=TokenResponse,
    summary="Get access and refresh tokens",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/x-www-form-urlencoded": {
                    "schema": {
                        "type": "object",
                        "required": ["username", "password"],
                        "properties": {
                            "username": {"type": "string"},
                            "password": {"type": "string", "format": "password"},
                        },
                    }
                },
                "application/json": {
                    "schema": {
                        "type": "object",
                        "required": ["username", "password"],
                        "properties": {
                            "username": {"type": "string"},
                            "password": {"type": "string", "format": "password"},
                        },
                    }
                },
            },
        }
    },
)
async def issue_token(request: Request, response: Response) -> TokenResponse:
    limiter: RateLimiter = request.app.state.auth_rate_limiter
    retry_after = await limiter.retry_after(f"auth:{client_host(request)}")
    if retry_after is not None:
        record_rate_limited("auth")
        raise APIError(
            429,
            "rate_limited",
            "Too many authentication attempts",
            details={"retry_after_seconds": retry_after},
            headers={"Retry-After": str(retry_after)},
        )

    username, password = await _read_credentials(request)
    store = _store(request)
    user = await store.authenticate(username, password)
    if user is None:
        record_auth_failure("invalid_credentials")
        logger.info("auth_failed", extra={"event": "auth_failed"})
        raise _unauthorized()

    tokens = await _issue_tokens(user, request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    logger.info("auth_succeeded", extra={"event": "auth_succeeded"})
    return tokens


@router.post(
    "/auth/refresh",
    response_model=TokenResponse,
    summary="Rotate a refresh token",
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "required": ["refresh_token"],
                        "properties": {
                            "refresh_token": {"type": "string"},
                        },
                    }
                },
                "application/x-www-form-urlencoded": {
                    "schema": {
                        "type": "object",
                        "required": ["refresh_token"],
                        "properties": {
                            "refresh_token": {"type": "string"},
                        },
                    }
                },
            },
        }
    },
)
async def refresh_token(request: Request, response: Response) -> TokenResponse:
    limiter: RateLimiter = request.app.state.auth_rate_limiter
    retry_after = await limiter.retry_after(f"refresh:{client_host(request)}")
    if retry_after is not None:
        record_rate_limited("refresh")
        raise APIError(
            429,
            "rate_limited",
            "Too many authentication attempts",
            details={"retry_after_seconds": retry_after},
            headers={"Retry-After": str(retry_after)},
        )

    raw_token = await _read_refresh_token(request, required=True)
    assert raw_token is not None
    try:
        payload = _decode(raw_token, request, expected_type="refresh")
    except ExpiredSignatureError as exc:
        raise APIError(
            401,
            "refresh_token_expired",
            "Refresh token has expired",
            headers=_WWW_AUTHENTICATE,
        ) from exc
    except InvalidTokenError as exc:
        raise APIError(
            401,
            "invalid_refresh_token",
            "Refresh token is invalid",
            headers=_WWW_AUTHENTICATE,
        ) from exc

    user_id = payload.get("uid")
    jti = payload.get("jti")
    if not isinstance(user_id, int) or not isinstance(jti, str):
        raise APIError(
            401,
            "invalid_refresh_token",
            "Refresh token is invalid",
            headers=_WWW_AUTHENTICATE,
        )

    store = _store(request)
    record = await store.get_refresh(jti)
    now = int(time.time())
    if (
        record is None
        or record.user_id != user_id
        or record.revoked_at is not None
        or record.expires_at <= now
        or not hmac.compare_digest(record.token_hash, AuthStore.hash_token(raw_token))
    ):
        record_auth_failure("invalid_refresh_token")
        raise APIError(
            401,
            "invalid_refresh_token",
            "Refresh token is invalid or already used",
            headers=_WWW_AUTHENTICATE,
        )

    user = await store.get_user_by_id(user_id)
    if user is None or not user.is_active:
        raise APIError(
            401,
            "invalid_refresh_token",
            "Refresh token is invalid",
            headers=_WWW_AUTHENTICATE,
        )

    new_refresh_token, refresh_expires_in, new_jti, new_expires_at = _refresh_token(user, request)
    consumed = await store.consume_refresh(
        jti=jti,
        token_hash=AuthStore.hash_token(raw_token),
        new_jti=new_jti,
        now=now,
    )
    if not consumed:
        record_auth_failure("invalid_refresh_token")
        raise APIError(
            401,
            "invalid_refresh_token",
            "Refresh token is invalid or already used",
            headers=_WWW_AUTHENTICATE,
        )

    await store.store_refresh(
        jti=new_jti,
        user_id=user.id,
        token_hash=AuthStore.hash_token(new_refresh_token),
        expires_at=new_expires_at,
    )
    access_token, expires_in, _, _ = _access_token(user, request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"
    logger.info("refresh_succeeded", extra={"event": "refresh_succeeded"})
    return TokenResponse(
        access_token=access_token,
        token_type="bearer",
        expires_in=expires_in,
        refresh_token=new_refresh_token,
        refresh_expires_in=refresh_expires_in,
    )


@router.post(
    "/auth/logout",
    status_code=204,
    summary="Revoke the current access token and optional refresh token",
    responses={401: {"model": ErrorResponse}},
    openapi_extra={
        "requestBody": {
            "required": False,
            "content": {
                "application/json": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "refresh_token": {"type": "string"},
                        },
                    }
                },
                "application/x-www-form-urlencoded": {
                    "schema": {
                        "type": "object",
                        "properties": {
                            "refresh_token": {"type": "string"},
                        },
                    }
                },
            },
        }
    },
)
async def logout(
    request: Request,
    user: CurrentUser = Depends(get_current_user),
) -> Response:
    store = _store(request)
    raw_refresh = await _read_refresh_token(request, required=False)
    if raw_refresh:
        try:
            payload = _decode(raw_refresh, request, expected_type="refresh")
        except (ExpiredSignatureError, InvalidTokenError):
            payload = {}
        if payload.get("uid") == user.id and isinstance(payload.get("jti"), str):
            await store.revoke_refresh(str(payload["jti"]))

    await store.revoke_access(user.jti, user.expires_at)
    logger.info("logout", extra={"event": "logout"})
    return Response(status_code=204)


@router.get("/auth/me", summary="Current user", responses={401: {"model": ErrorResponse}})
async def me(user: CurrentUser = Depends(get_current_user)) -> dict[str, object]:
    return {
        "id": user.id,
        "username": user.username,
        "token_expires_at": user.expires_at,
    }
