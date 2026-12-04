"""FastAPI application factory and process lifecycle."""

from __future__ import annotations

import asyncio
import io
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from PIL import Image

from .auth import router as auth_router
from .auth_store import AuthStore
from .config import DEFAULT_AUTH_PASSWORD, DEFAULT_JWT_SECRET, Settings
from .errors import (
    APIError,
    install_error_handlers,
    make_error_response,
    valid_request_id,
)
from .logging_config import configure_logging
from .metrics import record_request, set_model_loaded
from .model_service import ModelService
from .rate_limit import MemoryRateLimiter, RedisRateLimiter
from .routes import router as api_router

logger = logging.getLogger("app.main")

_PLACEHOLDER_JWT_SECRETS = {
    DEFAULT_JWT_SECRET,
    "replace-with-a-long-random-secret",
}
_PLACEHOLDER_PASSWORDS = {DEFAULT_AUTH_PASSWORD, "change-me"}


def create_app(
    settings: Settings | None = None,
    *,
    model_service: Any | None = None,
    auth_store: Any | None = None,
) -> FastAPI:
    """Build the ASGI app.

    ``model_service`` is injectable for tests; production uses a real
    :class:`ModelService` created in the lifespan handler.
    """
    settings = settings or Settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = auth_store
        if store is None:
            store = AuthStore(settings, logging.getLogger("app.auth_store"))
            try:
                await store.initialize()
            except Exception:  # noqa: BLE001 - protected routes return 503
                logger.exception(
                    "auth_store_initialization_failed", extra={"event": "auth_store_failed"}
                )
                store = None
        app.state.auth_store = store

        service = model_service
        if service is None:
            service = ModelService(settings, logging.getLogger("app.model"))
            try:
                await asyncio.to_thread(service.load)
            except Exception:  # noqa: BLE001 - service stays up in degraded mode
                logger.exception(
                    "model_load_failed",
                    extra={
                        "event": "model_load_failed",
                        "model_version": settings.model_version,
                    },
                )

        if (
            settings.warmup_enabled
            and model_service is None
            and service is not None
            and service.is_loaded
        ):
            try:
                buffer = io.BytesIO()
                w, h = service.input_size
                Image.new("RGB", (w, h), (127, 127, 127)).save(buffer, format="PNG")
                await asyncio.to_thread(service.predict, buffer.getvalue(), 1)
                logger.info("image_warmup_complete", extra={"event": "warmup"})
            except Exception:  # noqa: BLE001 - warmup must not block startup
                logger.warning("image_warmup_failed", extra={"event": "warmup"})

        app.state.model_service = service
        app.state.settings = settings
        image_backend = (
            service.backend if service is not None and service.is_loaded else "onnxruntime"
        )
        set_model_loaded("image", image_backend, bool(service is not None and service.is_loaded))

        if settings.jwt_secret in _PLACEHOLDER_JWT_SECRETS:
            logger.warning(
                "default_jwt_secret_in_use",
                extra={"event": "security_warning", "setting": "JWT_SECRET"},
            )
        elif len(settings.jwt_secret.encode("utf-8")) < 32:
            logger.warning(
                "jwt_secret_is_short",
                extra={"event": "security_warning", "setting": "JWT_SECRET"},
            )
        if settings.auth_password in _PLACEHOLDER_PASSWORDS:
            logger.warning(
                "default_auth_password_in_use",
                extra={"event": "security_warning", "setting": "AUTH_PASSWORD"},
            )

        logger.info(
            "startup",
            extra={
                "event": "startup",
                "model_loaded": bool(service is not None and service.is_loaded),
                "auth_ready": store is not None,
                "model_version": settings.model_version,
                "api_version": settings.api_version,
            },
        )
        limiters = [app.state.predict_rate_limiter, app.state.auth_rate_limiter]
        if settings.redis_url:
            try:
                redis_predict = RedisRateLimiter(
                    settings.redis_url,
                    prefix=f"{settings.rate_limit_key_prefix}:predict",
                    limit=settings.rate_limit_per_minute,
                    fallback=app.state.predict_rate_limiter,
                )
                redis_auth = RedisRateLimiter(
                    settings.redis_url,
                    prefix=f"{settings.rate_limit_key_prefix}:auth",
                    limit=settings.auth_rate_limit_per_minute,
                    fallback=app.state.auth_rate_limiter,
                )
                await redis_predict.ping()
                await redis_auth.ping()
                app.state.predict_rate_limiter = redis_predict
                app.state.auth_rate_limiter = redis_auth
                limiters = [redis_predict, redis_auth]
                logger.info(
                    "rate_limit_backend",
                    extra={"event": "rate_limit_backend", "backend": "redis"},
                )
            except Exception:  # noqa: BLE001 - fall back to local limiting
                logger.warning(
                    "redis_unavailable_using_memory",
                    extra={"event": "rate_limit_fallback", "backend": "memory"},
                )
                if "redis_predict" in locals():
                    await redis_predict.close()
                if "redis_auth" in locals():
                    await redis_auth.close()

        try:
            yield
        finally:
            for limiter in limiters:
                await limiter.close()
            if store is not None:
                await store.close()
            logger.info("shutdown", extra={"event": "shutdown"})

    docs_enabled = settings.docs_enabled
    app = FastAPI(
        title="Arknights Race Classifier API",
        description=(
            "REST API around a trained PyTorch/ONNX Arknights race classifier "
            "(17 races: Ægir, Canine, Caprinae, Cautus, Durin, Elafia, Feline, "
            "Forte, Kuranta, Liberi, Phidia, Sankta, Sarkaz, Savra, Ursus, "
            "Vouivre, Zalak) "
            "with biological attribute markers. Models are loaded once at startup."
        ),
        version=settings.api_version,
        lifespan=lifespan,
        docs_url="/docs" if docs_enabled else None,
        redoc_url="/redoc" if docs_enabled else None,
        openapi_url="/openapi.json" if docs_enabled else None,
    )

    app.state.settings = settings
    app.state.model_service = model_service
    app.state.auth_store = auth_store
    app.state.predict_semaphore = asyncio.Semaphore(settings.max_concurrent_predictions)
    app.state.predict_rate_limiter = MemoryRateLimiter(settings.rate_limit_per_minute)
    app.state.auth_rate_limiter = MemoryRateLimiter(settings.auth_rate_limit_per_minute)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        incoming = valid_request_id(request.headers.get("x-request-id"))
        rid = incoming or uuid.uuid4().hex
        request.state.request_id = rid
        started = time.perf_counter()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
        except APIError as exc:
            response = exc.to_response(request)
            status_code = exc.status_code
        except Exception:  # noqa: BLE001 - standardized 500 envelope
            logger.exception(
                "unhandled_exception",
                extra={"event": "unhandled_exception", "request_id": rid},
            )
            response = make_error_response(
                request,
                status_code=500,
                code="internal_error",
                message="Internal server error",
            )
            status_code = 500

        response.headers["X-Request-ID"] = rid
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        duration_ms = round((time.perf_counter() - started) * 1000.0, 2)
        route = request.scope.get("route")
        route_path = getattr(route, "path", None)
        if not isinstance(route_path, str):
            route_path = "unmatched" if status_code == 404 else request.url.path
        if request.url.path != "/metrics":
            record_request(request.method, route_path, status_code, duration_ms)
        logger.info(
            "http_request",
            extra={
                "event": "http_request",
                "request_id": rid,
                "method": request.method,
                "path": request.url.path,
                "status": status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    install_error_handlers(app)
    app.include_router(auth_router)
    app.include_router(api_router)
    return app


app = create_app()
