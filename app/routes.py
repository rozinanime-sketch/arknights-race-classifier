"""HTTP endpoints for health, model info, offline metrics and inference."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import time
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile

from .auth import CurrentUser, get_current_user
from .config import Settings
from .errors import APIError
from .http_utils import parse_form_limited, read_body_limited, read_upload_limited
from .metrics import metrics_response, record_prediction, record_rate_limited
from .model_service import InferenceError, ModelNotLoadedError, ModelService
from .preprocessing import InvalidImageError
from .rate_limit import RateLimiter
from .schemas import (
    ClassesResponse,
    ClassScoreOut,
    ErrorResponse,
    InfoResponse,
    PredictResponse,
    TagScoreOut,
    VersionResponse,
)

logger = logging.getLogger("app.api")
router = APIRouter()

_ERROR_MODELS = {
    400: {"model": ErrorResponse},
    401: {"model": ErrorResponse},
    413: {"model": ErrorResponse},
    422: {"model": ErrorResponse},
    429: {"model": ErrorResponse},
    500: {"model": ErrorResponse},
    503: {"model": ErrorResponse},
}


@router.get(
    "/health",
    summary="Liveness and model readiness",
    description=(
        "Always returns HTTP 200 while the process is alive. "
        "`model_loaded` is false during a degraded start; `/predict` then returns 503."
    ),
)
async def health(request: Request) -> dict[str, object]:
    service = getattr(request.app.state, "model_service", None)
    loaded = bool(service is not None and service.is_loaded)
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
    }


@router.get(
    "/ready",
    summary="Readiness with component checks",
    description="Returns 200 only when the image model and auth store are usable.",
    responses={503: {"model": ErrorResponse}},
)
async def ready(request: Request):
    image_service = getattr(request.app.state, "model_service", None)
    auth_store = getattr(request.app.state, "auth_store", None)

    image_loaded = bool(image_service is not None and image_service.is_loaded)
    auth_ready = bool(auth_store is not None and await auth_store.healthcheck())
    limiter = getattr(request.app.state, "predict_rate_limiter", None)
    rate_backend = getattr(limiter, "backend", "memory")

    components = {
        "image_model": {
            "ok": image_loaded,
            "backend": getattr(image_service, "backend", "onnxruntime"),
        },
        "auth_store": {"ok": auth_ready},
        "rate_limiter": {"ok": True, "backend": rate_backend},
    }
    is_ready = image_loaded and auth_ready
    body = {"status": "ready" if is_ready else "not_ready", "components": components}
    return body if is_ready else JSONResponse(status_code=503, content=body)


@router.get(
    "/info",
    response_model=InfoResponse,
    summary="Model metadata, classes and input size",
    description="Returns target classes, model input dimensions and preprocessing contract.",
)
async def info(request: Request) -> InfoResponse:
    settings: Settings = request.app.state.settings
    service = getattr(request.app.state, "model_service", None)
    loaded = bool(service is not None and service.is_loaded)
    if loaded and service is not None:
        labels = service.classes
        input_size = list(service.input_size)
        preprocessing = getattr(
            service,
            "preprocessing_description",
            "448x448 centered letterbox pad, BGR float32 [0, 255]",
        )
        backend = service.backend
    else:
        labels, input_size, preprocessing = _fallback_classes_meta(settings)
        backend = "onnxruntime"

    return InfoResponse(
        model_name=settings.model_name,
        model_version=settings.model_version,
        framework="PyTorch -> ONNX Runtime (WD14 ConvNeXt + RaceMLP)",
        inference_backend=backend,
        classes=labels,
        num_classes=len(labels),
        input_size=input_size,
        input_channels=3,
        preprocessing=preprocessing,
        model_loaded=loaded,
    )


@router.get(
    "/classes",
    response_model=ClassesResponse,
    summary="List model classes",
    responses={401: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def classes(
    request: Request,
    _user: CurrentUser = Depends(get_current_user),
) -> ClassesResponse:
    service = _require_image_loaded(request.app.state.model_service)
    labels = service.classes
    return ClassesResponse(
        classes=labels,
        count=len(labels),
        model_version=service.model_version,
    )


@router.get(
    "/version",
    response_model=VersionResponse,
    summary="API and model versions",
)
async def version(request: Request) -> VersionResponse:
    settings: Settings = request.app.state.settings
    service = getattr(request.app.state, "model_service", None)
    backend = (
        service.backend if service is not None and service.is_loaded else "onnxruntime"
    )
    return VersionResponse(
        api_version=settings.api_version,
        model_version=settings.model_version,
        model_name=settings.model_name,
        framework="PyTorch -> ONNX Runtime",
        inference_backend=backend,
    )


@router.get(
    "/model/metrics",
    summary="Offline quality metrics",
    description=(
        "Returns the precomputed 5-fold StratifiedGroupKFold evaluation report. "
        "Metrics are never calculated from live prediction requests."
    ),
    responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
async def model_metrics(
    request: Request,
    _user: CurrentUser = Depends(get_current_user),
) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    path = settings.model_metrics_path
    if not path.is_file():
        raise APIError(
            404,
            "metrics_not_available",
            "Offline metrics report is not available",
        )
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise APIError(
            500,
            "metrics_unreadable",
            "Offline metrics report cannot be read",
        ) from exc
    if not isinstance(report, dict):
        raise APIError(500, "metrics_unreadable", "Offline metrics report is invalid")
    return report


@router.get("/metrics", include_in_schema=False)
async def metrics(request: Request):
    settings: Settings = request.app.state.settings
    if not settings.metrics_enabled:
        raise APIError(404, "not_found", "Metrics are disabled")
    if settings.metrics_token:
        provided = request.headers.get("x-metrics-token")
        if not provided:
            authorization = request.headers.get("authorization", "")
            if authorization.lower().startswith("bearer "):
                provided = authorization[7:]
        if provided is None or not hmac.compare_digest(
            provided.encode("utf-8"), settings.metrics_token.encode("utf-8")
        ):
            raise APIError(
                401,
                "invalid_metrics_token",
                "A valid metrics token is required",
                headers={"WWW-Authenticate": 'Bearer realm="metrics"'},
            )
    return metrics_response()


@router.post(
    "/predict",
    response_model=PredictResponse,
    summary="Classify an Arknights character image",
    description=(
        "Upload an image via multipart field `file` or raw `image/*` body. "
        "`top_k` may be sent as a form field or query parameter (1..num_classes)."
    ),
    responses=_ERROR_MODELS,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "multipart/form-data": {
                    "schema": {
                        "type": "object",
                        "required": ["file"],
                        "properties": {
                            "file": {"type": "string", "format": "binary"},
                            "top_k": {"type": "integer", "minimum": 1, "maximum": 11, "default": 4},
                        },
                    }
                },
                "image/*": {"schema": {"type": "string", "format": "binary"}},
            },
        }
    },
)
async def predict(
    request: Request,
    user: CurrentUser = Depends(get_current_user),
) -> PredictResponse:
    started = time.perf_counter()
    settings: Settings = request.app.state.settings
    image_service = getattr(request.app.state, "model_service", None)

    await _enforce_predict_rate_limit(request, user, settings)
    file_bytes, top_k_raw = await _parse_image_input(request, settings)
    service = _require_image_loaded(image_service)
    top_k = _parse_top_k(top_k_raw, len(service.classes))

    semaphore: asyncio.Semaphore = request.app.state.predict_semaphore
    try:
        async with semaphore:
            result = await asyncio.to_thread(service.predict, file_bytes, top_k)
    except ModelNotLoadedError as exc:
        raise APIError(503, "model_not_loaded", "Image model is not loaded") from exc
    except InvalidImageError as exc:
        raise APIError(
            400,
            "invalid_image",
            "File is empty or is not a valid image",
        ) from exc
    except InferenceError as exc:
        logger.exception(
            "inference_failed",
            extra={"event": "inference_failed", "request_id": _request_id(request)},
        )
        raise APIError(500, "inference_failed", "Model inference failed") from exc
    except Exception as exc:  # noqa: BLE001 - never leak internal details
        logger.exception(
            "inference_failed",
            extra={"event": "inference_failed", "request_id": _request_id(request)},
        )
        raise APIError(500, "inference_failed", "Model inference failed") from exc

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    logger.info(
        "prediction",
        extra={
            "event": "prediction",
            "request_id": _request_id(request),
            "label": result.predicted_label,
            "confidence": round(result.confidence, 4),
            "elapsed_ms": elapsed_ms,
        },
    )
    record_prediction("image", result.predicted_label, elapsed_ms)

    return PredictResponse(
        predicted_label=result.predicted_label,
        confidence=result.confidence,
        top_k=[
            ClassScoreOut(label=item.label, confidence=item.confidence) for item in result.top_k
        ],
        detected_tags=[
            TagScoreOut(tag=item.tag, score=item.score)
            for item in getattr(result, "detected_tags", [])
        ],
        markers=[
            TagScoreOut(tag=item.tag, score=item.score)
            for item in getattr(result, "markers", [])
        ],
        model_version=service.model_version,
        inference_backend=service.backend,
        elapsed_ms=elapsed_ms,
    )


def _fallback_classes_meta(settings: Settings) -> tuple[list[str], list[int], str]:
    default_prep = "448x448 centered letterbox pad, BGR float32 [0, 255]"
    try:
        if settings.classes_path.is_file():
            payload = json.loads(settings.classes_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                classes = [str(c) for c in payload.get("classes", [])]
                size = payload.get("input_size", [448, 448])
                prep = str(payload.get("preprocessing", default_prep))
                return classes, [int(size[0]), int(size[1])], prep
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    return [], [448, 448], default_prep


def _require_image_loaded(service: ModelService | None) -> ModelService:
    if service is None or not service.is_loaded:
        raise APIError(
            503,
            "model_not_loaded",
            "Image model is not loaded",
            details={"modality": "image"},
        )
    return service


async def _enforce_predict_rate_limit(
    request: Request,
    user: CurrentUser,
    settings: Settings,
) -> None:
    limiter: RateLimiter = request.app.state.predict_rate_limiter
    retry_after = await limiter.retry_after(f"predict:{user.username}")
    if retry_after is not None:
        record_rate_limited("predict")
        raise APIError(
            429,
            "rate_limited",
            "Prediction rate limit exceeded",
            details={
                "retry_after_seconds": retry_after,
                "limit_per_minute": settings.rate_limit_per_minute,
            },
            headers={"Retry-After": str(retry_after)},
        )


async def _parse_image_input(request: Request, settings: Settings) -> tuple[bytes, Any]:
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()

    if content_type in {"multipart/form-data", "application/x-www-form-urlencoded"}:
        form = await parse_form_limited(
            request,
            max_part_size=settings.max_file_size_bytes + 1024 * 1024,
            max_bytes=settings.max_file_size_bytes,
            max_files=2,
            max_fields=8,
        )
        file_part = form.get("file")
        top_k_raw = form.get("top_k")
        if top_k_raw is None:
            top_k_raw = request.query_params.get("top_k")

        if file_part is None:
            raise APIError(
                400,
                "missing_input",
                "Provide multipart field 'file' with an image",
            )
        if not isinstance(file_part, UploadFile):
            raise APIError(400, "invalid_file", "Multipart field 'file' must be a file")

        file_bytes = await read_upload_limited(file_part, settings.max_file_size_bytes)
        if not file_bytes:
            raise APIError(400, "empty_file", "Uploaded file is empty")
        return file_bytes, top_k_raw

    if content_type.startswith("image/"):
        body = await read_body_limited(
            request,
            settings.max_file_size_bytes,
            code="file_too_large",
            message="Uploaded file exceeds the size limit",
        )
        if not body:
            raise APIError(400, "empty_file", "Uploaded file is empty")
        return body, request.query_params.get("top_k")

    raise APIError(
        400,
        "unsupported_content_type",
        "Send multipart/form-data with field 'file' or a raw image/* body",
    )


def _parse_top_k(raw: Any, class_count: int) -> int:
    if raw is None:
        return min(3, class_count)

    if isinstance(raw, bool):
        raise _invalid_top_k(class_count)

    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, str) and re.fullmatch(r"[+-]?\d+", raw.strip()):
        value = int(raw.strip())
    else:
        raise _invalid_top_k(class_count)

    if not 1 <= value <= class_count:
        raise _invalid_top_k(class_count)
    return value


def _invalid_top_k(class_count: int) -> APIError:
    return APIError(
        422,
        "invalid_top_k",
        f"top_k must be an integer between 1 and {class_count}",
        details={"min": 1, "max": class_count},
    )


def _request_id(request: Request) -> str:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else "unknown"
