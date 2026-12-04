"""Prometheus metrics for requests, predictions, auth and rate limits."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.responses import Response

REQUEST_COUNT = Counter(
    "http_requests_total",
    "HTTP requests processed",
    ["method", "path", "status"],
)
REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration",
    ["method", "path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)
PREDICTIONS = Counter(
    "predictions_total",
    "Predictions by modality and predicted label",
    ["modality", "label"],
)
PREDICTION_DURATION = Histogram(
    "prediction_duration_seconds",
    "End-to-end prediction duration",
    ["modality"],
    buckets=(0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
MODEL_LOADED = Gauge(
    "model_loaded",
    "Whether a model backend is loaded",
    ["modality", "backend"],
)
AUTH_FAILURES = Counter(
    "auth_failures_total",
    "Failed authentication attempts",
    ["reason"],
)
RATE_LIMITED = Counter(
    "rate_limited_total",
    "Requests rejected by a rate limiter",
    ["scope"],
)


def record_request(method: str, path: str, status: int, duration_ms: float) -> None:
    REQUEST_COUNT.labels(method=method, path=path, status=str(status)).inc()
    REQUEST_DURATION.labels(method=method, path=path).observe(duration_ms / 1000.0)


def record_prediction(modality: str, label: str, elapsed_ms: float) -> None:
    PREDICTIONS.labels(modality=modality, label=label).inc()
    PREDICTION_DURATION.labels(modality=modality).observe(elapsed_ms / 1000.0)


def record_auth_failure(reason: str) -> None:
    AUTH_FAILURES.labels(reason=reason).inc()


def record_rate_limited(scope: str) -> None:
    RATE_LIMITED.labels(scope=scope).inc()


def set_model_loaded(modality: str, backend: str, loaded: bool) -> None:
    MODEL_LOADED.labels(modality=modality, backend=backend).set(1.0 if loaded else 0.0)


def metrics_response() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
