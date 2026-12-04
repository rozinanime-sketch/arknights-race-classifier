"""Application settings loaded from environment variables / .env."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_JWT_SECRET = "dev-insecure-change-me-please-32-bytes"
DEFAULT_AUTH_PASSWORD = "student"


class Settings(BaseSettings):
    """Runtime configuration.

    Every field can be overridden by an environment variable with the same
    upper-case name (for example ``MODEL_PATH`` or ``JWT_SECRET``).  Relative
    file paths are resolved against the project root so the service can be
    started from any working directory.
    """

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Public metadata
    api_version: str = "1.0.0"
    model_name: str = "arknights-race-classifier"
    model_version: str = "arknights-wd14-pytorch-4.0.0"

    # Model artifacts (ONNX backbone + PyTorch-trained ONNX classification head)
    model_path: Path = BASE_DIR / "model" / "race_head.onnx"
    backbone_model_path: Path = BASE_DIR / "model" / "wd14_model.onnx"
    head_meta_path: Path = BASE_DIR / "model" / "race_head_meta.json"
    classes_path: Path = BASE_DIR / "model" / "classes.json"
    onnx_intra_op_threads: int = Field(default=0, ge=0, le=256)

    # Offline quality report (never computed per request)
    model_metrics_path: Path = BASE_DIR / "data" / "model_metrics.json"

    # Server
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    docs_enabled: bool = True

    # Authentication
    jwt_secret: str = DEFAULT_JWT_SECRET
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(default=60, ge=1, le=60 * 24 * 30)
    jwt_issuer: str = "arknights-classifier-api"
    refresh_token_expire_days: int = Field(default=30, ge=1, le=365)
    auth_db_path: Path = BASE_DIR / "data" / "auth.db"
    auth_username: str = "student"
    auth_password: str = DEFAULT_AUTH_PASSWORD
    argon2_time_cost: int = Field(default=3, ge=1, le=10)
    argon2_memory_cost_kib: int = Field(default=65536, ge=8_192, le=1_048_576)
    argon2_parallelism: int = Field(default=4, ge=1, le=32)

    # Rate limiting (in-memory by default, optional Redis)
    redis_url: str | None = None
    rate_limit_key_prefix: str = "arknights-api"
    rate_limit_per_minute: int = Field(default=240, ge=0, le=100_000)
    auth_rate_limit_per_minute: int = Field(default=10, ge=0, le=100_000)

    # Observability
    metrics_enabled: bool = True
    metrics_token: str | None = None

    # Request and inference limits
    max_file_size_mb: int = Field(default=5, ge=1, le=100)
    max_image_pixels: int = Field(default=40_000_000, ge=1)
    max_concurrent_predictions: int = Field(default=8, ge=1, le=1024)
    warmup_enabled: bool = True

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        allowed = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        if level not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(allowed)}")
        return level

    @field_validator("jwt_algorithm")
    @classmethod
    def _validate_jwt_algorithm(cls, value: str) -> str:
        algorithm = value.strip().upper()
        if not re.fullmatch(r"HS(256|384|512)", algorithm):
            raise ValueError("JWT_ALGORITHM must be HS256, HS384 or HS512")
        return algorithm

    @field_validator(
        "model_path",
        "backbone_model_path",
        "head_meta_path",
        "classes_path",
        "model_metrics_path",
        "auth_db_path",
        mode="after",
    )
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        value = value.expanduser()
        return value if value.is_absolute() else (BASE_DIR / value).resolve()

    @field_validator("auth_username", "auth_password")
    @classmethod
    def _non_empty_credentials(cls, value: str) -> str:
        if not value:
            raise ValueError("AUTH_USERNAME and AUTH_PASSWORD must not be empty")
        return value

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def refresh_token_expire_seconds(self) -> int:
        return self.refresh_token_expire_days * 24 * 60 * 60
