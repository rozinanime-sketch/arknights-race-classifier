"""Pydantic models used in OpenAPI and response validation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str
    message: str
    status: int
    request_id: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorDetail


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    refresh_token: str
    refresh_expires_in: int


class InfoResponse(BaseModel):
    model_name: str
    model_version: str
    framework: str
    inference_backend: str
    classes: list[str]
    num_classes: int
    input_size: list[int]
    input_channels: int = 3
    preprocessing: str
    model_loaded: bool


class ClassesResponse(BaseModel):
    classes: list[str]
    count: int
    model_version: str


class VersionResponse(BaseModel):
    api_version: str
    model_version: str
    model_name: str
    framework: str
    inference_backend: str


class ClassScoreOut(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)


class TagScoreOut(BaseModel):
    tag: str
    score: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    predicted_label: str
    confidence: float = Field(ge=0.0, le=1.0)
    top_k: list[ClassScoreOut]
    detected_tags: list[TagScoreOut] = Field(default_factory=list)
    markers: list[TagScoreOut] = Field(default_factory=list)
    model_version: str
    inference_backend: str
    elapsed_ms: float = Field(ge=0.0)
