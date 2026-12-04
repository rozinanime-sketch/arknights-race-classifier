"""Small domain objects shared by the model service and the HTTP layer."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ClassScore:
    label: str
    confidence: float


@dataclass(frozen=True, slots=True)
class TagScore:
    tag: str
    score: float


@dataclass(frozen=True, slots=True)
class PredictionResult:
    predicted_label: str
    confidence: float
    top_k: list[ClassScore]
    detected_tags: list[TagScore] = field(default_factory=list)
    markers: list[TagScore] = field(default_factory=list)
