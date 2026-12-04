"""Unit tests for ModelService helpers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.model_service import ModelService


def test_read_classes_accepts_object(tmp_path) -> None:
    path = tmp_path / "classes.json"
    path.write_text(
        json.dumps({"classes": ["canine", "feline"], "preprocessing": "custom"}),
        encoding="utf-8",
    )
    classes, prep = ModelService._read_classes(path)
    assert classes == ["canine", "feline"]
    assert prep == "custom"


def test_read_classes_accepts_plain_list(tmp_path) -> None:
    path = tmp_path / "classes.json"
    path.write_text(json.dumps(["canine", "feline"]), encoding="utf-8")
    classes, prep = ModelService._read_classes(path)
    assert classes == ["canine", "feline"]
    assert prep is None


def test_read_classes_rejects_duplicates(tmp_path) -> None:
    path = tmp_path / "classes.json"
    path.write_text(json.dumps(["canine", "canine"]), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        ModelService._read_classes(path)


def test_read_head_meta_validates_classes(tmp_path) -> None:
    path = tmp_path / "meta.json"
    path.write_text(
        json.dumps(
            {
                "classes": ["canine", "feline"],
                "selected_tags": ["animal_ears"],
                "wd_tag_indices": [10],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="head meta"):
        ModelService._read_head_meta(path, ["canine", "liberi"])


def test_probabilities_are_normalized() -> None:
    values = np.array([0.2, 0.2, 0.2])
    result = ModelService._as_probabilities(values)
    assert result.sum() == pytest.approx(1.0)
    assert np.allclose(result, [1 / 3, 1 / 3, 1 / 3])


def test_logits_are_converted_with_softmax() -> None:
    values = np.array([1.0, 2.0, 3.0])
    result = ModelService._as_probabilities(values)
    assert result.sum() == pytest.approx(1.0)
    assert result[2] > result[1] > result[0]
