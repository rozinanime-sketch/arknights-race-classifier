"""One-time ONNX model loading and thread-safe image inference."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .config import Settings
from .domain import ClassScore, PredictionResult, TagScore
from .preprocessing import InvalidImageError, make_upper_head_crop, preprocess_image


class ModelNotLoadedError(RuntimeError):
    """No usable model is currently available."""


class InferenceError(RuntimeError):
    """The model failed while processing an otherwise valid request."""


class ModelService:
    """Load the WD14 backbone and PyTorch-exported RaceMLP ONNX head once."""

    def __init__(self, settings: Settings, logger: logging.Logger | None = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("app.model")
        self._backbone_session: Any | None = None
        self._backbone_input_name: str | None = None
        self._backbone_output_name: str | None = None
        self._head_session: Any | None = None
        self._head_input_name: str | None = None
        self._head_output_name: str | None = None
        self._tag_indices: np.ndarray | None = None
        self._tag_names: tuple[str, ...] = ()
        self._marker_tags: tuple[str, ...] = ()
        self._marker_wd_indices: np.ndarray | None = None
        self._classes: tuple[str, ...] = ()
        self._head_blend: float = 0.0
        self._input_size: tuple[int, int] = (448, 448)
        self._preprocessing: str = "448x448 centered letterbox pad, BGR float32 [0, 255]"
        self._loaded = False
        self._load_error: str | None = None
        self._inference_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def backend(self) -> str:
        return "onnxruntime"

    @property
    def classes(self) -> list[str]:
        return list(self._classes)

    @property
    def model_version(self) -> str:
        return self._settings.model_version

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    @property
    def preprocessing_description(self) -> str:
        return self._preprocessing

    def load(self) -> None:
        """Load ONNX backbone, ONNX RaceMLP head, and class/tag metadata."""
        if self._loaded:
            return

        classes, preprocessing = self._read_classes(Path(self._settings.classes_path))
        meta = self._read_head_meta(Path(self._settings.head_meta_path), classes)

        backbone_path = Path(self._settings.backbone_model_path)
        head_path = Path(self._settings.model_path)
        if not backbone_path.is_file():
            raise FileNotFoundError(f"Backbone ONNX model not found: {backbone_path}")
        if not head_path.is_file():
            raise FileNotFoundError(f"Classification head ONNX model not found: {head_path}")

        import onnxruntime as ort  # type: ignore[import-not-found]

        options = ort.SessionOptions()
        if self._settings.onnx_intra_op_threads > 0:
            options.intra_op_num_threads = self._settings.onnx_intra_op_threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        backbone_sess = ort.InferenceSession(
            str(backbone_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        b_inputs = backbone_sess.get_inputs()
        b_outputs = backbone_sess.get_outputs()
        if not b_inputs or not b_outputs:
            raise ValueError("Backbone ONNX model has no inputs or outputs")
        b_shape = list(b_inputs[0].shape)
        if len(b_shape) != 4 or b_shape[3] != 3:
            raise ValueError(f"Backbone input must be (batch, H, W, 3), got {b_shape}")
        height, width = b_shape[1], b_shape[2]
        if not isinstance(height, int) or not isinstance(width, int):
            raise ValueError(f"Backbone height/width must be fixed integers, got {b_shape}")

        head_sess = ort.InferenceSession(
            str(head_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        h_inputs = head_sess.get_inputs()
        h_outputs = head_sess.get_outputs()
        if not h_inputs or not h_outputs:
            raise ValueError("Head ONNX model has no inputs or outputs")

        h_in_shape = list(h_inputs[0].shape)
        h_out_shape = list(h_outputs[0].shape)
        tag_indices = np.asarray(meta["wd_tag_indices"], dtype=np.int64)
        if len(h_in_shape) != 2 or h_in_shape[1] != len(tag_indices):
            raise ValueError(
                f"Head ONNX input {h_in_shape} does not match {len(tag_indices)} selected tags"
            )
        if not h_out_shape or h_out_shape[-1] != len(classes):
            raise ValueError(
                f"classes.json has {len(classes)} labels, head ONNX outputs {h_out_shape}"
            )

        self._backbone_session = backbone_sess
        self._backbone_input_name = b_inputs[0].name
        self._backbone_output_name = b_outputs[0].name
        self._head_session = head_sess
        self._head_input_name = h_inputs[0].name
        self._head_output_name = h_outputs[0].name
        self._tag_indices = tag_indices
        self._tag_names = tuple(str(t) for t in meta["selected_tags"])
        marker_tags = meta.get("marker_tags") or []
        marker_idx = meta.get("marker_wd_indices") or []
        if marker_tags and len(marker_tags) == len(marker_idx):
            self._marker_tags = tuple(str(t) for t in marker_tags)
            self._marker_wd_indices = np.array([int(i) for i in marker_idx], dtype=np.int64)
        else:
            self._marker_tags = ()
            self._marker_wd_indices = None
        self._classes = tuple(classes)
        blend_raw = meta.get("head_blend", 0.0)
        try:
            blend = float(blend_raw)
        except (TypeError, ValueError):
            blend = 0.0
        self._head_blend = min(max(blend, 0.0), 1.0)
        self._input_size = (height, width)
        if preprocessing:
            self._preprocessing = preprocessing
        self._loaded = True
        self._load_error = None
        self._logger.info(
            "model_loaded",
            extra={
                "event": "model_loaded",
                "model_version": self._settings.model_version,
                "backend": self.backend,
                "input_size": [height, width],
                "classes": len(classes),
                "features": len(tag_indices),
            },
        )

    def predict(self, image_bytes: bytes, top_k: int) -> PredictionResult:
        if not self._loaded:
            raise ModelNotLoadedError("Model is not loaded")
        if not 1 <= top_k <= len(self._classes):
            raise ValueError(f"top_k must be between 1 and {len(self._classes)}")

        tensor = preprocess_image(
            image_bytes,
            target_size=self._input_size,
            max_pixels=self._settings.max_image_pixels,
        )
        # The head was trained to see both the whole picture and a portrait crop of
        # the upper head; at inference the two logit vectors are blended, which is
        # what raised 17-race macro-F1 from 0.6140 (full frame only) to 0.6180.
        head_tensor: np.ndarray | None = None
        if self._head_blend > 0.0:
            try:
                crop_bytes = make_upper_head_crop(
                    image_bytes, max_pixels=self._settings.max_image_pixels
                )
            except InvalidImageError:
                crop_bytes = None
            if crop_bytes is not None:
                head_tensor = preprocess_image(
                    crop_bytes,
                    target_size=self._input_size,
                    max_pixels=self._settings.max_image_pixels,
                )

        with self._inference_lock:
            try:
                full_logits, selected_vec, marker_vec = self._head_logits(tensor)
                if head_tensor is not None:
                    head_logits, head_selected_vec, head_marker_vec = self._head_logits(head_tensor)
                    logits_vec = (
                        (1.0 - self._head_blend) * full_logits
                        + self._head_blend * head_logits
                    )
                    selected_vec = np.maximum(selected_vec, head_selected_vec)
                    if marker_vec is not None and head_marker_vec is not None:
                        marker_vec = np.maximum(marker_vec, head_marker_vec)
                else:
                    logits_vec = full_logits
                probabilities = np.asarray(logits_vec, dtype=np.float64).reshape(-1)
            except ModelNotLoadedError:
                raise
            except Exception as exc:  # noqa: BLE001 - wrapped for the HTTP layer
                raise InferenceError("Model inference failed") from exc

        if probabilities.size != len(self._classes):
            raise InferenceError("Model returned an unexpected number of scores")
        if not np.isfinite(probabilities).all():
            raise InferenceError("Model returned non-finite scores")

        probabilities = self._as_probabilities(probabilities)
        order = np.argsort(-probabilities, kind="stable")[:top_k]
        scores = [
            ClassScore(
                label=self._classes[int(index)],
                confidence=float(np.clip(probabilities[int(index)], 0.0, 1.0)),
            )
            for index in order
        ]

        top_tag_idx = np.argsort(-selected_vec, kind="stable")[:6]
        detected_tags = [
            TagScore(tag=self._tag_names[int(i)], score=round(float(selected_vec[int(i)]), 4))
            for i in top_tag_idx
            if float(selected_vec[int(i)]) >= 0.05
        ]
        markers: list[TagScore] = []
        if marker_vec is not None and len(self._marker_tags) > 0:
            marker_order = np.argsort(-marker_vec, kind="stable")[:10]
            markers = [
                TagScore(tag=self._marker_tags[int(i)], score=round(float(marker_vec[int(i)]), 4))
                for i in marker_order
                if float(marker_vec[int(i)]) >= 0.03
            ]

        return PredictionResult(
            predicted_label=scores[0].label,
            confidence=scores[0].confidence,
            top_k=scores,
            detected_tags=detected_tags,
            markers=markers,
        )

    def _head_logits(
        self, tensor: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Run backbone + head for one preprocessed view.

        Returns the raw head logits, the selected WD14 tag vector (used for the
        human-readable detected tags) and the marker vector.
        """
        assert self._backbone_session is not None
        assert self._backbone_input_name is not None
        assert self._backbone_output_name is not None
        assert self._head_session is not None
        assert self._head_input_name is not None
        assert self._head_output_name is not None
        assert self._tag_indices is not None

        raw = self._backbone_session.run(
            [self._backbone_output_name],
            {self._backbone_input_name: tensor[np.newaxis, ...]},
        )[0]
        probs_all = np.asarray(raw, dtype=np.float32).reshape(-1)
        if probs_all.min() < 0.0 or probs_all.max() > 1.0:
            probs_all = 1.0 / (1.0 + np.exp(-np.clip(probs_all, -50.0, 50.0)))

        selected_vec = probs_all[self._tag_indices].astype(np.float32)
        marker_vec = (
            probs_all[self._marker_wd_indices].astype(np.float32)
            if self._marker_wd_indices is not None
            else None
        )
        logits = self._head_session.run(
            [self._head_output_name],
            {self._head_input_name: selected_vec[np.newaxis, ...]},
        )[0]
        return np.asarray(logits, dtype=np.float32).reshape(-1), selected_vec, marker_vec

    @staticmethod
    def _read_classes(path: Path) -> tuple[list[str], str | None]:
        if not path.is_file():
            raise FileNotFoundError(f"Class list not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw = payload.get("classes") if isinstance(payload, dict) else payload
        preprocessing = payload.get("preprocessing") if isinstance(payload, dict) else None
        if not isinstance(raw, list) or not raw:
            raise ValueError("classes.json must contain a non-empty 'classes' list")
        classes = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Every class name must be a non-empty string")
            classes.append(item.strip())
        if len(set(classes)) != len(classes):
            raise ValueError("Class names must be unique")
        return classes, preprocessing if isinstance(preprocessing, str) else None

    @staticmethod
    def _read_head_meta(path: Path, expected_classes: list[str]) -> dict[str, Any]:
        if not path.is_file():
            raise FileNotFoundError(f"Head metadata not found: {path}")
        meta = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("race_head_meta.json must be a JSON object")
        if list(meta.get("classes", [])) != expected_classes:
            raise ValueError(
                f"classes.json has {expected_classes}, head meta has {meta.get('classes')}"
            )
        if not meta.get("wd_tag_indices") or not meta.get("selected_tags"):
            raise ValueError("race_head_meta.json is missing tag mapping")
        if len(meta["wd_tag_indices"]) != len(meta["selected_tags"]):
            raise ValueError("wd_tag_indices and selected_tags lengths do not match")
        return meta

    @staticmethod
    def _as_probabilities(values: np.ndarray) -> np.ndarray:
        """Normalize softmax probabilities or convert logits via softmax."""
        total = float(values.sum())
        looks_like_probabilities = bool(
            np.all(values >= 0.0)
            and np.all(values <= 1.0)
            and 0.0 < total <= 1.01
            and abs(total - 1.0) <= 0.05
        )
        if looks_like_probabilities:
            return values / total

        shifted = values - np.max(values)
        exponentials = np.exp(shifted)
        denominator = float(exponentials.sum())
        if not np.isfinite(denominator) or denominator <= 0.0:
            raise InferenceError("Cannot normalize model scores")
        return exponentials / denominator
