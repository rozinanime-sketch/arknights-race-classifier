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


def _encode_varint(value: int) -> bytes:
    """Encode a non-negative integer as a protobuf base-128 varint."""
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    """Decode a protobuf base-128 varint starting at ``pos``."""
    val = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if byte < 0x80:
            return val, pos
        shift += 7


def _encode_float_value_info(name: str) -> bytes:
    """Build serialized ONNX ``ValueInfoProto`` for a float32 tensor output."""
    name_bytes = name.encode("utf-8")
    tensor_type = b"\x08\x01"  # Tensor.elem_type = FLOAT (1)
    type_proto = b"\x0a" + _encode_varint(len(tensor_type)) + tensor_type
    return (
        b"\x0a"
        + _encode_varint(len(name_bytes))
        + name_bytes
        + b"\x12"
        + _encode_varint(len(type_proto))
        + type_proto
    )


def _add_onnx_float_outputs(raw: bytes, extra_names: list[str]) -> bytes:
    """Append intermediate tensor names to ``ModelProto.graph.output`` in memory.

    Allows reading ConvNeXt penultimate embeddings and spatial feature maps from
    the unmodified ``wd14_model.onnx`` backbone without extra dependencies or disk edits.
    """
    if not extra_names:
        return raw
    extra_blobs = b"".join(
        b"\x62" + _encode_varint(len(vi)) + vi
        for vi in (_encode_float_value_info(name) for name in extra_names)
    )
    mv = memoryview(raw)
    pos = 0
    total = len(mv)
    while pos < total:
        key, after_key = _read_varint(mv, pos)
        field_num = key >> 3
        wire_type = key & 7
        if wire_type == 0:
            _, pos = _read_varint(mv, after_key)
        elif wire_type == 1:
            pos = after_key + 8
        elif wire_type == 5:
            pos = after_key + 4
        elif wire_type == 2:
            length, body_start = _read_varint(mv, after_key)
            body_end = body_start + length
            if field_num == 7:  # ModelProto.graph
                new_len = _encode_varint(length + len(extra_blobs))
                return (
                    raw[:after_key]
                    + new_len
                    + raw[body_start:body_end]
                    + extra_blobs
                    + raw[body_end:]
                )
            pos = body_end
        else:
            raise ValueError(f"Unsupported ONNX protobuf wire type: {wire_type}")
    raise ValueError("ONNX ModelProto is missing GraphProto field")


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
        self._backbone_spatial_output: str | None = None
        self._backbone_emb_output: str | None = None
        self._head_session: Any | None = None
        self._head_input_name: str | None = None
        self._head_vis_input_name: str | None = None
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

        head_vis_input_name: str | None = None
        spatial_output: str | None = None
        emb_output: str | None = None
        extra_outputs: list[str] = []
        if len(h_inputs) >= 2:
            head_vis_input_name = h_inputs[1].name
            vis_shape = list(h_inputs[1].shape)
            expected_vis = int(meta.get("vis_features", 4096))
            if len(vis_shape) != 2 or vis_shape[1] != expected_vis:
                raise ValueError(
                    f"Head ONNX visual input {vis_shape} does not match {expected_vis}"
                )
            spatial_output = str(
                meta.get("spatial_output_name")
                or "StatefulPartitionedCall/ConvNextBV1/add_35/add:0"
            )
            emb_output = str(
                meta.get("embedding_output_name")
                or "StatefulPartitionedCall/ConvNextBV1/predictions_norm/add:0"
            )
            extra_outputs = [spatial_output, emb_output]

        if extra_outputs:
            backbone_bytes = _add_onnx_float_outputs(backbone_path.read_bytes(), extra_outputs)
            backbone_sess = ort.InferenceSession(
                backbone_bytes,
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        else:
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
        b_out_names = {out.name for out in b_outputs}
        if spatial_output is not None and spatial_output not in b_out_names:
            raise ValueError(f"Backbone ONNX is missing spatial output: {spatial_output}")
        if emb_output is not None and emb_output not in b_out_names:
            raise ValueError(f"Backbone ONNX is missing embedding output: {emb_output}")

        self._backbone_session = backbone_sess
        self._backbone_input_name = b_inputs[0].name
        self._backbone_output_name = b_outputs[0].name
        self._backbone_spatial_output = spatial_output
        self._backbone_emb_output = emb_output
        self._head_session = head_sess
        self._head_input_name = h_inputs[0].name
        self._head_vis_input_name = head_vis_input_name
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
                full_logits, selected_vec, marker_vec, vis_full = self._head_logits(tensor)
                if head_tensor is not None:
                    head_logits, head_selected_vec, head_marker_vec, _ = self._head_logits(
                        head_tensor, vis_vec=vis_full
                    )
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
        self,
        tensor: np.ndarray,
        *,
        vis_vec: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Run backbone + head for one preprocessed view.

        When the loaded head uses hybrid visual-spatial inputs and ``vis_vec`` is
        not already supplied, extracts the ConvNeXt penultimate 1024D embedding and
        14x14 spatial trigger pools in the same backbone pass.
        """
        assert self._backbone_session is not None
        assert self._backbone_input_name is not None
        assert self._backbone_output_name is not None
        assert self._head_session is not None
        assert self._head_input_name is not None
        assert self._head_output_name is not None
        assert self._tag_indices is not None

        need_vis = self._head_vis_input_name is not None and vis_vec is None
        out_names = [self._backbone_output_name]
        if need_vis:
            assert self._backbone_spatial_output is not None
            assert self._backbone_emb_output is not None
            out_names.extend([self._backbone_spatial_output, self._backbone_emb_output])

        b_results = self._backbone_session.run(
            out_names,
            {self._backbone_input_name: tensor[np.newaxis, ...]},
        )
        probs_all = np.asarray(b_results[0], dtype=np.float32).reshape(-1)
        if probs_all.min() < 0.0 or probs_all.max() > 1.0:
            probs_all = 1.0 / (1.0 + np.exp(-np.clip(probs_all, -50.0, 50.0)))

        if need_vis:
            vis_vec = self._pool_spatial_features(b_results[1], b_results[2])

        selected_vec = probs_all[self._tag_indices].astype(np.float32)
        marker_vec = (
            probs_all[self._marker_wd_indices].astype(np.float32)
            if self._marker_wd_indices is not None
            else None
        )
        head_feed: dict[str, np.ndarray] = {self._head_input_name: selected_vec[np.newaxis, ...]}
        if self._head_vis_input_name is not None:
            assert vis_vec is not None
            head_feed[self._head_vis_input_name] = vis_vec

        logits = self._head_session.run([self._head_output_name], head_feed)[0]
        return np.asarray(logits, dtype=np.float32).reshape(-1), selected_vec, marker_vec, vis_vec

    @staticmethod
    def _pool_spatial_features(fmap: np.ndarray, emb: np.ndarray) -> np.ndarray:
        """L2-normalize global embedding + upper/lower/max spatial zones from 14x14 map."""
        fm = np.asarray(fmap, dtype=np.float32)[0]
        emb_vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        top_pool = fm[:, :6, 2:12].mean(axis=(1, 2))
        bot_pool = fm[:, 7:, 1:13].mean(axis=(1, 2))
        max_pool = fm.max(axis=(1, 2))
        parts = []
        for vec in (emb_vec, top_pool, bot_pool, max_pool):
            norm = max(float(np.linalg.norm(vec)), 1e-6)
            parts.append((vec / norm).astype(np.float32))
        return np.concatenate(parts, axis=0)[np.newaxis, ...]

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
