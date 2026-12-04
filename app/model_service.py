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
from .preprocessing import (
    InvalidImageError,
    make_lower_tail_crop,
    make_upper_head_crop,
    preprocess_image,
)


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
        self._head_marker_input_name: str | None = None
        self._head_vis_input_name: str | None = None
        self._vis_features: int = 0
        self._head_output_name: str | None = None
        self._tag_indices: np.ndarray | None = None
        self._tag_names: tuple[str, ...] = ()
        self._marker_tags: tuple[str, ...] = ()
        self._marker_wd_indices: np.ndarray | None = None
        self._classes: tuple[str, ...] = ()
        self._full_blend: float = 1.0
        self._head_blend: float = 0.0
        self._tail_blend: float = 0.0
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

        marker_tags = meta.get("marker_tags") or []
        marker_idx = meta.get("marker_wd_indices") or []
        marker_wd_indices = (
            np.array([int(i) for i in marker_idx], dtype=np.int64)
            if marker_tags and len(marker_tags) == len(marker_idx)
            else None
        )

        head_marker_input_name: str | None = None
        head_vis_input_name: str | None = None
        vis_features = 0
        spatial_output: str | None = None
        emb_output: str | None = None
        extra_outputs: list[str] = []

        if len(h_inputs) >= 3:
            head_marker_input_name = h_inputs[1].name
            m_shape = list(h_inputs[1].shape)
            if (
                marker_wd_indices is None
                or len(m_shape) != 2
                or m_shape[1] != len(marker_wd_indices)
            ):
                raise ValueError(
                    f"Head ONNX marker input {m_shape} does not match marker_wd_indices"
                )
            head_vis_input_name = h_inputs[2].name
            vis_slot = h_inputs[2]
        elif len(h_inputs) == 2:
            head_vis_input_name = h_inputs[1].name
            vis_slot = h_inputs[1]
        else:
            vis_slot = None

        if vis_slot is not None:
            vis_shape = list(vis_slot.shape)
            vis_features = int(meta.get("vis_features", 4096))
            if len(vis_shape) != 2 or vis_shape[1] != vis_features:
                raise ValueError(
                    f"Head ONNX visual input {vis_shape} does not match {vis_features}"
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
        self._head_marker_input_name = head_marker_input_name
        self._head_vis_input_name = head_vis_input_name
        self._vis_features = vis_features
        self._head_output_name = h_outputs[0].name
        self._tag_indices = tag_indices
        self._tag_names = tuple(str(t) for t in meta["selected_tags"])
        if marker_wd_indices is not None:
            self._marker_tags = tuple(str(t) for t in marker_tags)
            self._marker_wd_indices = marker_wd_indices
        else:
            self._marker_tags = ()
            self._marker_wd_indices = None
        self._classes = tuple(classes)
        view_weights = meta.get("view_weights")
        if isinstance(view_weights, list) and len(view_weights) == 3:
            wf, wh, wt = (max(0.0, float(v)) for v in view_weights)
        else:
            wh = min(max(float(meta.get("head_blend") or 0.0), 0.0), 1.0)
            wt = min(max(float(meta.get("tail_blend") or 0.0), 0.0), 1.0)
            wf = max(0.0, 1.0 - wh - wt)
        total_w = wf + wh + wt
        if total_w <= 0.0:
            wf, wh, wt = 1.0, 0.0, 0.0
        else:
            wf, wh, wt = wf / total_w, wh / total_w, wt / total_w
        self._full_blend = wf
        self._head_blend = wh
        self._tail_blend = wt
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

        tail_tensor: np.ndarray | None = None
        if self._tail_blend > 0.0 or (
            self._head_vis_input_name is not None and self._vis_features >= 6144
        ):
            try:
                tail_bytes = make_lower_tail_crop(
                    image_bytes, max_pixels=self._settings.max_image_pixels
                )
            except InvalidImageError:
                tail_bytes = None
            if tail_bytes is not None:
                tail_tensor = preprocess_image(
                    tail_bytes,
                    target_size=self._input_size,
                    max_pixels=self._settings.max_image_pixels,
                )

        with self._inference_lock:
            try:
                need_vis = self._head_vis_input_name is not None
                probs_full, fmap_full, emb_full = self._run_backbone(
                    tensor, need_spatial=need_vis, need_emb=need_vis
                )
                probs_head = (
                    self._run_backbone(head_tensor, need_spatial=False, need_emb=False)[0]
                    if head_tensor is not None
                    else probs_full
                )
                if tail_tensor is not None:
                    need_tail_emb = need_vis and self._vis_features >= 6144
                    probs_tail, _, emb_tail = self._run_backbone(
                        tail_tensor, need_spatial=False, need_emb=need_tail_emb
                    )
                else:
                    probs_tail = probs_full
                    emb_tail = emb_full

                vis_vec = (
                    self._pool_spatial_features(
                        fmap_full,
                        emb_full,
                        emb_tail=emb_tail,
                        expected_vis=self._vis_features,
                    )
                    if need_vis
                    else None
                )
                probs_max = np.maximum(probs_full, np.maximum(probs_head, probs_tail))
                selected_vec = probs_max[self._tag_indices].astype(np.float32)
                marker_vec = (
                    probs_max[self._marker_wd_indices].astype(np.float32)
                    if self._marker_wd_indices is not None
                    else None
                )

                assert self._tag_indices is not None
                full_logits = self._run_head(
                    probs_full[self._tag_indices].astype(np.float32), marker_vec, vis_vec
                )
                if head_tensor is None and tail_tensor is None:
                    logits_vec = full_logits
                else:
                    logits_vec = self._full_blend * full_logits
                    w_used = self._full_blend
                    if self._head_blend > 0.0:
                        head_logits = (
                            self._run_head(
                                probs_head[self._tag_indices].astype(np.float32),
                                marker_vec,
                                vis_vec,
                            )
                            if head_tensor is not None
                            else full_logits
                        )
                        logits_vec = logits_vec + self._head_blend * head_logits
                        w_used += self._head_blend
                    if self._tail_blend > 0.0:
                        tail_logits = (
                            self._run_head(
                                probs_tail[self._tag_indices].astype(np.float32),
                                marker_vec,
                                vis_vec,
                            )
                            if tail_tensor is not None
                            else full_logits
                        )
                        logits_vec = logits_vec + self._tail_blend * tail_logits
                        w_used += self._tail_blend
                    if w_used > 0.0 and abs(w_used - 1.0) > 1e-6:
                        logits_vec = logits_vec / w_used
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

    def _run_backbone(
        self,
        tensor: np.ndarray,
        *,
        need_spatial: bool,
        need_emb: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Run WD14 ConvNeXt on one view and return probs plus optional visual tensors."""
        assert self._backbone_session is not None
        assert self._backbone_input_name is not None
        assert self._backbone_output_name is not None

        out_names = [self._backbone_output_name]
        spatial_idx = -1
        emb_idx = -1
        if need_spatial:
            assert self._backbone_spatial_output is not None
            spatial_idx = len(out_names)
            out_names.append(self._backbone_spatial_output)
        if need_emb:
            assert self._backbone_emb_output is not None
            emb_idx = len(out_names)
            out_names.append(self._backbone_emb_output)

        results = self._backbone_session.run(
            out_names,
            {self._backbone_input_name: tensor[np.newaxis, ...]},
        )
        probs_all = np.asarray(results[0], dtype=np.float32).reshape(-1)
        if probs_all.min() < 0.0 or probs_all.max() > 1.0:
            probs_all = 1.0 / (1.0 + np.exp(-np.clip(probs_all, -50.0, 50.0)))
        fmap = results[spatial_idx] if spatial_idx >= 0 else None
        emb = results[emb_idx] if emb_idx >= 0 else None
        return probs_all, fmap, emb

    def _run_head(
        self,
        selected_vec: np.ndarray,
        marker_vec: np.ndarray | None,
        vis_vec: np.ndarray | None,
    ) -> np.ndarray:
        """Run the PyTorch-exported ONNX head (supports 1-, 2-, and 3-input variants)."""
        assert self._head_session is not None
        assert self._head_input_name is not None
        assert self._head_output_name is not None

        feed: dict[str, np.ndarray] = {self._head_input_name: selected_vec[np.newaxis, ...]}
        if self._head_marker_input_name is not None:
            assert marker_vec is not None
            feed[self._head_marker_input_name] = marker_vec[np.newaxis, ...]
        if self._head_vis_input_name is not None:
            assert vis_vec is not None
            feed[self._head_vis_input_name] = vis_vec

        logits = self._head_session.run([self._head_output_name], feed)[0]
        return np.asarray(logits, dtype=np.float32).reshape(-1)

    @staticmethod
    def _pool_spatial_features(
        fmap: np.ndarray | None,
        emb: np.ndarray | None,
        *,
        emb_tail: np.ndarray | None = None,
        expected_vis: int = 4096,
    ) -> np.ndarray:
        """L2-normalize global, upper, lower, peak, lateral-tail, and tail-crop vectors."""
        assert fmap is not None and emb is not None
        fm = np.asarray(fmap, dtype=np.float32)[0]
        emb_vec = np.asarray(emb, dtype=np.float32).reshape(-1)
        top_pool = fm[:, :6, 2:12].mean(axis=(1, 2))
        bot_pool = fm[:, 7:, 1:13].mean(axis=(1, 2))
        max_pool = fm.max(axis=(1, 2))
        vecs: list[np.ndarray] = [emb_vec, top_pool, bot_pool, max_pool]
        if expected_vis >= 5120:
            side_bot = np.concatenate([fm[:, 6:, :5], fm[:, 6:, 9:]], axis=2).mean(axis=(1, 2))
            vecs.append(side_bot)
        if expected_vis >= 6144:
            raw_tail = emb_tail if emb_tail is not None else emb
            vecs.append(np.asarray(raw_tail, dtype=np.float32).reshape(-1))
        parts = []
        for vec in vecs:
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
