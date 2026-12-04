#!/usr/bin/env python3
"""Offline evaluation for the Arknights race image classifier.

Expected directory layout::

    data/eval/canine/*.png
    data/eval/feline/*.png
    data/eval/liberi/*.png

The API only serves the resulting JSON report; it never computes quality
metrics from live prediction requests.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.model_service import ModelService  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def evaluate_image(data_dir: Path, settings: Settings) -> dict:
    service = ModelService(settings)
    service.load()
    labels = service.classes
    y_true: list[str] = []
    y_pred: list[str] = []
    samples_out: list[dict[str, object]] = []
    confs_right: list[float] = []
    confs_wrong: list[float] = []

    for label in labels:
        class_dir = data_dir / label
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            prediction = service.predict(path.read_bytes(), 1)
            ok = prediction.predicted_label == label
            conf = float(prediction.confidence)
            y_true.append(label)
            y_pred.append(prediction.predicted_label)
            (confs_right if ok else confs_wrong).append(conf)
            samples_out.append({
                "file": f"{label}/{path.name}",
                "true": label,
                "pred": prediction.predicted_label,
                "confidence": round(conf, 4),
                "correct": ok,
            })
    if not y_true:
        raise ValueError(f"No images found under {data_dir}")

    present_labels = [lbl for lbl in labels if lbl in set(y_true)]
    report = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=present_labels)
    high_80 = [s for s in samples_out if float(s["confidence"]) >= 0.80]
    high_80_acc = (
        sum(1 for s in high_80 if s["correct"]) / len(high_80) if high_80 else 0.0
    )
    return {
        "model_version": service.model_version,
        "backend": service.backend,
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": data_dir.name,
        "samples": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 6),
        "mean_conf_correct": round(sum(confs_right) / max(len(confs_right), 1), 4),
        "mean_conf_wrong": round(sum(confs_wrong) / max(len(confs_wrong), 1), 4),
        "high_conf_80_samples": len(high_80),
        "high_conf_80_accuracy": round(float(high_80_acc), 4),
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 6),
                "recall": round(float(report[label]["recall"]), 6),
                "f1": round(float(report[label]["f1-score"]), 6),
                "support": int(report[label]["support"]),
            }
            for label in present_labels
        },
        "confusion_matrix": {
            "labels": present_labels,
            "matrix": matrix.astype(int).tolist(),
        },
        "per_sample": samples_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Directory with class subfolders")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path",
    )
    parser.add_argument(
        "--show-samples",
        action="store_true",
        help="Print per-image predictions table before summary JSON",
    )
    args = parser.parse_args()

    result = evaluate_image(args.data, Settings())
    if args.show_samples:
        for row in result["per_sample"]:
            mark = "OK " if row["correct"] else "ERR"
            print(
                f"[{mark}] {row['file']:36s} true={row['true']:8s} -> "
                f"pred={row['pred']:8s} ({row['confidence']*100:5.1f}%)"
            )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    summary = {k: v for k, v in result.items() if k != "per_sample"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
