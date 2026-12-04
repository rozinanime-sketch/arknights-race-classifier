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
    for label in labels:
        class_dir = data_dir / label
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            prediction = service.predict(path.read_bytes(), 1)
            y_true.append(label)
            y_pred.append(prediction.predicted_label)
    if not y_true:
        raise ValueError(f"No images found under {data_dir}")

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "model_version": service.model_version,
        "backend": service.backend,
        "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset": data_dir.name,
        "samples": len(y_true),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 6),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 6),
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 6),
                "recall": round(float(report[label]["recall"]), 6),
                "f1": round(float(report[label]["f1-score"]), 6),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "confusion_matrix": {
            "labels": labels,
            "matrix": matrix.astype(int).tolist(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Directory with class subfolders")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "model_metrics.json",
    )
    args = parser.parse_args()

    result = evaluate_image(args.data, Settings())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
