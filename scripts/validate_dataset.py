#!/usr/bin/env python3
"""Validate and split an image classification dataset without leakage.

Input modes
-----------
1. Metadata CSV::

    path,character,race,source,view
    canine/foo__art.png,Foo,canine,official,art

2. Class directories::

    raw/canine/Foo__art.png
    raw/feline/Bar__icon.png

The script checks image validity and size, removes exact and perceptual
duplicates, validates race labels, and creates a character-grouped
train/val/test split.

Example::

    python scripts/validate_dataset.py \
        --images raw \
        --metadata raw/manifest.csv \
        --classes model/classes.json \
        --out data/validated
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_CLASSES = {
    "aegir",
    "canine",
    "caprinae",
    "cautus",
    "durin",
    "elafia",
    "feline",
    "forte",
    "kuranta",
    "liberi",
    "phidia",
    "sankta",
    "sarkaz",
    "savra",
    "ursus",
    "vouivre",
    "zalak",
}


@dataclass
class Row:
    source_path: Path
    relative_path: str
    character: str
    race: str
    source: str = ""
    view: str = ""
    sha256: str = ""
    ahash: int = 0
    width: int = 0
    height: int = 0
    status: str = "included"
    reason: str = ""
    duplicate_of: str = ""
    split: str = ""
    extra: dict[str, str] = field(default_factory=dict)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def average_hash(image: Image.Image) -> int:
    gray = image.convert("L").resize((8, 8), Image.Resampling.BILINEAR)
    values = np.asarray(gray, dtype=np.float32)
    threshold = float(values.mean())
    bits = 0
    for value in values.ravel():
        bits = (bits << 1) | int(value > threshold)
    return bits


def hamming(left: int, right: int) -> int:
    return int((left ^ right).bit_count())


def load_metadata(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Metadata file is empty: {path}")
    if "race" not in rows[0] and "label" not in rows[0]:
        raise ValueError("Metadata must contain a 'race' or 'label' column")
    return rows


def rows_from_metadata(images_dir: Path, metadata_path: Path) -> list[Row]:
    rows = []
    for index, item in enumerate(load_metadata(metadata_path), start=2):
        raw_path = item.get("path") or item.get("file") or ""
        if not raw_path:
            raise ValueError(f"Metadata row {index} has no 'path'/'file'")
        source_path = Path(raw_path)
        if not source_path.is_absolute():
            source_path = images_dir / source_path
        character = (item.get("character") or item.get("operator") or "").strip()
        race = (item.get("race") or item.get("label") or "").strip().lower()
        if not character or not race:
            raise ValueError(f"Metadata row {index} needs character and race")
        rows.append(
            Row(
                source_path=source_path,
                relative_path=str(source_path.relative_to(images_dir))
                if source_path.is_relative_to(images_dir)
                else source_path.name,
                character=character,
                race=race,
                source=item.get("source", "").strip(),
                view=item.get("view", "").strip(),
            )
        )
    return rows


def rows_from_class_dirs(images_dir: Path) -> list[Row]:
    rows = []
    for path in sorted(images_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        race = path.parent.name.strip().lower()
        character = path.stem.split("__", 1)[0].strip()
        if not character:
            character = path.stem
        rows.append(
            Row(
                source_path=path,
                relative_path=str(path.relative_to(images_dir)),
                character=character,
                race=race,
            )
        )
    if not rows:
        raise ValueError(f"No images found under {images_dir}")
    return rows


def inspect_image(
    row: Row,
    *,
    min_width: int,
    min_height: int,
    max_file_mb: float,
    max_pixels: int,
) -> tuple[Row, str | None]:
    path = row.source_path
    if not path.is_file():
        row.status = "rejected"
        row.reason = "file_missing"
        return row, None
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        row.status = "rejected"
        row.reason = "unsupported_extension"
        return row, None
    if path.stat().st_size > max_file_mb * 1024 * 1024:
        row.status = "rejected"
        row.reason = "file_too_large"
        return row, None
    try:
        with Image.open(path) as probe:
            probe.verify()
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)
            width, height = image.size
            if width < min_width or height < min_height:
                row.status = "rejected"
                row.reason = f"too_small:{width}x{height}"
                return row, None
            if width * height > max_pixels:
                row.status = "rejected"
                row.reason = f"too_many_pixels:{width}x{height}"
                return row, None
            image = image.convert("RGB")
            row.width = width
            row.height = height
            row.ahash = average_hash(image)
            row.sha256 = file_sha256(path)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        row.status = "rejected"
        row.reason = f"invalid_image:{type(exc).__name__}"
        return row, None
    return row, None


def validate_and_split(
    *,
    images_dir: Path,
    metadata_path: Path | None,
    out_dir: Path,
    classes: set[str],
    min_width: int,
    min_height: int,
    max_file_mb: float,
    max_pixels: int,
    phash_threshold: int,
    folds: int,
    seed: int,
    materialize: bool,
) -> dict:
    if metadata_path is not None:
        rows = rows_from_metadata(images_dir, metadata_path)
    else:
        rows = rows_from_class_dirs(images_dir)

    seen_sha: dict[str, str] = {}
    accepted: list[Row] = []
    exact_duplicates = 0
    perceptual_duplicates = 0
    for row in rows:
        row, _ = inspect_image(
            row,
            min_width=min_width,
            min_height=min_height,
            max_file_mb=max_file_mb,
            max_pixels=max_pixels,
        )
        if row.status != "included":
            continue
        if row.race not in classes:
            row.status = "rejected"
            row.reason = f"unknown_race:{row.race}"
            continue
        if row.sha256 in seen_sha:
            row.status = "rejected"
            row.reason = "exact_duplicate"
            row.duplicate_of = seen_sha[row.sha256]
            exact_duplicates += 1
            continue
        if phash_threshold >= 0:
            duplicate = next(
                (
                    other
                    for other in accepted
                    if other.race == row.race
                    and other.character != row.character
                    and hamming(other.ahash, row.ahash) <= phash_threshold
                ),
                None,
            )
            if duplicate is not None:
                row.status = "rejected"
                row.reason = f"perceptual_duplicate:{hamming(duplicate.ahash, row.ahash)}"
                row.duplicate_of = duplicate.relative_path
                perceptual_duplicates += 1
                continue
        seen_sha[row.sha256] = row.relative_path
        accepted.append(row)

    if len(accepted) < 3:
        raise ValueError("Less than 3 valid images after filtering")

    labels = [row.race for row in accepted]
    groups = [row.character for row in accepted]
    class_counts = Counter(labels)
    group_counts = Counter(groups)
    warnings: list[str] = []
    if min(class_counts.values()) < 2:
        warnings.append("Some classes have fewer than 2 images")
    if min(group_counts.values()) < 2:
        warnings.append("Some characters have fewer than 2 images")
    if len(accepted) < 5 * len(class_counts):
        warnings.append("Small dataset: fewer than 5 images per class")
    if len(set(groups)) < folds:
        raise ValueError(f"Need at least {folds} character groups, got {len(set(groups))}")

    fold_assignment: dict[str, int] = {}
    try:
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        for fold, (_, test_idx) in enumerate(cv.split(accepted, labels, groups)):
            for index in test_idx:
                fold_assignment[groups[index]] = fold
    except ValueError:
        warnings.append("StratifiedGroupKFold failed; falling back to GroupShuffleSplit")
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
        train_idx, rest_idx = next(splitter.split(accepted, labels, groups))
        for index in rest_idx:
            fold_assignment[groups[index]] = 0
        rest_groups = [groups[i] for i in train_idx]
        splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=seed + 1)
        _, val_idx = next(splitter2.split([accepted[i] for i in train_idx], None, rest_groups))
        for local_index in val_idx:
            fold_assignment[groups[train_idx[local_index]]] = 1
        for index in train_idx:
            fold_assignment.setdefault(groups[index], 2)

    split_by_fold = {0: "test", 1: "val"}
    for row in accepted:
        row.split = split_by_fold.get(fold_assignment.get(row.character, 2), "train")

    if materialize:
        for split in ("train", "val", "test"):
            (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        for row in accepted:
            target_dir = out_dir / "images" / row.split / row.race
            target_dir.mkdir(parents=True, exist_ok=True)
            safe_character = re.sub(r"[^A-Za-z0-9._-]+", "_", row.character).strip("_")
            target = target_dir / f"{safe_character}__{row.source_path.name}"
            counter = 1
            while target.exists():
                target = target_dir / f"{safe_character}__{counter}__{row.source_path.name}"
                counter += 1
            try:
                target.hardlink_to(row.source_path)
            except OSError:
                shutil.copy2(row.source_path, target)

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    rejected_path = out_dir / "rejected.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "path",
                "character",
                "race",
                "source",
                "view",
                "split",
                "sha256",
                "ahash",
                "width",
                "height",
            ]
        )
        for row in sorted(accepted, key=lambda r: (r.split, r.race, r.character, r.relative_path)):
            writer.writerow(
                [
                    row.relative_path,
                    row.character,
                    row.race,
                    row.source,
                    row.view,
                    row.split,
                    row.sha256,
                    f"{row.ahash:016x}",
                    row.width,
                    row.height,
                ]
            )
    with rejected_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "reason", "duplicate_of"])
        for row in rows:
            if row.status != "included":
                writer.writerow([row.relative_path, row.reason, row.duplicate_of])

    split_counts = {
        split: dict(Counter(row.race for row in accepted if row.split == split))
        for split in ("train", "val", "test")
    }
    group_splits: dict[str, set[str]] = defaultdict(set)
    for row in accepted:
        group_splits[row.character].add(row.split)
    leaking_groups = {
        group: sorted(splits) for group, splits in group_splits.items() if len(splits) > 1
    }

    summary = {
        "images_dir": str(images_dir),
        "metadata": str(metadata_path) if metadata_path else None,
        "out_dir": str(out_dir),
        "total_rows": len(rows),
        "included": len(accepted),
        "rejected": len(rows) - len(accepted),
        "exact_duplicates": exact_duplicates,
        "perceptual_duplicates": perceptual_duplicates,
        "classes": dict(sorted(class_counts.items())),
        "characters": len(group_counts),
        "splits": split_counts,
        "group_leaks": leaking_groups,
        "warnings": warnings,
        "settings": {
            "min_width": min_width,
            "min_height": min_height,
            "max_file_mb": max_file_mb,
            "max_pixels": max_pixels,
            "phash_threshold": phash_threshold,
            "folds": folds,
            "seed": seed,
        },
        "artifacts": {
            "manifest": str(manifest_path),
            "rejected": str(rejected_path),
            "images": str(out_dir / "images") if materialize else None,
        },
    }
    (out_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _load_classes(path: Path | None) -> set[str]:
    if path is None:
        return set(DEFAULT_CLASSES)
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = payload.get("classes") if isinstance(payload, dict) else payload
    if not isinstance(raw, list):
        raise ValueError("Classes file must be a JSON list or {'classes': [...]}")
    return {str(item).strip().lower() for item in raw}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="raw images directory")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="optional CSV with path/character/race",
    )
    parser.add_argument("--classes", type=Path, default=None, help="optional JSON class list")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--min-width", type=int, default=128)
    parser.add_argument("--min-height", type=int, default=128)
    parser.add_argument("--max-file-mb", type=float, default=25.0)
    parser.add_argument("--max-pixels", type=int, default=40_000_000)
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=4,
        help="perceptual duplicate Hamming threshold; -1 disables",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--materialize",
        action="store_true",
        help="hardlink/copy into out/images/{split}/{race}",
    )
    args = parser.parse_args(argv)

    if not args.images.is_dir():
        parser.error(f"--images is not a directory: {args.images}")
    classes = _load_classes(args.classes)
    summary = validate_and_split(
        images_dir=args.images,
        metadata_path=args.metadata,
        out_dir=args.out,
        classes=classes,
        min_width=args.min_width,
        min_height=args.min_height,
        max_file_mb=args.max_file_mb,
        max_pixels=args.max_pixels,
        phash_threshold=args.phash_threshold,
        folds=args.folds,
        seed=args.seed,
        materialize=args.materialize,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
