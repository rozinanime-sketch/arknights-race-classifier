"""Tests for scripts/validate_dataset.py."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image

from scripts.validate_dataset import validate_and_split


def _make_image(
    path: Path,
    color: tuple[int, int, int],
    size: tuple[int, int] = (256, 256),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


def test_validator_deduplicates_filters_and_groups(tmp_path) -> None:
    raw = tmp_path / "raw"
    rows = []
    colors = [(i * 15, i * 10, i * 5) for i in range(15)]
    index = 0
    for race in ("canine", "feline", "liberi"):
        for character_index in range(5):
            name = f"{race}_{character_index}"
            path = raw / race / f"{name}.png"
            _make_image(path, colors[index])
            rows.append(
                {
                    "path": str(path.relative_to(raw)),
                    "character": name,
                    "race": race,
                    "source": "unit",
                    "view": "icon",
                }
            )
            index += 1

    duplicate = raw / "canine" / "duplicate.png"
    duplicate.write_bytes((raw / "canine" / "canine_0.png").read_bytes())
    rows.append(
        {
            "path": "canine/duplicate.png",
            "character": "canine_0",
            "race": "canine",
            "source": "unit",
            "view": "icon",
        }
    )

    bad = raw / "bad.jpg"
    bad.write_bytes(b"not an image")
    rows.append({"path": "bad.jpg", "character": "bad", "race": "canine"})

    small = raw / "small.png"
    _make_image(small, (1, 2, 3), size=(64, 64))
    rows.append({"path": "small.png", "character": "small", "race": "canine"})

    alien = raw / "alien.png"
    _make_image(alien, (9, 9, 9))
    rows.append({"path": "alien.png", "character": "alien", "race": "alien"})

    metadata = raw / "manifest.csv"
    with metadata.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "character", "race", "source", "view"])
        writer.writeheader()
        writer.writerows(rows)

    out = tmp_path / "validated"
    summary = validate_and_split(
        images_dir=raw,
        metadata_path=metadata,
        out_dir=out,
        classes={"canine", "feline", "liberi"},
        min_width=128,
        min_height=128,
        max_file_mb=25,
        max_pixels=40_000_000,
        phash_threshold=-1,
        folds=5,
        seed=42,
        materialize=True,
    )

    assert summary["total_rows"] == 19
    assert summary["included"] == 15
    assert summary["rejected"] == 4
    assert summary["exact_duplicates"] == 1
    assert summary["group_leaks"] == {}
    assert summary["splits"]["test"] == {"canine": 1, "feline": 1, "liberi": 1}
    assert summary["splits"]["val"] == {"canine": 1, "feline": 1, "liberi": 1}
    assert summary["splits"]["train"] == {"canine": 3, "feline": 3, "liberi": 3}

    with (out / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    assert len(manifest) == 15
    split_by_character: dict[str, set[str]] = {}
    for row in manifest:
        split_by_character.setdefault(row["character"], set()).add(row["split"])
    assert all(len(splits) == 1 for splits in split_by_character.values())

    assert len(list((out / "images" / "test").rglob("*.png"))) == 3
    assert (out / "dataset_summary.json").is_file()
    assert (out / "rejected.csv").is_file()
