"""Local image-storage and dataset-manifest helpers for the FetalNet interface."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterable

from PIL import Image

from fetalnet.data import IMAGE_SUFFIXES, path_for_manifest


DATASET_COLUMNS = ["image_path", "label", "patient_id", "sequence_id", "frame_index"]


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    return value.strip("-. ") or "upload"


def save_uploads(files: Iterable, destination: Path) -> list[dict]:
    destination.mkdir(parents=True, exist_ok=True)
    saved = []
    for upload in files:
        name = safe_name(upload.name)
        target = destination / name
        counter = 1
        while target.exists():
            target = destination / f"{target.stem}-{counter}{target.suffix.lower()}"
            counter += 1

        upload.seek(0)
        with Image.open(upload) as image:
            image.verify()
        upload.seek(0)
        target.write_bytes(upload.getvalue())
        saved.append({"name": target.name, "path": str(target.resolve()), "size": target.stat().st_size})
    return saved


def list_images(root: Path) -> list[dict]:
    root = Path(root)
    if not root.exists():
        return []

    items = []
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix().lower()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            items.append(
                {
                    "name": path.name,
                    "relative_path": path.relative_to(root).as_posix(),
                    "path": str(path.resolve()),
                    "size": path.stat().st_size,
                }
            )
    return items


def delete_image(root: Path, relative_path: str) -> None:
    root = Path(root).resolve()
    target = (root / relative_path).resolve()
    if root not in target.parents:
        raise ValueError("Invalid image path")
    if target.is_file():
        target.unlink()


def read_manifest(path: Path) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_manifest(path: Path, rows: Iterable[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DATASET_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: str(row.get(column, "")) for column in DATASET_COLUMNS})
    return path


def upsert_manifest_rows(path: Path, root: Path, rows: Iterable[dict]) -> Path:
    root = Path(root).resolve()
    manifest_rows = []
    for row in rows:
        raw_path = Path(str(row["image_path"]))
        if raw_path.is_absolute():
            image_path = raw_path.resolve()
        else:
            image_path = (path.parent / raw_path).resolve()
            if not image_path.is_file():
                image_path = (root / raw_path).resolve()
        relative = path_for_manifest(image_path, path)
        manifest_rows.append(
            {
                "image_path": relative,
                "label": str(row.get("label", "")).strip(),
                "patient_id": str(row.get("patient_id", "")).strip(),
                "sequence_id": str(row.get("sequence_id", "")).strip(),
                "frame_index": str(row.get("frame_index", "")).strip(),
            }
        )
    return write_manifest(path, manifest_rows)
