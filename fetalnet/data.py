"""CSV manifests, preprocessing, and patient-wise splits.

Image paths in a manifest are absolute or relative to that CSV file.
Patients are assigned to exactly one of train, val, and test.
"""

from __future__ import annotations

import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
TEMPLATE_COLUMNS = ["image_path", "label", "patient_id", "sequence_id", "frame_index"]
REQUIRED_COLUMNS = ["image_path", "label", "patient_id"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLIT_NAMES = ("train", "val", "test")


def resolve_image_path(value: str, manifest_dir: Path) -> Path:
    path = Path(value.strip())
    if path.is_absolute():
        return path
    return (manifest_dir / path).resolve()


def path_for_manifest(image: Path, manifest_file: Path) -> str:
    """Store a path relative to the manifest when the OS allows it."""
    image = image.resolve()
    base = manifest_file.parent.resolve()
    try:
        return image.relative_to(base).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(image, base)).as_posix()
        except ValueError:
            return str(image)


def _blank(series: pd.Series) -> pd.Series:
    text = series.map(lambda value: "" if pd.isna(value) else str(value).strip())
    return text.eq("")


def read_manifest(path: Path | str) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    if len(set(frame.columns)) != len(frame.columns):
        raise ValueError(f"Manifest has duplicate column names: {path}")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Manifest {path} is missing required columns: {', '.join(missing)}")
    frame = frame.loc[~frame.apply(lambda row: all(str(value).strip() == "" for value in row), axis=1)]
    frame = frame.reset_index(drop=True)
    for column in frame.columns:
        frame[column] = frame[column].map(lambda value: "" if pd.isna(value) else str(value).strip())
    if frame.empty:
        raise ValueError(f"Manifest has no rows: {path}")
    if _blank(frame["image_path"]).any():
        raise ValueError(f"Manifest {path} has rows with an empty image_path")
    frame["_resolved_path"] = [
        str(resolve_image_path(value, path.parent)) for value in frame["image_path"]
    ]
    return frame


def require_patient_ids(frame: pd.DataFrame) -> None:
    missing = _blank(frame["patient_id"])
    if missing.any():
        examples = frame.loc[missing, "image_path"].head(10).tolist()
        raise ValueError(
            "Splitting refuses missing patient IDs. "
            f"{int(missing.sum())} row(s) have an empty patient_id, including: {examples}"
        )


def require_labels(frame: pd.DataFrame) -> None:
    missing = _blank(frame["label"])
    if missing.any():
        examples = frame.loc[missing, "image_path"].head(10).tolist()
        raise ValueError(
            "Every row needs a label before this step. "
            f"{int(missing.sum())} row(s) have an empty label, including: {examples}"
        )


def ensure_images_exist(frame: pd.DataFrame) -> None:
    missing = [value for value in frame["_resolved_path"] if not Path(value).is_file()]
    if missing:
        preview = "\n".join(missing[:10])
        raise FileNotFoundError(f"{len(missing)} image(s) were not found, including:\n{preview}")


def iter_images(root: Path) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory not found: {root}")
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = Path(dirpath) / name
            if path.suffix.lower() in IMAGE_SUFFIXES:
                found.append(path)
    return sorted(found, key=lambda item: item.relative_to(root).as_posix().lower())


def create_manifest(root: Path | str, output: Path | str) -> pd.DataFrame:
    """Write an editable CSV template for images under ``root``."""
    root = Path(root)
    output = Path(output)
    images = iter_images(root)
    rows = []
    for image in images:
        rows.append(
            {
                "image_path": path_for_manifest(image, output),
                "label": "",
                "patient_id": "",
                "sequence_id": "",
                "frame_index": "",
            }
        )
    frame = pd.DataFrame(rows, columns=TEMPLATE_COLUMNS)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8", lineterminator="\n")
    return frame


def _largest_remainder(count: int, ratios: list[float]) -> list[int]:
    raw = [count * ratio for ratio in ratios]
    counts = [int(math.floor(value + 1e-12)) for value in raw]
    leftover = count - sum(counts)
    fractions = [raw[index] - counts[index] for index in range(len(ratios))]
    order = sorted(range(len(ratios)), key=lambda index: (fractions[index], -index), reverse=True)
    if leftover > 0:
        for step in range(leftover):
            counts[order[step]] += 1
    elif leftover < 0:
        for step in range(-leftover):
            donor = order[-(step + 1)]
            if counts[donor] > 0:
                counts[donor] -= 1
    return counts


def _majority_label(labels: pd.Series) -> str:
    counts = labels.value_counts()
    top = counts.max()
    return sorted(str(label) for label in counts[counts == top].index)[0]


def split_manifest(
    manifest: Path | str,
    output_dir: Path | str,
    seed: int = 42,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> dict:
    """Assign every patient to one split and write train.csv, val.csv, and test.csv."""
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio and val_ratio must be positive and leave a non-empty test ratio")
    source = read_manifest(manifest)
    require_patient_ids(source)
    require_labels(source)
    test_ratio = 1.0 - train_ratio - val_ratio
    ratios = [train_ratio, val_ratio, test_ratio]
    ratios = [value / sum(ratios) for value in ratios]

    patient_labels = {
        patient_id: _majority_label(group["label"])
        for patient_id, group in source.groupby("patient_id", sort=False)
    }
    if len(patient_labels) < 3:
        raise ValueError(
            "Need at least 3 distinct patient IDs so train, val, and test can each contain a patient"
        )

    by_label: dict[str, list[str]] = {}
    for patient_id, label in patient_labels.items():
        by_label.setdefault(label, []).append(patient_id)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for label in sorted(by_label):
        patients = sorted(by_label[label])
        rng.shuffle(patients)
        counts = _largest_remainder(len(patients), ratios)
        offset = 0
        for split_name, count in zip(SPLIT_NAMES, counts):
            for patient_id in patients[offset : offset + count]:
                assignment[patient_id] = split_name
            offset += count

    repairs: list[str] = []
    for target, ratio in zip(SPLIT_NAMES, ratios):
        if ratio <= 0:
            continue

        def members(split_name: str, current: dict[str, str] = assignment) -> list[str]:
            return sorted(patient_id for patient_id, split in current.items() if split == split_name)

        if members(target):
            continue
        donors = [name for name in SPLIT_NAMES if name != target and len(members(name)) > 1]
        if not donors:
            raise ValueError(
                f"Could not place any patient in the {target} split. More distinct patient IDs are required."
            )
        donor = max(donors, key=lambda name: (len(members(name)), 1 if name == "train" else 0))
        moved = members(donor)[0]
        assignment[moved] = target
        repairs.append(
            f"moved patient {moved} from {donor} to {target} so every requested split is non-empty"
        )

    for split_name, ratio in zip(SPLIT_NAMES, ratios):
        placed = sum(1 for value in assignment.values() if value == split_name)
        if ratio > 0 and placed == 0:
            raise ValueError(f"The {split_name} split has no patients")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, pd.DataFrame] = {}
    for split_name in SPLIT_NAMES:
        selected = source[source["patient_id"].map(assignment) == split_name].copy()
        destination = output_dir / f"{split_name}.csv"
        selected["image_path"] = [
            path_for_manifest(Path(value), destination) for value in selected["_resolved_path"]
        ]
        columns = [column for column in TEMPLATE_COLUMNS if column in selected.columns]
        extras = [column for column in selected.columns if column not in columns and column != "_resolved_path"]
        table = selected[columns + extras].reset_index(drop=True)
        table.to_csv(destination, index=False, encoding="utf-8", lineterminator="\n")
        written[split_name] = table

    labels = sorted(source["label"].unique())
    class_counts = {
        split_name: {label: int((table["label"] == label).sum()) for label in labels}
        for split_name, table in written.items()
    }
    duplicate_images = int(source["_resolved_path"].duplicated().sum())
    return {
        "seed": seed,
        "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "n_patients": {
            split_name: int(table["patient_id"].nunique()) for split_name, table in written.items()
        },
        "n_images": {split_name: int(len(table)) for split_name, table in written.items()},
        "class_counts": class_counts,
        "repairs": repairs,
        "duplicate_image_paths": duplicate_images,
        "output_dir": str(output_dir),
    }


def format_split_summary(summary: dict) -> str:
    counts = summary["class_counts"]
    labels = sorted({label for split_counts in counts.values() for label in split_counts})
    header = f"{'class':<24} {'train':>8} {'val':>8} {'test':>8}"
    lines = [
        f"Patient-wise split (seed {summary['seed']})",
        "Each patient is in exactly one of train, val, and test.",
        "",
        f"{'':<24} {'train':>8} {'val':>8} {'test':>8}",
        f"{'patients':<24} {summary['n_patients']['train']:>8} {summary['n_patients']['val']:>8} {summary['n_patients']['test']:>8}",
        f"{'images':<24} {summary['n_images']['train']:>8} {summary['n_images']['val']:>8} {summary['n_images']['test']:>8}",
        "",
        header,
    ]
    for label in labels:
        lines.append(
            f"{label:<24} {counts['train'].get(label, 0):>8} {counts['val'].get(label, 0):>8} {counts['test'].get(label, 0):>8}"
        )
    if summary["repairs"]:
        lines.extend(["", "Adjustments:"])
        lines.extend(f"- {item}" for item in summary["repairs"])
    if summary["duplicate_image_paths"]:
        lines.append(f"Duplicate image paths: {summary['duplicate_image_paths']}")
    lines.extend(
        [
            "",
            f"Wrote {summary['output_dir']}/train.csv, val.csv, and test.csv",
            "Revise the split at the patient level if a class you need is absent from a split.",
        ]
    )
    return "\n".join(lines)


def assert_no_patient_overlap(*frames: pd.DataFrame) -> None:
    seen: dict[str, int] = {}
    for index, frame in enumerate(frames):
        for patient_id in frame["patient_id"].unique():
            if patient_id in seen:
                raise ValueError(
                    f"Patient {patient_id} appears in more than one split. "
                    "Revise the CSVs so each patient is in exactly one split."
                )
            seen[patient_id] = index


def open_image(path: Path | str) -> Image.Image:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    try:
        with Image.open(path) as handle:
            transposed = ImageOps.exif_transpose(handle)
            return transposed.convert("RGB").copy()
    except OSError as exc:
        raise OSError(f"Could not read image: {path}") from exc


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    """Resize to a square and apply ImageNet normalization.

    Training augmentation is limited to a small affine jitter and contrast
    change. Horizontal flips are omitted because laterality can be meaningful
    on ultrasound views. Sequence models should pass ``train=False`` so every
    frame in a clip receives the same geometric preprocessing.
    """
    if image_size < 64:
        raise ValueError("image_size must be at least 64 so every baseline, including AlexNet, keeps a valid feature map")
    steps: list = [transforms.Resize((image_size, image_size))]
    if train:
        steps.append(transforms.RandomAffine(degrees=8, translate=(0.03, 0.03), scale=(0.95, 1.05)))
        steps.append(transforms.ColorJitter(brightness=0.1, contrast=0.1))
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)


def tensor_to_display_image(tensor: torch.Tensor) -> np.ndarray:
    """Invert ImageNet normalization and return a uint8 RGB image."""
    array = tensor.detach().cpu().float().numpy()
    if array.ndim == 4:
        array = array[0]
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)
    image = np.clip(array * std + mean, 0.0, 1.0)
    return (np.transpose(image, (1, 2, 0)) * 255).round().astype(np.uint8)


def prepare_input_image(image: Image.Image, image_size: int) -> tuple[torch.Tensor, np.ndarray]:
    """Return a 1x3xHxW batch and the resized RGB image used for display."""
    transformed = build_transforms(image_size, train=False)(image.convert("RGB"))
    display = tensor_to_display_image(transformed)
    return transformed.unsqueeze(0), display


def _class_index(label: str, class_to_idx: dict[str, int], path: str) -> int:
    if label not in class_to_idx:
        known = ", ".join(class_to_idx)
        raise ValueError(f"Label {label!r} for {path} is outside the class set: {known}")
    return class_to_idx[label]


class FetalImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, class_to_idx: dict[str, int], transform) -> None:
        self.frame = frame.reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image = open_image(row["_resolved_path"])
        label = _class_index(str(row["label"]), self.class_to_idx, row["_resolved_path"])
        return self.transform(image), label


def validate_sequences(frame: pd.DataFrame) -> pd.DataFrame:
    """Check sequence columns and return a copy with numeric frame_index."""
    if "sequence_id" not in frame.columns or "frame_index" not in frame.columns:
        raise ValueError(
            "The temporal model requires sequence_id and frame_index columns. "
            "Create them in the manifest and split that file with the same patient-wise command."
        )
    if _blank(frame["sequence_id"]).any():
        raise ValueError(
            "The temporal model requires a non-empty sequence_id for every row. "
            "Image models can leave sequence_id and frame_index blank."
        )
    if _blank(frame["frame_index"]).any():
        raise ValueError("The temporal model requires a numeric frame_index for every row")
    prepared = frame.copy()
    prepared["frame_number"] = pd.to_numeric(prepared["frame_index"], errors="coerce")
    if prepared["frame_number"].isna().any():
        examples = prepared.loc[prepared["frame_number"].isna(), "frame_index"].head(5).tolist()
        raise ValueError(f"frame_index must be numeric. Unparsed values include: {examples}")
    for sequence_id, group in prepared.groupby("sequence_id", sort=False):
        labels = sorted(group["label"].unique())
        if len(labels) != 1:
            raise ValueError(f"Sequence {sequence_id} has more than one label: {labels}")
        patients = sorted(group["patient_id"].unique())
        if len(patients) != 1:
            raise ValueError(f"Sequence {sequence_id} spans more than one patient: {patients}")
        if group["frame_number"].duplicated().any():
            raise ValueError(f"Sequence {sequence_id} has duplicate frame_index values")
    return prepared


def _sample_indices(length: int, max_frames: int) -> list[int]:
    if max_frames < 1:
        raise ValueError("max_frames must be at least 1")
    if length <= max_frames:
        return list(range(length))
    chosen: list[int] = []
    for raw in np.linspace(0, length - 1, max_frames):
        index = int(round(float(raw)))
        if not chosen or chosen[-1] != index:
            chosen.append(index)
    return chosen or [0]


class SequenceDataset(Dataset):
    """Ordered ultrasound frames, one label per sequence.

    Clips longer than ``max_frames`` keep evenly spaced frames, including the
    first and last. The loader does not invent intermediate frames.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        class_to_idx: dict[str, int],
        transform,
        max_frames: int = 16,
    ) -> None:
        prepared = validate_sequences(frame)
        self.transform = transform
        self.samples: list[tuple[list[str], int]] = []
        for sequence_id, group in prepared.groupby("sequence_id", sort=False):
            ordered = group.sort_values(["frame_number", "_resolved_path"])
            paths = ordered["_resolved_path"].tolist()
            paths = [paths[index] for index in _sample_indices(len(paths), max_frames)]
            label = _class_index(str(ordered["label"].iloc[0]), class_to_idx, sequence_id)
            self.samples.append((paths, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        paths, label = self.samples[index]
        frames = torch.stack([self.transform(open_image(path)) for path in paths], dim=0)
        return frames, label, len(paths)


def collate_sequences(batch):
    frames, labels, lengths = zip(*batch)
    max_time = max(lengths)
    channels, height, width = frames[0].shape[1:]
    packed = frames[0].new_zeros((len(batch), max_time, channels, height, width))
    for index, sequence in enumerate(frames):
        packed[index, : sequence.shape[0]] = sequence
    return packed, torch.tensor(labels, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


def make_dataset(
    frame: pd.DataFrame,
    class_names: list[str],
    image_size: int,
    model_name: str,
    train: bool,
    max_frames: int,
):
    # Sequence clips stay on the deterministic resize so consecutive frames are
    # not warped independently.
    transform = build_transforms(image_size, train=train and model_name != "temporal")
    class_to_idx = {name: index for index, name in enumerate(class_names)}
    if model_name == "temporal":
        return SequenceDataset(frame, class_to_idx, transform, max_frames=max_frames), collate_sequences
    return FetalImageDataset(frame, class_to_idx, transform), None


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    collate_fn=None,
) -> DataLoader:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if len(dataset) == 0:
        raise ValueError("Cannot build a loader from zero samples")
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
