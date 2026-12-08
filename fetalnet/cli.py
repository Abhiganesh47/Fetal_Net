"""Command-line workflows for manifests, patient-wise splits, training, and evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fetalnet import DISCLAIMER, __version__

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetalnet",
        description="Fetal ultrasound classification research prototype. Not for clinical use.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"fetalnet {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    manifest = commands.add_parser("manifest", help="Write a CSV template for images in a directory")
    manifest.add_argument("root", type=Path, help="Directory of source images, usually Dataset/Raw")
    manifest.add_argument("--output", type=Path, required=True, help="CSV path to create")
    manifest.set_defaults(func=cmd_manifest)

    split = commands.add_parser("split", help="Assign each patient to one of train, val, and test")
    split.add_argument("manifest", type=Path)
    split.add_argument("--output-dir", type=Path, required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--train-ratio", type=float, default=0.7)
    split.add_argument("--val-ratio", type=float, default=0.15)
    split.set_defaults(func=cmd_split)

    train = commands.add_parser("train", help="Train on train.csv and checkpoint on val.csv loss")
    train.add_argument("--manifest-dir", type=Path, required=True)
    train.add_argument("--model", required=True, choices=["alexnet", "resnet18", "fetalnet", "temporal"])
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--patience", type=int, default=7)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--image-size", type=int, default=224)
    train.add_argument("--max-frames", type=int, default=16)
    train.add_argument("--num-workers", type=int, default=0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    train.set_defaults(func=cmd_train)

    evaluate = commands.add_parser("evaluate", help="Score one manifest once, usually the test split")
    evaluate.add_argument("checkpoint", type=Path)
    evaluate.add_argument("manifest", type=Path)
    evaluate.add_argument("--output", type=Path, default=None, help="JSON metrics path")
    evaluate.add_argument("--figure", type=Path, default=None, help="Optional confusion-matrix PNG")
    evaluate.add_argument("--batch-size", type=int, default=8)
    evaluate.add_argument("--num-workers", type=int, default=0)
    evaluate.set_defaults(func=cmd_evaluate)

    return parser


def cmd_manifest(args: argparse.Namespace) -> None:
    from fetalnet.data import create_manifest

    frame = create_manifest(args.root, args.output)
    print(f"Wrote {len(frame)} image row(s) to {args.output}")
    print("Fill in label and patient_id before splitting. Leave sequence columns blank unless you train the temporal model.")


def cmd_split(args: argparse.Namespace) -> None:
    from fetalnet.data import format_split_summary, split_manifest

    summary = split_manifest(
        args.manifest,
        args.output_dir,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )
    print(format_split_summary(summary))


def cmd_train(args: argparse.Namespace) -> None:
    from fetalnet.data import (
        assert_no_patient_overlap,
        ensure_images_exist,
        make_dataset,
        make_loader,
        read_manifest,
        require_labels,
        require_patient_ids,
    )
    from fetalnet.engine import fit, read_patient_ids, save_checkpoint, seed_everything, select_device
    from fetalnet.models import build_model

    seed_everything(args.seed)
    manifest_dir = args.manifest_dir
    train_frame = read_manifest(manifest_dir / "train.csv")
    val_frame = read_manifest(manifest_dir / "val.csv")
    require_patient_ids(train_frame)
    require_patient_ids(val_frame)
    require_labels(train_frame)
    require_labels(val_frame)
    assert_no_patient_overlap(train_frame, val_frame)
    test_csv = manifest_dir / "test.csv"
    if test_csv.is_file():
        test_ids = read_patient_ids(test_csv)
        overlap = (set(train_frame["patient_id"]) | set(val_frame["patient_id"])) & test_ids
        if overlap:
            examples = ", ".join(sorted(overlap)[:10])
            raise ValueError(f"Patient IDs appear in test.csv and another split: {examples}")
        print("Checked patient IDs in test.csv for overlap only. Test labels were not used.")
    ensure_images_exist(train_frame)
    ensure_images_exist(val_frame)

    class_names = sorted(set(train_frame["label"]))
    unknown = sorted(set(val_frame["label"]) - set(class_names))
    if unknown:
        raise ValueError(
            "Validation labels are missing from the train split: "
            + ", ".join(unknown)
            + ". Revise the patient-wise split so those classes can be learned."
        )
    if len(class_names) < 2:
        raise ValueError("The train split needs at least two classes")

    device = select_device("auto")
    print(f"device: {device}")
    print(f"model: {args.model}")
    print(f"classes ({len(class_names)}): {', '.join(class_names)}")
    def _counts(frame) -> str:
        counts = frame["label"].value_counts().sort_index()
        return ", ".join(f"{label}={int(count)}" for label, count in counts.items())

    print(f"train images: {len(train_frame)} across {train_frame['patient_id'].nunique()} patients ({_counts(train_frame)})")
    print(f"val images: {len(val_frame)} across {val_frame['patient_id'].nunique()} patients ({_counts(val_frame)})")
    if args.pretrained:
        print("pretrained initialization: on (torchvision may download weights on first use)")
    else:
        print("pretrained initialization: off")
    if args.model == "temporal":
        print("temporal preprocessing is deterministic so frames in a clip are not augmented independently")

    train_data, train_collate = make_dataset(
        train_frame, class_names, args.image_size, args.model, train=True, max_frames=args.max_frames
    )
    val_data, val_collate = make_dataset(
        val_frame, class_names, args.image_size, args.model, train=False, max_frames=args.max_frames
    )
    train_loader = make_loader(train_data, args.batch_size, True, args.seed, args.num_workers, train_collate)
    val_loader = make_loader(val_data, args.batch_size, False, args.seed, args.num_workers, val_collate)
    if args.model == "temporal":
        print(f"train sequences: {len(train_data)}")
        print(f"val sequences: {len(val_data)}")
    model = build_model(args.model, len(class_names), pretrained=args.pretrained)
    result = fit(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        device=device,
    )
    save_checkpoint(
        args.output,
        model,
        {
            "model_name": args.model,
            "class_names": class_names,
            "image_size": args.image_size,
            "config": {
                "epochs_requested": args.epochs,
                "best_epoch": result["best_epoch"],
                "best_val_loss": result["best_val_loss"],
                "learning_rate": args.lr,
                "weight_decay": args.weight_decay,
                "batch_size": args.batch_size,
                "seed": args.seed,
                "patience": args.patience,
                "pretrained_initialization": args.pretrained,
                "max_frames": args.max_frames,
                "image_size": args.image_size,
            },
            "history": result["history"],
        },
    )
    print(
        f"saved {args.output} "
        f"(best val_loss={result['best_val_loss']:.4f} at epoch {result['best_epoch']})"
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    from fetalnet.data import ensure_images_exist, make_dataset, make_loader, read_manifest, require_labels, require_patient_ids
    from fetalnet.engine import compute_classification_metrics, format_metrics, load_trained_model, predict, select_device

    model, checkpoint = load_trained_model(args.checkpoint)
    frame = read_manifest(args.manifest)
    require_patient_ids(frame)
    require_labels(frame)
    ensure_images_exist(frame)
    class_names = [str(name) for name in checkpoint["class_names"]]
    unknown = sorted(set(frame["label"]) - set(class_names))
    if unknown:
        raise ValueError("Manifest has labels that are not in the checkpoint: " + ", ".join(unknown))

    config = checkpoint.get("config") or {}
    max_frames = int(config.get("max_frames") or 16)
    image_size = int(checkpoint["image_size"])
    dataset, collate = make_dataset(
        frame,
        class_names,
        image_size,
        checkpoint["model_name"],
        train=False,
        max_frames=max_frames,
    )
    loader = make_loader(dataset, args.batch_size, False, 0, args.num_workers, collate)
    device = select_device("auto")
    model.to(device)
    y_true, probabilities = predict(model, loader, device)
    metrics = compute_classification_metrics(y_true, probabilities, class_names)
    metrics["model_name"] = checkpoint["model_name"]
    metrics["checkpoint"] = str(args.checkpoint)
    metrics["manifest"] = str(args.manifest)
    metrics["scored_unit"] = "sequence" if checkpoint["model_name"] == "temporal" else "image"
    metrics["n_images"] = int(len(frame))
    metrics["n_patients"] = int(frame["patient_id"].nunique())
    print(format_metrics(metrics))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")
    if args.figure is not None:
        _write_confusion_figure(metrics, args.figure)
        print(f"wrote {args.figure}")


def _write_confusion_figure(metrics: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = metrics["confusion_matrix"]["matrix"]
    labels = metrics["confusion_matrix"]["labels"]
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(max(6, len(labels) * 0.6), max(5, len(labels) * 0.5)))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Confusion matrix — research output, not for clinical use")
    if len(labels) <= 20:
        for row in range(len(labels)):
            for col in range(len(labels)):
                axis.text(col, row, str(matrix[row][col]), ha="center", va="center")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    print(DISCLAIMER, file=sys.stderr)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
