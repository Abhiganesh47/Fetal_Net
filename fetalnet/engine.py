"""Training and held-out evaluation.

Updates use the train split only. The checkpoint is the epoch with the lowest
validation loss. Test labels are not read during training.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import nn

from fetalnet import DISCLAIMER, __version__
from fetalnet.models import MODEL_NAMES, build_model

METRIC_DEFINITIONS = {
    "macro_precision": "Unweighted mean of per-class precision over classes with support > 0.",
    "macro_sensitivity": "Unweighted mean of per-class recall over classes with support > 0.",
    "macro_specificity": "Unweighted mean of one-vs-rest specificity (TN / (TN + FP)) where TN + FP > 0.",
    "macro_f1": "Unweighted mean of per-class F1 over classes with support > 0.",
    "macro_ovr_roc_auc": (
        "Unweighted mean of one-vs-rest ROC-AUC over classes that have both a positive "
        "and a negative sample. Null when that set is empty."
    ),
    "confusion_matrix": "Rows are true labels and columns are predicted labels, in class_names order.",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return torch.device(requested)


def _move_batch(batch, device: torch.device):
    if len(batch) == 3:
        frames, labels, lengths = batch
        return frames.to(device), labels.to(device), lengths
    images, labels = batch
    return images.to(device), labels.to(device), None


def _forward(model: nn.Module, images: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
    if lengths is None:
        return model(images)
    return model(images, lengths)


def fit(
    model: nn.Module,
    train_loader,
    val_loader,
    *,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    device: torch.device,
) -> dict:
    """Minimize train cross-entropy and keep the weights with the best validation loss."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if patience < 1:
        raise ValueError("patience must be at least 1")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_state = None
    best_val_loss = math.inf
    best_epoch = 0
    stale = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        train_count = 0
        for batch in train_loader:
            images, labels, lengths = _move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(_forward(model, images, lengths), labels)
            loss.backward()
            optimizer.step()
            train_total += float(loss.item()) * labels.shape[0]
            train_count += int(labels.shape[0])

        val_loss, val_accuracy = evaluate_loss(model, val_loader, criterion, device)
        train_loss = train_total / train_count if train_count else math.nan
        improved = math.isfinite(val_loss) and val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
                "checkpoint": improved,
            }
        )
        marker = " checkpoint" if improved else ""
        print(
            f"epoch {epoch}/{epochs}  train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  val_accuracy={val_accuracy:.3f}{marker}"
        )
        if stale >= patience:
            print(f"early stopping at epoch {epoch} (patience {patience})")
            break

    if best_state is None:
        raise ValueError("Training produced no finite validation loss. Check the data and learning rate.")
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return {"best_epoch": best_epoch, "best_val_loss": best_val_loss, "history": history}


@torch.inference_mode()
def evaluate_loss(model: nn.Module, loader, criterion, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    for batch in loader:
        images, labels, lengths = _move_batch(batch, device)
        logits = _forward(model, images, lengths)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * labels.shape[0]
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        count += int(labels.shape[0])
    if count == 0:
        raise ValueError("Validation loader is empty")
    return total_loss / count, correct / count


@torch.inference_mode()
def predict(model: nn.Module, loader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for batch in loader:
        images, y, lengths = _move_batch(batch, device)
        logits = _forward(model, images, lengths)
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels.append(y.cpu().numpy())
    if not labels:
        raise ValueError("No samples to evaluate")
    return np.concatenate(labels), np.concatenate(probabilities)


def _mean_or_none(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.mean(values))


def compute_classification_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    class_names: list[str],
) -> dict:
    """Score one held-out manifest. Probabilities are class columns in ``class_names`` order."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(class_names):
        raise ValueError("probabilities must have one column per class name")
    if len(y_true) != len(probabilities):
        raise ValueError("labels and probabilities have different lengths")
    if len(y_true) == 0:
        raise ValueError("No samples to evaluate")
    if y_true.min() < 0 or y_true.max() >= len(class_names):
        raise ValueError("labels are outside the checkpoint class set")

    y_pred = probabilities.argmax(axis=1)
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    precision, sensitivity, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    specificity = []
    for index in labels:
        true_positive = matrix[index, index]
        false_negative = matrix[index, :].sum() - true_positive
        false_positive = matrix[:, index].sum() - true_positive
        true_negative = matrix.sum() - true_positive - false_negative - false_positive
        denominator = true_negative + false_positive
        specificity.append(float(true_negative / denominator) if denominator else None)

    per_class = {}
    present = support > 0
    auc_classes: list[str] = []
    for index, name in enumerate(class_names):
        roc_auc = None
        positive = y_true == index
        if positive.any() and (~positive).any():
            roc_auc = float(roc_auc_score(positive.astype(int), probabilities[:, index]))
            auc_classes.append(name)
        has_support = bool(present[index])
        per_class[name] = {
            "precision": float(precision[index]) if has_support else None,
            "sensitivity": float(sensitivity[index]) if has_support else None,
            "specificity": specificity[index],
            "f1": float(f1[index]) if has_support else None,
            "support": int(support[index]),
            "roc_auc": roc_auc,
        }

    return {
        "disclaimer": DISCLAIMER,
        "n_scored": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": _mean_or_none(precision[present]),
        "macro_sensitivity": _mean_or_none(sensitivity[present]),
        "macro_specificity": _mean_or_none(np.array([value for value in specificity if value is not None], dtype=float)),
        "macro_f1": _mean_or_none(f1[present]),
        "macro_ovr_roc_auc": _mean_or_none(np.array([per_class[name]["roc_auc"] for name in auc_classes], dtype=float)),
        "definitions": METRIC_DEFINITIONS,
        "per_class": per_class,
        "classes_omitted_from_macro_precision_recall_f1": [
            name for name, count in zip(class_names, support) if count == 0
        ],
        "classes_used_for_roc_auc": auc_classes,
        "confusion_matrix": {
            "labels": list(class_names),
            "rows": "true",
            "columns": "predicted",
            "matrix": matrix.astype(int).tolist(),
        },
    }


def format_metrics(metrics: dict) -> str:
    def num(value) -> str:
        return "undefined" if value is None else f"{value:.4f}"

    lines = [
        f"scored {metrics['n_scored']} {metrics.get('scored_unit', 'samples')} "
        f"from {metrics.get('n_patients', '?')} patients",
        f"accuracy:            {num(metrics['accuracy'])}",
        f"macro precision:     {num(metrics['macro_precision'])}",
        f"macro sensitivity:   {num(metrics['macro_sensitivity'])}",
        f"macro specificity:   {num(metrics['macro_specificity'])}",
        f"macro F1:            {num(metrics['macro_f1'])}",
        f"macro OVR ROC-AUC:   {num(metrics['macro_ovr_roc_auc'])}",
    ]
    omitted = metrics.get("classes_omitted_from_macro_precision_recall_f1") or []
    if omitted:
        lines.append("classes with no true samples in this file: " + ", ".join(omitted))
    lines.append("Report this test result once. Do not tune on it.")
    return "\n".join(lines)


def save_checkpoint(path: Path | str, model: nn.Module, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({**payload, "state_dict": state, "fetalnet_version": __version__, "disclaimer": DISCLAIMER}, path)


def validate_checkpoint(checkpoint: dict) -> None:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint is not a FetalNet dictionary. Load only files produced by fetalnet train.")
    required = ["model_name", "class_names", "state_dict", "image_size"]
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"Checkpoint is missing {', '.join(missing)}. Load only files produced by fetalnet train.")
    if checkpoint["model_name"] not in MODEL_NAMES:
        raise ValueError(f"Checkpoint model {checkpoint['model_name']!r} is not one of {', '.join(MODEL_NAMES)}")
    if len(checkpoint["class_names"]) < 2:
        raise ValueError("Checkpoint must contain at least two class names")


def load_trained_model(source, *, weights_only: bool = False) -> tuple[nn.Module, dict]:
    if isinstance(source, (str, Path)):
        checkpoint = torch.load(Path(source), map_location="cpu", weights_only=weights_only)
    else:
        checkpoint = torch.load(source, map_location="cpu", weights_only=weights_only)
    validate_checkpoint(checkpoint)
    model = build_model(checkpoint["model_name"], num_classes=len(checkpoint["class_names"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def read_patient_ids(path: Path) -> set[str]:
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    if "patient_id" not in frame.columns:
        raise ValueError(f"{path} has no patient_id column")
    blank = [index for index, value in enumerate(frame["patient_id"]) if not str(value).strip()]
    if blank:
        raise ValueError(f"Splitting refuses missing patient IDs. {path} has empty patient_id values.")
    return {str(value).strip() for value in frame["patient_id"]}
