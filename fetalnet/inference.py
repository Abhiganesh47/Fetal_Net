"""Still-image research inference using a project checkpoint."""

import base64
import io
from functools import lru_cache
from pathlib import Path
from threading import Lock

from PIL import Image

from fetalnet.library import read_image

_inference_lock = Lock()


@lru_cache(maxsize=1)
def load_checkpoint(path: Path, modified: int):
    from fetalnet.engine import load_trained_model

    return load_trained_model(path, weights_only=True)


def encode_png(image) -> str:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def analyze_image(path: Path, contents: bytes, contour: bool) -> dict:
    import torch

    from fetalnet.data import prepare_input_image
    from fetalnet.explain import grad_cam_overlay
    from fetalnet.models import supports_gradcam
    from fetalnet.segmentation import illustrate_active_contour

    with _inference_lock:
        model, checkpoint = load_checkpoint(path, path.stat().st_mtime_ns)
        if checkpoint["model_name"] == "temporal":
            raise ValueError("Temporal checkpoints require a sequence manifest and fetalnet evaluate.")
        image_size = int(checkpoint["image_size"])
        batch, preprocessed = prepare_input_image(read_image(contents), image_size)
        with torch.inference_mode():
            probabilities = torch.softmax(model(batch), dim=1)[0]
        if not torch.isfinite(probabilities).all():
            raise ValueError("The checkpoint returned invalid scores.")
        classes = [
            {"label": str(name), "probability": value}
            for name, value in zip(checkpoint["class_names"], probabilities.tolist())
        ]
        result = {
            "classes": sorted(classes, key=lambda item: item["probability"], reverse=True),
            "model": checkpoint["model_name"],
            "input": encode_png(preprocessed),
            "image_size": image_size,
        }
        if supports_gradcam(model):
            overlay, _, _ = grad_cam_overlay(model, batch, class_index=int(probabilities.argmax()))
            result["gradcam"] = encode_png(overlay)
        if contour:
            overlay, found = illustrate_active_contour(preprocessed)
            result["contour"] = encode_png(overlay)
            result["contour_found"] = bool(found)
        return result
