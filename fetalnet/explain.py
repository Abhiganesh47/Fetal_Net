"""Grad-CAM for ResNet-18 and FetalNet.

The map is a coarse saliency explanation of one class score. It is not a
validated localization and it is not available for AlexNet in this demo.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from torch import nn

from fetalnet.data import tensor_to_display_image
from fetalnet.models import supports_gradcam


def grad_cam_overlay(
    model: nn.Module,
    image: torch.Tensor,
    class_index: int | None = None,
    alpha: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return an RGB overlay, a 0-1 CAM, and the class index that was explained.

    ``image`` is a normalized 1x3xHxW tensor on any device.
    """
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Grad-CAM expects a single image batch of shape 1x3xHxW")
    if not supports_gradcam(model):
        raise ValueError("Grad-CAM is not available for this model. AlexNet has no Grad-CAM view in this demo.")

    device = next(model.parameters()).device
    image = image.to(device)
    target = model.gradcam_target
    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def save_activation(_module, _inputs, output):
        activations["value"] = output

    def save_gradient(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]

    forward_handle = target.register_forward_hook(save_activation)
    backward_handle = target.register_full_backward_hook(save_gradient)
    was_training = model.training
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(image)
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())
        if class_index < 0 or class_index >= logits.shape[1]:
            raise ValueError(f"class_index {class_index} is outside 0..{logits.shape[1] - 1}")
        logits[0, class_index].backward()
    finally:
        forward_handle.remove()
        backward_handle.remove()
        model.train(was_training)

    if "value" not in activations or "value" not in gradients:
        raise RuntimeError("Grad-CAM could not read activations for the target layer")

    acts = activations["value"][0]
    grads = gradients["value"][0]
    weights = grads.flatten(1).mean(dim=1)
    cam = torch.relu((weights[:, None, None] * acts).sum(dim=0))
    span = cam.max() - cam.min()
    if float(span) > 0:
        cam = (cam - cam.min()) / span
    else:
        cam = torch.zeros_like(cam)
    cam = F.interpolate(
        cam.view(1, 1, *cam.shape),
        size=image.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    cam_np = cam.detach().cpu().numpy().astype(np.float32)

    base = tensor_to_display_image(image).astype(np.float32)
    colored = colormaps["jet"](cam_np)[..., :3].astype(np.float32) * 255.0
    overlay = np.clip((1.0 - alpha) * base + alpha * colored, 0, 255).astype(np.uint8)
    return overlay, cam_np, int(class_index)
