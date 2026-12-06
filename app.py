"""Streamlit demo for one uploaded image and a checkpoint trained by this project.

Research use only. Probabilities, active contours, and Grad-CAM are not diagnoses
or validated localizations.
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from fetalnet import DISCLAIMER
from fetalnet.data import prepare_input_image
from fetalnet.engine import load_trained_model
from fetalnet.explain import grad_cam_overlay
from fetalnet.models import supports_gradcam
from fetalnet.segmentation import illustrate_active_contour


st.set_page_config(page_title="FetalNet research demo", layout="wide")
st.title("FetalNet research demo")
st.warning(DISCLAIMER)
st.caption("Load only checkpoints you trained with fetalnet train. PyTorch checkpoint files can contain executable code.")

checkpoint_file, image_file = st.columns(2)
with checkpoint_file:
    checkpoint_upload = st.file_uploader("Trained checkpoint", type=["pt", "pth"])
with image_file:
    image_upload = st.file_uploader(
        "Ultrasound image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
    )
show_contour = st.checkbox(
    "Show illustrative active contour",
    value=False,
    help="Classical Chan-Vese contour on the resized image. Not a learned or validated mask.",
)


@st.cache_resource(show_spinner=False)
def _load_checkpoint(raw: bytes):
    model, checkpoint = load_trained_model(io.BytesIO(raw))
    model.eval()
    return model, checkpoint


if checkpoint_upload is None or image_upload is None:
    st.info("Upload a trained checkpoint and one image. The demo scores that image only; it does not read a test manifest.")
    st.stop()

try:
    model, checkpoint = _load_checkpoint(checkpoint_upload.getvalue())
    if checkpoint["model_name"] == "temporal":
        st.error(
            "This checkpoint is the temporal sequence model. Score it with "
            "fetalnet evaluate on a manifest that has sequence_id and frame_index. "
            "This demo uploads one still image."
        )
        st.stop()
    image_upload.seek(0)
    with Image.open(image_upload) as uploaded:
        image = ImageOps.exif_transpose(uploaded).convert("RGB")
    image_size = int(checkpoint["image_size"])
    batch, preprocessed = prepare_input_image(image, image_size)
    class_names = [str(name) for name in checkpoint["class_names"]]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch.to(device)), dim=1)[0].cpu().numpy()
except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
    st.error(str(exc))
    st.stop()

predicted = int(probabilities.argmax())
st.subheader("Highest probability")
st.write(f"{class_names[predicted]} ({probabilities[predicted]:.1%})")
st.caption("Research output only. This is not a diagnosis.")

table = pd.DataFrame({"class": class_names, "probability": probabilities})
table = table.sort_values("probability", ascending=False).reset_index(drop=True)
left, right = st.columns(2)
with left:
    st.image(image, caption="Uploaded image", use_container_width=True)
with right:
    st.image(
        preprocessed,
        caption=f"Model input resized to {image_size}×{image_size}. Displayed after inverting ImageNet normalization.",
        use_container_width=True,
    )
st.dataframe(table, hide_index=True, use_container_width=True)
st.bar_chart(table.set_index("class"), y="probability")
st.caption(f"Checkpoint model: {checkpoint['model_name']}. Classes are those saved at training time.")

if show_contour:
    try:
        contour, found = illustrate_active_contour(preprocessed)
    except (ValueError, RuntimeError) as exc:
        st.error(f"Active contour could not be drawn: {exc}")
    else:
        st.image(contour, caption="Illustrative active contour", use_container_width=True)
        if found:
            st.caption("Active contours are not learned masks and may not trace anatomy.")
        else:
            st.caption("No contour was produced. Active contours are not learned masks and may not trace anatomy.")

if supports_gradcam(model):
    choice = st.selectbox(
        "Class to explain with Grad-CAM",
        options=list(range(len(class_names))),
        index=predicted,
        format_func=lambda index: class_names[index],
    )
    try:
        overlay, _cam, explained = grad_cam_overlay(model, batch, class_index=int(choice))
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
    else:
        st.image(overlay, caption=f"Grad-CAM for {class_names[explained]}", use_container_width=True)
        st.caption("Grad-CAM is a coarse model explanation, not a validated localization.")
else:
    st.info("AlexNet has no Grad-CAM view in this demo.")
