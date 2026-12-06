"""FetalNet end-to-end research workspace."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

from fetalnet import DISCLAIMER
from fetalnet.data import prepare_input_image, split_manifest
from fetalnet.engine import (
    compute_classification_metrics,
    fit,
    format_metrics,
    load_trained_model,
    predict,
    save_checkpoint,
    seed_everything,
    select_device,
)
from fetalnet.explain import grad_cam_overlay
from fetalnet.models import build_model, supports_gradcam
from fetalnet.segmentation import illustrate_active_contour
from fetalnet.storage import (
    delete_image,
    list_images,
    read_manifest,
    save_uploads,
    upsert_manifest_rows,
)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "Dataset" / "Raw"
SPLIT_DIR = ROOT / "Dataset" / "Splits"
MANIFEST_FILE = SPLIT_DIR / "manifest.csv"
MODEL_DIR = ROOT / "Models"
RESULT_DIR = ROOT / "Results"

st.set_page_config(page_title="FetalNet Research Workspace", page_icon="FN", layout="wide")

st.markdown(
    """
    <style>
    :app [data-testid="stSidebar"] { background: #f4f7f6; }
    .block-container { max-width: 1180px; padding-top: 2rem; }
    h1, h2, h3 { color: #18332f; letter-spacing: 0; }
    [data-testid="stMetric"] { background: #ffffff; border: 1px solid #dfe7e4; border-radius: 8px; padding: 14px; }
    .topbar { border-bottom: 1px solid #dfe7e4; margin-bottom: 1.25rem; padding-bottom: 1rem; }
    .muted { color: #66736f; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("## FetalNet")
st.sidebar.caption("Ultrasound research workspace")
page = st.sidebar.radio(
    "Workspace",
    ["Overview", "Image Library", "Dataset", "Training", "Evaluation", "Inference", "Results"],
)

st.markdown('<div class="topbar">', unsafe_allow_html=True)
st.caption("RESEARCH TOOL  |  LOCAL WORKSPACE")
st.markdown("</div>", unsafe_allow_html=True)

st.warning(DISCLAIMER)

if page == "Overview":
    st.title("Research Overview")
    image_count = len(list_images(RAW_DIR))
    checkpoints = sorted([*MODEL_DIR.glob("*.pt"), *MODEL_DIR.glob("*.pth")])
    result_files = sorted(RESULT_DIR.glob("*.json"))
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Stored images", image_count)
    col2.metric("Checkpoints", len(checkpoints))
    col3.metric("Result files", len(result_files))
    col4.metric("Python", f"{torch.__version__.split('+')[0]}")

    st.subheader("Workflow")
    left, right = st.columns([1.4, 1])
    with left:
        st.markdown("1. Upload and label ultrasound images.\n2. Create patient-wise train, validation, and test splits.\n3. Train a checkpoint and review validation history.\n4. Evaluate only after the dataset configuration is final.\n5. Use one still image for inference where supported.")
    with right:
        st.info("A checkpoint is required for training, evaluation, and inference. No clinical prediction should be made from this prototype.")

elif page == "Image Library":
    st.title("Image Library")
    category = st.text_input("Category folder", value="Ultrasound")
    patient_id = st.text_input("Default patient ID", value="")
    uploads = st.file_uploader(
        "Upload ultrasound images",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
        accept_multiple_files=True,
    )
    if uploads:
        if st.button("Save uploads", type="primary"):
            try:
                folder = RAW_DIR / category.strip().replace(" ", "-")
                if patient_id.strip():
                    folder = folder / patient_id.strip().replace(" ", "-")
                saved = save_uploads(uploads, folder)
                st.success(f"Saved {len(saved)} image(s).")
            except Exception as exc:
                st.error(str(exc))

    st.subheader("Stored images")
    images = list_images(RAW_DIR)
    if not images:
        st.info("No images stored yet.")
    else:
        search = st.text_input("Filter paths")
        filtered = [item for item in images if search.lower() in item["relative_path"].lower()] if search else images
        for start in range(0, len(filtered), 3):
            columns = st.columns(3)
            for column, item in zip(columns, filtered[start:start + 3]):
                with column:
                    st.image(item["path"], use_container_width=True)
                    st.caption(item["relative_path"])
                    st.download_button("Download", data=Path(item["path"]).read_bytes(), file_name=item["name"])
                    if st.button("Delete", key=f"delete-{item['relative_path']}"):
                        delete_image(RAW_DIR, item["relative_path"])
                        st.rerun()

elif page == "Dataset":
    st.title("Dataset and Splits")
    st.caption("Every patient must belong to exactly one split.")

    existing_rows = read_manifest(MANIFEST_FILE)
    images = list_images(RAW_DIR)
    if existing_rows:
        rows = existing_rows
        existing_paths = {
            (MANIFEST_FILE.parent / row["image_path"]).resolve()
            for row in rows
        }
        for item in images:
            if Path(item["path"]).resolve() not in existing_paths:
                rows.append({"image_path": item["relative_path"], "label": "", "patient_id": "", "sequence_id": "", "frame_index": ""})
    else:
        rows = [{"image_path": item["relative_path"], "label": "", "patient_id": "", "sequence_id": "", "frame_index": ""} for item in images]

    if not rows:
        st.info("Upload images in the Image Library before building a manifest.")
    else:
        editor = st.data_editor(
            pd.DataFrame(rows),
            use_container_width=True,
            num_rows="fixed",
            column_config={
                "image_path": st.column_config.TextColumn(disabled=True),
                "label": st.column_config.TextColumn(help="Diagnosis or class label; never add clinical promises."),
                "patient_id": st.column_config.TextColumn(help="A patient may appear in only one split."),
                "sequence_id": st.column_config.TextColumn(help="Required only for the temporal model."),
                "frame_index": st.column_config.TextColumn(help="Integer frame order; required for temporal clips."),
            },
            hide_index=True,
        )
        if st.button("Save manifest", type="primary"):
            try:
                upsert_manifest_rows(MANIFEST_FILE, RAW_DIR, editor.to_dict("records"))
                st.success(f"Saved {len(editor)} rows to {MANIFEST_FILE.relative_to(ROOT)}")
            except Exception as exc:
                st.error(str(exc))

    st.divider()
    st.subheader("Patient-wise split")
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)
    train_ratio = st.slider("Training ratio", 0.50, 0.85, 0.70, 0.05)
    val_ratio = st.slider("Validation ratio", 0.10, 0.30, 0.15, 0.05)
    if st.button("Create splits"):
        try:
            summary = split_manifest(MANIFEST_FILE, SPLIT_DIR, seed=int(seed), train_ratio=float(train_ratio), val_ratio=float(val_ratio))
            st.success("Splits created.")
            st.json(summary)
        except Exception as exc:
            st.error(str(exc))

elif page == "Training":
    st.title("Model Training")
    model_name = st.selectbox("Architecture", ["alexnet", "resnet18", "fetalnet", "temporal"])
    epochs = st.number_input("Epochs", min_value=1, max_value=200, value=30)
    patience = st.number_input("Early-stop patience", min_value=1, max_value=50, value=7)
    batch_size = st.number_input("Batch size", min_value=1, max_value=128, value=8)
    learning_rate = st.number_input("Learning rate", min_value=0.000001, max_value=0.1, value=0.0001, format="%.6f")
    pretrained = st.checkbox("Use pretrained weights", value=True)
    image_size = st.number_input("Image size", min_value=32, max_value=1024, value=224, step=32)
    max_frames = st.number_input("Maximum sequence frames", min_value=2, max_value=128, value=16)

    if st.button("Start training", type="primary"):
        try:
            train_file = SPLIT_DIR / "train.csv"
            val_file = SPLIT_DIR / "val.csv"
            if not train_file.is_file() or not val_file.is_file():
                raise FileNotFoundError("Create train.csv and val.csv in Dataset first.")

            from fetalnet.data import (
                assert_no_patient_overlap,
                ensure_images_exist,
                make_dataset,
                make_loader,
                read_manifest,
                require_labels,
                require_patient_ids,
            )

            seed_everything(42)
            train_frame = read_manifest(train_file)
            val_frame = read_manifest(val_file)
            require_patient_ids(train_frame)
            require_patient_ids(val_frame)
            require_labels(train_frame)
            require_labels(val_frame)
            assert_no_patient_overlap(train_frame, val_frame)
            ensure_images_exist(train_frame)
            ensure_images_exist(val_frame)

            class_names = sorted(set(train_frame["label"]))
            unknown = sorted(set(val_frame["label"]) - set(class_names))
            if unknown:
                raise ValueError("Validation labels missing from training: " + ", ".join(unknown))

            train_data, train_collate = make_dataset(train_frame, class_names, int(image_size), model_name, True, int(max_frames))
            val_data, val_collate = make_dataset(val_frame, class_names, int(image_size), model_name, False, int(max_frames))
            train_loader = make_loader(train_data, int(batch_size), True, 42, 0, train_collate)
            val_loader = make_loader(val_data, int(batch_size), False, 42, 0, val_collate)
            device = select_device("auto")
            model = build_model(model_name, len(class_names), pretrained=pretrained)

            progress = st.progress(0, text="Training...")
            result = fit(model, train_loader, val_loader, epochs=int(epochs), learning_rate=float(learning_rate), weight_decay=0.0001, patience=int(patience), device=device)
            output = MODEL_DIR / f"{model_name}-checkpoint.pt"
            save_checkpoint(output, model, {"model_name": model_name, "class_names": class_names, "image_size": int(image_size), "config": {"epochs_requested": int(epochs), "best_epoch": result["best_epoch"], "best_val_loss": result["best_val_loss"], "learning_rate": float(learning_rate), "batch_size": int(batch_size), "max_frames": int(max_frames)}, "history": result["history"]})
            progress.progress(1.0, text="Training complete")
            st.success(f"Saved checkpoint: {output.relative_to(ROOT)}")
            history = pd.DataFrame(result["history"])
            st.line_chart(history.set_index("epoch")[["train_loss", "val_loss"]])
            st.dataframe(history, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(str(exc))

elif page == "Evaluation":
    st.title("Held-out Evaluation")
    checkpoints = sorted([*MODEL_DIR.glob("*.pt"), *MODEL_DIR.glob("*.pth")])
    if not checkpoints:
        st.info("Train or place a checkpoint in Models/ first.")
    else:
        checkpoint_path = st.selectbox("Checkpoint", checkpoints, format_func=lambda path: path.name)
        manifest_options = sorted(SPLIT_DIR.glob("*.csv"))
        manifest_path = st.selectbox("Manifest", manifest_options, format_func=lambda path: path.name) if manifest_options else None
        if st.button("Run evaluation", type="primary") and manifest_path:
            try:
                from fetalnet.data import ensure_images_exist, make_dataset, make_loader, read_manifest, require_labels, require_patient_ids

                model, checkpoint = load_trained_model(checkpoint_path)
                frame = read_manifest(manifest_path)
                require_patient_ids(frame)
                require_labels(frame)
                ensure_images_exist(frame)
                class_names = [str(name) for name in checkpoint["class_names"]]
                unknown = sorted(set(frame["label"]) - set(class_names))
                if unknown:
                    raise ValueError("Unknown manifest labels: " + ", ".join(unknown))
                image_size = int(checkpoint["image_size"])
                max_frames = int((checkpoint.get("config") or {}).get("max_frames") or 16)
                dataset, collate = make_dataset(frame, class_names, image_size, checkpoint["model_name"], False, max_frames)
                loader = make_loader(dataset, 8, False, 0, 0, collate)
                device = select_device("auto")
                model.to(device)
                y_true, probabilities = predict(model, loader, device)
                metrics = compute_classification_metrics(y_true, probabilities, class_names)
                metrics.update({"model_name": checkpoint["model_name"], "checkpoint": str(checkpoint_path), "manifest": str(manifest_path), "n_images": len(frame), "n_patients": int(frame["patient_id"].nunique())})

                output = RESULT_DIR / f"{checkpoint_path.stem}-evaluation.json"
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                st.success(f"Saved results: {output.relative_to(ROOT)}")
                st.metric("Macro F1", f"{metrics['macro_f1']:.3f}" if metrics["macro_f1"] is not None else "N/A")
                st.metric("Macro sensitivity", f"{metrics['macro_sensitivity']:.3f}" if metrics["macro_sensitivity"] is not None else "N/A")
                st.code(format_metrics(metrics), language="text")
            except Exception as exc:
                st.error(str(exc))

elif page == "Inference":
    st.title("Image Inference")
    checkpoints = sorted([*MODEL_DIR.glob("*.pt"), *MODEL_DIR.glob("*.pth")])
    if not checkpoints:
        st.info("Train or place a checkpoint in Models/ before scoring an image.")
    else:
        checkpoint_path = st.selectbox("Checkpoint", checkpoints, format_func=lambda path: path.name)
        image_upload = st.file_uploader("Ultrasound image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"])
        show_contour = st.checkbox("Show illustrative contour")
        show_gradcam = st.checkbox("Show Grad-CAM", value=True)

        if image_upload:
            try:
                model, checkpoint = load_trained_model(checkpoint_path)
                if checkpoint["model_name"] == "temporal":
                    st.error("The temporal checkpoint requires a manifest and sequence evaluation, not a one-image upload.")
                    st.stop()
                with Image.open(image_upload) as uploaded:
                    image = ImageOps.exif_transpose(uploaded).convert("RGB")
                image_size = int(checkpoint["image_size"])
                batch, preprocessed = prepare_input_image(image, image_size)
                class_names = [str(name) for name in checkpoint["class_names"]]
                device = select_device("auto")
                model.to(device)
                model.eval()
                with torch.inference_mode():
                    probabilities = torch.softmax(model(batch.to(device)), dim=1)[0].cpu().numpy()

                predicted = int(probabilities.argmax())
                left, right = st.columns(2)
                with left:
                    st.image(image, caption="Original image", use_container_width=True)
                with right:
                    st.metric("Highest probability", class_names[predicted])
                    st.metric("Confidence", f"{probabilities[predicted]:.1%}")

                table = pd.DataFrame({"class": class_names, "probability": probabilities}).sort_values("probability", ascending=False)
                st.dataframe(table, hide_index=True, use_container_width=True)
                st.bar_chart(table.set_index("class"), y="probability")

                if show_contour:
                    contour, found = illustrate_active_contour(preprocessed)
                    st.image(contour, caption="Illustrative contour; not an anatomy mask", use_container_width=True)
                if show_gradcam and supports_gradcam(model):
                    choice = st.selectbox("Explanation class", options=list(range(len(class_names))), format_func=lambda index: class_names[index], index=predicted)
                    overlay, _cam, _name = grad_cam_overlay(model, batch, class_index=int(choice))
                    st.image(overlay, caption="Grad-CAM; coarse model explanation only", use_container_width=True)
            except Exception as exc:
                st.error(str(exc))

else:
    st.title("Saved Results")
    result_files = sorted(RESULT_DIR.glob("*.json"))
    if not result_files:
        st.info("No evaluation JSON files are available yet.")
    else:
        selected = st.selectbox("Result", result_files, format_func=lambda path: path.name)
        st.json(json.loads(selected.read_text(encoding="utf-8")))
