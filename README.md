# FetalNet

FetalNet is a local research workspace for organizing fetal ultrasound images, creating patient-wise datasets, training classification checkpoints, evaluating held-out splits, and running image inference. Use de-identified research images only. This project is not a medical device, is not clinically validated, and must not be used for diagnosis or clinical decisions.

## Requirements and setup

- Python 3.10 or newer
- The packages in `requirements.txt`
- A local `.venv` is recommended

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Web workspace

Run these commands from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn fetalnet.webapp:create_app --factory --host 127.0.0.1 --port 3000
```

Open `http://127.0.0.1:3000`. Upload one scan in **Scan workspace** or use **Data library** to store, search, download, and delete research images and UTF-8 CSV files. The library is shared by anyone who can access the running app; keep the service on localhost or behind a private access layer.

Uploads persist across restarts in `Dataset/Library/files.sqlite3`. Set `FETALNET_LIBRARY` to use a different database path. The library keeps original bytes for download and generates a resized preview for each image. CSV uploads are stored as files and can be downloaded for the separate training workflow.

Place a trusted, trained still-image checkpoint produced by `fetalnet train` at `Models/fetalnet.pt`, or set `FETALNET_CHECKPOINT` before starting the server to use another filename. Use **Check status** after copying a checkpoint into place, then select an image and click **Run analysis**. The app shows class probabilities, the resized model input, Grad-CAM when supported, and an optional illustrative contour. Temporal models require the CLI and a sequence manifest. The interface and file library work without a checkpoint.

## Streamlit interface

The existing Streamlit demo remains available:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port=8503
```

Open `http://localhost:8503`.

1. **Image Library**: upload one or multiple ultrasound images and organize them into category and patient folders.
2. **Dataset**: label each image, assign a patient ID, and optionally provide temporal sequence metadata.
3. **Dataset**: save the manifest, then create patient-wise train, validation, and test CSV files.
4. **Training**: choose AlexNet, ResNet-18, FetalNet, or the temporal model and start training.
5. **Evaluation**: select a checkpoint and held-out manifest to generate JSON metrics.
6. **Inference**: upload a still image and a non-temporal checkpoint to view probabilities and optional explanations.
7. **Results**: inspect saved evaluation JSON files.

## File storage and API

`fetalnet/library.py` provides `FileLibrary.upload`, `list_files`, `fetch`, and `delete` for Python callers. The browser uses these routes:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/status` | Check whether a checkpoint file exists |
| GET | `/api/files` | List metadata |
| POST | `/api/files?name=<filename>` | Upload the raw file in the request body |
| GET | `/api/files/<id>/preview` | Fetch a JPEG preview for an image |
| GET | `/api/files/<id>/download` | Download the original file |
| DELETE | `/api/files/<id>` | Remove a file |
| POST | `/api/files/<id>/analyze?contour=0` | Analyze a stored image, or set `contour=1` to request a contour |

Send `X-FetalNet-Request: 1` on POST and DELETE requests. Supported images are PNG, JPEG, BMP, TIFF, and WebP. The limit is 16 MB per file and 24 megapixels per image.

## Storage layout

- `Dataset/Raw/` stores uploaded images.
- `Dataset/Splits/manifest.csv` stores editable labels and patient metadata.
- `Dataset/Splits/train.csv`, `val.csv`, and `test.csv` store patient-wise splits.
- `Dataset/Library/files.sqlite3` stores web-library uploads.
- `Models/` stores `.pt` or `.pth` checkpoints.
- `Results/` stores evaluation JSON output.

## Train and evaluate

Put de-identified images in `Dataset/Raw` and generate a manifest. Fill in the `label` and `patient_id` columns before splitting. Frames for the temporal model also need `sequence_id` and `frame_index`.

```powershell
.\.venv\Scripts\python.exe -m fetalnet manifest Dataset\Raw --output Dataset\Splits\manifest.csv
.\.venv\Scripts\python.exe -m fetalnet split Dataset\Splits\manifest.csv --output-dir Dataset\Splits
.\.venv\Scripts\python.exe -m fetalnet train --manifest-dir Dataset\Splits --model fetalnet --output Models\fetalnet.pt --no-pretrained
.\.venv\Scripts\python.exe -m fetalnet evaluate Models\fetalnet.pt Dataset\Splits\test.csv --output Results\test.json
```

For the CLI version:

```powershell
.\.venv\Scripts\python.exe -m fetalnet --version
```
```
