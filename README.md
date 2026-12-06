# FetalNet

FetalNet is a research prototype for fetal ultrasound image classification. Use de-identified research images. Do not use the model or its outputs for diagnosis or clinical decisions.

## Web workspace

Use Python 3.10 or newer. Run these commands from the project root.

```sh
python -m pip install -e .
python -m uvicorn fetalnet.webapp:create_app --factory --host 127.0.0.1 --port 3000
```

Open http://127.0.0.1:3000. Upload one scan in **Scan workspace** or use **Data library** to store, search, download, and delete research images and UTF-8 CSV files. The library is shared by anyone who can access the running app. Keep the service on localhost or behind a private access layer.

Uploads persist across restarts in `Dataset/Library/files.sqlite3`. Set `FETALNET_LIBRARY` to use a different database path. The library keeps the original bytes for download and generates a resized preview for each image. CSV uploads are stored as files and can be downloaded for the separate training workflow.

Place a trusted, trained still-image checkpoint produced by `fetalnet train` at `Models/fetalnet.pt`, or set `FETALNET_CHECKPOINT` before starting the server to use another filename. Use **Check status** after copying a checkpoint into place, then select an image and click **Run analysis**. The app shows class probabilities, the resized model input, Grad-CAM when supported, and an optional illustrative contour. Temporal models require the CLI and a sequence manifest. The interface and file library work without a checkpoint.

The existing Streamlit demo remains available via `streamlit run app.py`.

## File storage and API

`fetalnet/library.py` provides `FileLibrary.upload`, `list_files`, `fetch`, and `delete` for Python callers. The browser uses the following routes.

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

## Train and evaluate

Put your de-identified images in `Dataset/Raw` and generate a manifest. Fill in the `label` and `patient_id` columns before splitting. Frames for the temporal model also need `sequence_id` and `frame_index`.

```sh
python -m fetalnet manifest Dataset/Raw --output Dataset/manifest.csv
python -m fetalnet split Dataset/manifest.csv --output-dir Dataset/Splits
python -m fetalnet train --manifest-dir Dataset/Splits --model fetalnet --output Models/fetalnet.pt --no-pretrained
python -m fetalnet evaluate Models/fetalnet.pt Dataset/Splits/test.csv --output Results/test.json
```
