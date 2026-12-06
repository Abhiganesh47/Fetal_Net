# FetalNet

FetalNet is a local research workspace for organizing fetal ultrasound images, creating patient-wise datasets, training classification checkpoints, evaluating held-out splits, and running a one-image inference demo.

This project is not a medical device. It is not clinically validated and must not be used for diagnosis or clinical decisions.

## Requirements

- Python 3.10 or newer
- The packages in `requirements.txt`
- A local `.venv` is recommended

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Launch the interface

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port=8503
```

Open `http://localhost:8503`.

## Interface workflow

1. **Image Library**: upload one or multiple ultrasound images and organize them into category and patient folders.
2. **Dataset**: label each image, assign a patient ID, and optionally provide temporal sequence metadata.
3. **Dataset**: save the manifest, then create patient-wise train, validation, and test CSV files.
4. **Training**: choose AlexNet, ResNet-18, FetalNet, or the temporal model and start training.
5. **Evaluation**: select a checkpoint and held-out manifest to generate JSON metrics.
6. **Inference**: upload a still image and a non-temporal checkpoint to view probabilities and optional explanations.
7. **Results**: inspect saved evaluation JSON files.

## Storage layout

- `Dataset/Raw/` stores uploaded images.
- `Dataset/Splits/manifest.csv` stores editable labels and patient metadata.
- `Dataset/Splits/train.csv`, `val.csv`, and `test.csv` store patient-wise splits.
- `Models/` stores `.pt` or `.pth` checkpoints.
- `Results/` stores evaluation JSON output.

## Command-line alternative

```powershell
.\.venv\Scripts\python.exe -m fetalnet --version
.\.venv\Scripts\python.exe -m fetalnet manifest Dataset\Raw --output Dataset\Splits\manifest.csv
.\.venv\Scripts\python.exe -m fetalnet split Dataset\Splits\manifest.csv --output-dir Dataset\Splits
```
