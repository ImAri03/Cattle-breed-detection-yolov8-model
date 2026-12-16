# Cattle & Buffalo Breed Detection with YOLOv8m

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLOv8m-Ultralytics_8.3.202-00FFFF.svg)](https://github.com/ultralytics/ultralytics)
[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-yellow.svg)](LICENSE)
[![Dataset: CC BY 4.0](https://img.shields.io/badge/Dataset-CC_BY_4.0-lightgrey.svg)](https://universe.roboflow.com/cattle-ddm3j/cattle-zocu9/dataset/3)

An offline-capable computer vision project for detecting and classifying **21 Indian cattle, crossbreed, and buffalo breeds** from static images, batch directories, and live webcam feeds using a custom-trained **YOLOv8m** object detector.

---

## Table of Contents

- [1. Overview & Motivation](#1-overview--motivation)
- [2. Project Objectives](#2-project-objectives)
- [3. Supported Breeds (21 Classes)](#3-supported-breeds-21-classes)
- [4. Technology Stack](#4-technology-stack)
- [5. Dataset & Methodology](#5-dataset--methodology)
- [6. Model Architecture & Training Configuration](#6-model-architecture--training-configuration)
- [7. Evaluation Results](#7-evaluation-results)
- [8. Installation](#8-installation)
- [9. Model Weights Setup](#9-model-weights-setup)
- [10. Running Inference](#10-running-inference)
- [11. Example Predictions](#11-example-predictions)
- [12. Project Structure](#12-project-structure)
- [13. Limitations & Future Work](#13-limitations--future-work)
- [14. Reproducibility & Testing](#14-reproducibility--testing)
- [15. Credits & Licensing](#15-credits--licensing)
- [16. Contributing](#16-contributing)

---

## 1. Overview & Motivation

Accurate breed identification in Indian dairy and livestock farming is important for herd record-keeping, selective breeding, lactation-yield management, veterinary triage, and breed conservation. Manual identification across regional indigenous breeds—many of which share similar coat colors, horn geometry, and body frames—requires domain expertise and does not scale easily in field settings.

This project applies **YOLOv8m** (`yolov8m.pt` fine-tuned across 21 classes) to localize cattle and buffaloes with bounding boxes and predict breed labels offline on local hardware once trained weights (`best.pt`) are available.

---

## 2. Project Objectives

1. **Multi-breed localization & classification:** Detect one or more cattle/buffaloes per frame across 21 indigenous, crossbreed, and buffalo classes.
2. **Offline local execution:** Run inference on single images, image folders, and live webcams without cloud API calls at inference time.
3. **Transparent evaluation:** Report exact validation metrics (`mAP@0.5`, `mAP@0.5:0.95`, precision, recall) and honest failure modes grounded in dataset evidence.
4. **Maintainable engineering:** Provide shared validation/inference logic (`src/inference.py`), reproducible configuration (`config/data.yaml`), documentation (`docs/`), and automated unit/integration tests (`tests/`).

---

## 3. Supported Breeds (21 Classes)

The model supports the exact 21 class indices defined in [`config/data.yaml`](config/data.yaml) and embedded in `best.pt`. Original label spelling and casing are preserved for checkpoint compatibility:

| Group | Classes (Exact Model / `config/data.yaml` Labels) | Count |
|---|---|---:|
| **Indigenous Cattle** | `Amritmahal`, `Deoni`, `Gir`, `Hallikar`, `Hariana`, `Krishna valley`, `Malnad gidda`, `Pulikulam`, `Sahiwal`, `khillari`, `verchur` *(Vechur)* | 11 |
| **Buffalo Breeds** | `Banni`, `Jaffarabadi`, `Murrah`, `Nili Ravi`, `Surti` | 5 |
| **Crossbreed & Exotic Cattle** | `Brown swiss cross`, `Frieswal`, `Holstein Friesian Cross`, `ayrshire cross`, `jersery` *(Jersey)* | 5 |
| **Total** | | **21** |

---

## 4. Technology Stack

- **Language:** Python (`3.10+`; training executed on Python `3.12.11`, local verification run on Python `3.13.7` and `3.14.2`)
- **Deep Learning & Detection:** PyTorch, Ultralytics YOLOv8 (`8.3.202` during training; tested locally with `8.3.202` and `8.4.36`)
- **Vision & I/O:** OpenCV (`opencv-python`), Pillow, PyYAML
- **Dataset Tooling:** Roboflow Universe (YOLOv8 export format)
- **Training Compute:** Google Colab Tesla T4 GPU (15,095 MiB VRAM)
- **Testing:** Python standard-library `unittest` (`tests/`)

---

## 5. Dataset & Methodology

- **Source:** Roboflow Universe [`cattle-ddm3j/cattle-zocu9` (v3)](https://universe.roboflow.com/cattle-ddm3j/cattle-zocu9/dataset/3), exported September 21, 2025 under **CC BY 4.0**.
- **Splits & Instance Counts** (verified from local dataset labels and training logs):
  - `train`: **3,336** images (**4,353** instances: 4,344 boxes + 9 polygon annotations; polygons stripped to boxes by Ultralytics during training)
  - `valid`: **318** images (**411** instances)
  - `test`: **159** images (**193** instances; note `ayrshire cross` has `0` test instances)
  - **Total:** **3,813** images (**4,957** instances)
- **Preprocessing & Augmentation:**
  - *Roboflow offline export:* EXIF auto-orientation, resize to `640×640` (stretch), contrast stretching, and 3× training augmentation (horizontal/vertical flips, 90°/180°/270° rotations, 0–28% crop, ±15° rotation, shear, brightness/exposure jitter, Gaussian blur, and 1.64% salt-and-pepper noise).
  - *Ultralytics online training:* `mosaic=1.0` (closed for final 10 epochs), `fliplr=0.5`, `scale=0.5`, `translate=0.1`, `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`, `erasing=0.4`, and Albumentations (`Blur`, `MedianBlur`, `ToGray`, `CLAHE`, `p=0.01`).

For full per-class counts and training pipeline details, see [`docs/DATASET_AND_METHODOLOGY.md`](docs/DATASET_AND_METHODOLOGY.md).

---

## 6. Model & Inference Architecture

### YOLOv8m Network

The detector uses **YOLOv8m** (`yolov8m.pt`, COCO-pretrained weights transferred across 469/475 parameter tensors with the detection head overridden to `nc=21`):

- **Unfused training graph:** 169 layers, 25,868,479 parameters, 79.1 GFLOPs
- **Fused inference graph:** 92 layers, 25,851,919 parameters, 78.8 GFLOPs

### Inference Pipeline

```text
Image / Directory / Webcam Frame
  └─> Validation & OpenCV BGR Decode (src/inference.py)
        └─> Letterbox 640×640, BGR→RGB, [0,1] Scale
              └─> Offline YOLOv8m Inference (best.pt)
                    └─> Confidence Filter + NMS Postprocessing
                          └─> Structured Detections + Annotated Output Image / Window
```

### Training Configuration (`train3`)

Recorded training configuration from [`notebooks/YoloV8CustomObjectDetection.ipynb`](notebooks/YoloV8CustomObjectDetection.ipynb) and `best.pt`:

| Parameter | Value | Notes |
|---|---|---|
| Base model | `yolov8m.pt` | Anchor-free C2f backbone + PAN-FPN + decoupled head |
| Input size (`imgsz`) | `640` | `640×640` |
| Epochs | `50` | Completed in `1.657 hours` (`5,965.74 s`) |
| Batch size | `16` | Nominal batch size `64` |
| Optimizer | `AdamW(lr=0.0004, momentum=0.9)` | Resolved via `optimizer=auto`, `weight_decay=0.0005` |
| Warmup | `3.0` epochs | `warmup_momentum=0.8` |
| Mixed Precision | `amp=True` | Trained on Tesla T4 (CUDA `12.6`, PyTorch `2.8.0+cu126`) |
| Best checkpoint | Epoch `38` | Selected by validation `mAP@0.5:0.95` fitness (`0.2944`) |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the end-to-end inference pipeline diagram and code structure.

---

## 7. Evaluation Results

Object detection performance is measured using **Intersection over Union (IoU)**, **Precision**, **Recall**, **`mAP@0.5`** (IoU ≥ 0.50), and **`mAP@0.5:0.95`** (mean AP across IoU thresholds `0.50` to `0.95` in `0.05` steps). Note that **mAP is not classification accuracy**; earlier references to "49.5% accuracy" misattributed Epoch 50's validation `mAP@0.5` (`0.495`).

### Recorded Validation Summary (`valid` Split: 318 Images, 411 Instances)

| Evaluation Run | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| End-of-training validation of fused `best.pt` (`train3`) | **0.386** | **0.535** | **0.492** | **0.296** |
| Standalone `yolo mode=val` on `best.pt` | 0.386 | 0.534 | 0.490 | 0.295 |
| Checkpoint stored metrics (`best.pt`, Epoch 38) | 0.387 | 0.535 | 0.490 | 0.294 |
| Final epoch (`Epoch 50`, `last.pt`) | 0.459 | 0.497 | 0.495 | 0.283 |

- **Top-performing classes (`mAP@0.5` in `train3` validation):** `Krishna valley` (`0.830`), `Murrah` (`0.819`), `Holstein Friesian Cross` (`0.745`, only 2 val instances), `Malnad gidda` (`0.645`), `Gir` (`0.633`), `Deoni` (`0.545`).
- **Lowest-scoring classes (`mAP@0.5`):** `Brown swiss cross` (`0.104`, 4 val instances), `Frieswal` (`0.329`, 4 val instances), `Surti` (`0.335`), `Pulikulam` (`0.341`), `Jaffarabadi` (`0.352`).
- **Inference latency:**
  - **Tesla T4 GPU (Colab notebook):** `10.5 ms` (`train3` validation) to `19.8 ms` (standalone `mode=val`) per image.
  - **Local CPU (verified on Windows via `src/run_inference.py`):** `162–541 ms` per image across repeated runs on `examples/input/` (~1.8–6.2 FPS).

See [`docs/MODEL_EVALUATION.md`](docs/MODEL_EVALUATION.md) for the complete 21-class breakdown, epoch progression, and holdout test-split notes.

---

## 8. Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ImAri03/Cattle-breed-detection-yolov8.git
cd Cattle-breed-detection-yolov8
```

### 2. Create and Activate a Virtual Environment

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

> **GPU Users:** If you have an NVIDIA CUDA GPU, install the CUDA-enabled PyTorch build matching your driver from [pytorch.org](https://pytorch.org/get-started/locally/) before or alongside `requirements.txt`. Inference also runs offline on CPU.

---

## 9. Model Weights Setup

Trained model weights (`*.pt`) are excluded from Git because `best.pt` is `52.1 MB` and carries Ultralytics' `AGPL-3.0` checkpoint notice.

Place your trained `best.pt` file at:

```text
models/best.pt
```

Automatic weight resolution checks (in order):
1. Explicit `--weights <path>` CLI argument
2. `CATTLE_BREED_MODEL_PATH` environment variable
3. `models/best.pt` (canonical path)
4. `best.pt` at repository root (backward-compatible fallback)

For retraining steps and the SHA-256 verification hash of the reference `best.pt`, see [`models/README.md`](models/README.md).

---

## 10. Running Inference

All inference commands work **100% offline** once dependencies and `best.pt` are installed locally.

### Image / Batch Directory Inference

Run on the bundled sample images (`examples/input/`) and write annotated outputs to `output_images/`:

```bash
python src/run_inference.py --source examples/input --output output_images --conf 0.25 --device auto
```

Run on a single image with custom weights and CPU forced:

```bash
python src/run_inference.py --source path/to/cow.jpg --output output_images --weights models/best.pt --conf 0.35 --device cpu
```

Supported flags for `src/run_inference.py`:
- `--source`, `-s`: Single image file or directory (default: `examples/input`)
- `--output`, `-o`: Output directory, created automatically if missing (default: `output_images`)
- `--weights`, `-w`: Path to `.pt` weights (optional; auto-resolved)
- `--conf`, `-c`: Confidence threshold in `[0.0, 1.0]` (default: `0.25`)
- `--device`, `-d`: `auto`, `cpu`, `cuda`, `0`, or `mps` (default: `auto`)
- `--imgsz`: Inference input resolution (default: `640`)
- `--no-save`: Print detections without writing files to disk

### Live Webcam Inference

```bash
python src/run_live_camera.py --camera 0 --conf 0.25 --device auto
```

Press `q` or `ESC` (or close the window) to stop cleanly; camera handles and OpenCV windows are always released via `try ... finally`.

Useful options for `src/run_live_camera.py`:
- `--camera` / `--camera-index`: Webcam index (`0` built-in, `1` external)
- `--max-frames N`: Stop automatically after `N` frames
- `--no-display`: Print frame detections to stdout without opening a GUI window (useful in headless environments)

---

## 11. Example Predictions

All outputs below come from the **CC BY 4.0** Roboflow `test` split (`cattle-ddm3j/cattle-zocu9` v3) and were generated directly by `src/run_inference.py` using `best.pt` on CPU (`--conf 0.25 --device cpu`).

<table>
  <tr>
    <td align="center" width="50%">
      <img src="examples/output/Deoni_42_jpg.rf.ade3367de2931fa44de2a863404c2147.jpg" alt="Deoni detection" width="320"/><br/>
      <sub><b>Successful Cattle Detection (Test Split, CC BY 4.0)</b><br/>Ground truth: <code>Deoni</code> • Prediction: <code>Deoni (0.91)</code> on foreground cow; distant background herd is not boxed.</sub>
    </td>
    <td align="center" width="50%">
      <img src="examples/output/Gir_25_jpg.rf.9fa898b9c6b789ae708b8faed1a83942.jpg" alt="Gir detection" width="320"/><br/>
      <sub><b>Successful Cattle Detection (Test Split, CC BY 4.0)</b><br/>Ground truth: <code>Gir</code> • Prediction: <code>Gir (0.79)</code> in an outdoor farm scene with a handler present.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="examples/output/Murrah-30-_jpg.rf.dab9e877bfd409825e75d24f5f3bcea6.jpg" alt="Murrah buffalo detection" width="320"/><br/>
      <sub><b>Successful Buffalo Detection (Test Split, CC BY 4.0)</b><br/>Ground truth: <code>Murrah</code> • Prediction: <code>Murrah (0.80)</code> on a seated buffalo in pasture foliage.</sub>
    </td>
    <td align="center" width="50%">
      <img src="examples/output/Nili-Ravi-27-_jpg.rf.6e4e7f54a60475adb7a87b59f7dba34d.jpg" alt="Nili Ravi buffalo detection" width="320"/><br/>
      <sub><b>Tight-Crop Buffalo Detection (Test Split, CC BY 4.0)</b><br/>Ground truth: <code>Nili Ravi</code> • Prediction: <code>Nili Ravi (0.53)</code> on a closely framed buffalo beside a tree trunk.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="examples/output/Amritmahal_33_png.rf.4b03409eb31685b22509a9f20e4463d0.jpg" alt="Multi-animal Amritmahal detection" width="320"/><br/>
      <sub><b>Multi-Animal Scene &amp; Overlapping Box Trade-off (Test Split, CC BY 4.0)</b><br/>Ground truth: 2 <code>Amritmahal</code> • Predictions: <code>Amritmahal (0.85)</code>, <code>Amritmahal (0.69)</code>, and a duplicate overlapping box <code>Amritmahal (0.25)</code> at <code>conf=0.25</code>.</sub>
    </td>
    <td align="center" width="50%">
      <img src="examples/output/Hallikar_137_jpg.rf.e71c9276ae52b749a42525b9aa07f607.jpg" alt="Challenging Hallikar misclassification" width="320"/><br/>
      <sub><b>Challenging Failure Case (Test Split, CC BY 4.0)</b><br/>Ground truth: <code>Hallikar</code> • Predictions: <code>Deoni (0.42)</code> and <code>Pulikulam (0.32)</code> overlapping on the same animal, illustrating inter-breed confusion among grey/white indigenous cattle.</sub>
    </td>
  </tr>
</table>

---

## 12. Project Structure

```text
Cattle-breed-detection-yolov8/
├── README.md
├── LICENSE                              # MIT License (source code)
├── requirements.txt                     # Python runtime dependencies
├── .gitignore
├── README.dataset.txt                   # Roboflow CC BY 4.0 attribution note
├── README.roboflow.txt                  # Roboflow export preprocessing & augmentation log
├── config/
│   └── data.yaml                        # YOLOv8 dataset configuration (21 classes)
├── src/
│   ├── __init__.py
│   ├── inference.py                     # Shared validation, weight resolution & YOLOv8m inference
│   ├── run_inference.py                 # Offline single-image / batch CLI
│   └── run_live_camera.py               # Offline live webcam CLI
├── notebooks/
│   └── YoloV8CustomObjectDetection.ipynb # Original Colab training & validation notebook (API key redacted)
├── models/
│   └── README.md                        # Model weights placement, checksum & reproduction guide
├── examples/
│   ├── README.md                        # Sample image provenance
│   ├── input/                           # Lightweight sample input images
│   └── output/                          # Genuine annotated outputs from best.pt
├── docs/
│   ├── ARCHITECTURE.md                  # Pipeline & module design
│   ├── DATASET_AND_METHODOLOGY.md       # Split counts, class distribution & training details
│   ├── MODEL_EVALUATION.md              # Metric definitions, validation tables & epoch curve
│   └── LIMITATIONS.md                   # Failure modes, bias/imbalance & improvement roadmap
└── tests/
    ├── __init__.py
    ├── test_inference.py                # Unit tests + optional real-model CPU integration test
    └── test_cli.py                      # CLI & webcam cleanup tests
```

---

## 13. Limitations & Future Work

Key limitations documented in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md):

- **Visually similar breeds:** Grey/white indigenous draft cattle (`Hallikar`, `Amritmahal`, `Khillari`, `Pulikulam`, `Deoni`) and dark riverine buffaloes (`Murrah`, `Surti`, `Jaffarabadi`, `Banni`, `Nili Ravi`) exhibit cross-class confusion.
- **Class imbalance & small evaluation splits:** Crossbreed/exotic classes have very few instances (`Frieswal`: 39 train / 4 valid / 2 test; `ayrshire cross`: 51 train / 4 valid / `0` test; `Brown swiss cross`: 57 train / 4 valid / 3 test).
- **Roboflow v3 augmentation artifacts:** Upstream dataset export applied 50% vertical flips and 90°/180°/270° rotations (upside-down cattle) as well as salt-and-pepper noise and mixed studio cutouts.
- **Throughput on CPU:** YOLOv8m runs in ~`10.5–19.8 ms` on a T4 GPU but ~`162–541 ms` on CPU, limiting live webcam FPS without GPU acceleration or ONNX/YOLOv8s optimization.

---

## 14. Reproducibility & Testing

### Run the Automated Test Suite

```bash
python -m unittest discover -s tests -v
```

- **Unit tests (mocked model & mocked camera):** Validate weight path resolution, missing-weight errors, image validation, corrupt-image rejection, confidence/device checks, output directory creation, `config/data.yaml` class alignment, and webcam cleanup.
- **CPU Integration test (`TestRealModelIntegration`):** Automatically runs if `models/best.pt` or `best.pt` is present locally (otherwise skips cleanly), verifying real `best.pt` class mapping and CPU inference on `examples/input/`.

### Reproduce Model Training

1. Set your Roboflow API key in an environment variable (`export ROBOFLOW_API_KEY=...`; never hardcode keys in notebooks).
2. Follow [`notebooks/YoloV8CustomObjectDetection.ipynb`](notebooks/YoloV8CustomObjectDetection.ipynb) on a CUDA GPU (Colab T4 or local NVIDIA GPU) or run:
   ```bash
   yolo task=detect mode=train model=yolov8m.pt data=config/data.yaml epochs=50 imgsz=640 batch=16
   ```

---

## 15. Credits & Licensing

| Component | License / Terms | Reference |
|---|---|---|
| Repository Python code & documentation | **MIT License** (`Copyright (c) 2025 ImAri03`) | [`LICENSE`](LICENSE) |
| Cattle Breed Dataset & `examples/` samples (`cattle-ddm3j/cattle-zocu9` v3) | **CC BY 4.0** (Roboflow Universe user `cattle-ddm3j`) — third-party dataset, not owned by this repo | [`README.dataset.txt`](README.dataset.txt) |
| Ultralytics YOLOv8 framework & trained `.pt` weights | **AGPL-3.0** (or commercial Ultralytics license) — third-party framework/checkpoint terms | [`models/README.md`](models/README.md) |

---

## 16. Contributing

Contributions that improve dataset balance, evaluation rigor, inference reliability, or documentation are welcome:

1. Fork the repository (`https://github.com/ImAri03/Cattle-breed-detection-yolov8`).
2. Create a feature branch (`git checkout -b feature/your-improvement`).
3. Add or update unit tests in `tests/` and verify `python -m unittest discover -s tests -v` passes.
4. Ensure no datasets, `.pt` binaries, or API keys are staged (`git status`), then open a pull request or file an issue via [GitHub Issues](https://github.com/ImAri03/Cattle-breed-detection-yolov8/issues).
