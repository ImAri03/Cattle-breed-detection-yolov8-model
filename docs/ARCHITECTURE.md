# Architecture Overview

This document describes the runtime inference architecture, module layout, and design choices of the Cattle & Buffalo Breed Detection system.

---

## 1. End-to-End Inference Pipeline

```mermaid
flowchart LR
    A["Input Source<br/>(Image / Folder / Webcam)"] --> B["Input Validation<br/>(Path, Extension, Decode)"]
    B --> C["Preprocessing<br/>(BGR → RGB, Letterbox 640×640, Scale [0,1])"]
    C --> D["YOLOv8m Network<br/>(CSPDarknet-style C2f Backbone + PAN-FPN + Detect Head)"]
    D --> E["Postprocessing<br/>(Confidence Filter + NMS)"]
    E --> F["Structured Detections<br/>(class_id, class_name, conf, xyxy)"]
    F --> G["Annotated Rendering & Output<br/>(OpenCV BGR Image / Live Window)"]
```

### Stage-by-Stage Breakdown

1. **Input Acquisition & Validation (`src/inference.py`, `src/run_live_camera.py`)**
   - **Image/Directory mode (`src/run_inference.py`):** Resolves a single image or scans a directory for supported extensions (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`), verifies non-empty files, and decodes via `cv2.imread(..., cv2.IMREAD_COLOR)`. Corrupt or unreadable images raise explicit errors rather than passing `None` into the model.
   - **Live camera mode (`src/run_live_camera.py`):** Opens `cv2.VideoCapture(camera_index)`, verifies `cap.isOpened()`, reads frames in a bounded/interruptible loop, and guarantees `cap.release()` and `cv2.destroyAllWindows()` inside a `try ... finally` block.

2. **Model Resolution & Offline Loading (`resolve_model_path`, `load_model`)**
   - Resolves local `.pt` weights deterministically without network calls:
     1. Explicit `--weights <path>` (checked relative to current working directory, then repository root)
     2. `CATTLE_BREED_MODEL_PATH` environment variable (if set)
     3. `<repo_root>/models/best.pt` (canonical path)
     4. `<repo_root>/best.pt` (root fallback)
     5. `<cwd>/models/best.pt` and `<cwd>/best.pt`
   - Raises `FileNotFoundError` listing searched locations and pointing to `models/README.md` if weights are absent.

3. **YOLOv8m Architecture (`best.pt`)**
   - **Task:** Anchor-free single-stage object detection (`detect`) across `nc = 21` cattle and buffalo breeds.
   - **Backbone:** `Conv` + `C2f` stages (`depth_multiple=0.67`, `width_multiple=0.75`) ending with `SPPF` (Spatial Pyramid Pooling - Fast).
   - **Neck:** Top-down + bottom-up PAN-FPN multi-scale feature fusion (`Upsample`, `Concat`, `C2f`).
   - **Head:** Decoupled anchor-free `Detect` head over P3/8, P4/16, and P5/32 feature maps (`[192, 384, 576]` channels) with Distribution Focal Loss (DFL) box regression and BCE classification.
   - **Parameter & Compute Footprint (verified from checkpoint & training logs):**
     - Training graph (unfused): 169 layers, 25,868,479 parameters, 79.1 GFLOPs.
     - Inference graph (Conv+BN fused): 92 layers, 25,851,919 parameters, 78.8 GFLOPs.

4. **Postprocessing & Output Formatting (`predict_frame`, `extract_detections`)**
   - Filters candidate boxes by `--conf` (default `0.25`) and applies Ultralytics class-wise Non-Maximum Suppression (NMS, default IoU `0.7` in model predictor config).
   - Extracts `Detection` objects (`class_id`, `class_name`, `confidence`, `bbox_xyxy`) sorted in descending confidence order.
   - Renders bounding boxes and labels via `result.plot()` and saves annotated images via `save_annotated_image` (creating output directories automatically).

---

## 2. Repository Module Design

```text
src/
├── __init__.py          # Package marker
├── inference.py         # Pure validation, path/device resolution, prediction extraction, image I/O
├── run_inference.py     # CLI for single-image and batch folder inference
└── run_live_camera.py   # CLI for live webcam inference with resource cleanup
```

### Key Engineering Decisions

- **Shared Inference Core (`src/inference.py`):** Eliminates duplicate model loading, prediction, and device selection logic between image and webcam CLIs.
- **Offline-First Execution:** No cloud API calls or weight downloads occur during inference; only local `.pt` weights and OpenCV/Ultralytics are required at runtime.
- **Testability via Dependency Injection:** `load_model(..., model_factory=...)` and `run_camera(..., capture_factory=...)` allow fast, deterministic `unittest` coverage with mocks without requiring GPU hardware or committing a 52 MB binary to Git.
- **Fail-Fast Validation:** Invalid confidence thresholds (`< 0`, `> 1`, `NaN`), invalid `imgsz`, unavailable CUDA devices, missing weights, and corrupt image files produce clear, contextual error messages and non-zero CLI exit codes (`1`).
