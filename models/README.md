# Model Weights (`best.pt`)

Model weight binaries (`*.pt`) are intentionally excluded from Git tracking via `.gitignore` because:

1. **File size:** The trained checkpoint is ~52.1 MB (`52,052,882` bytes).
2. **Licensing:** Checkpoint metadata produced by Ultralytics `8.3.202` carries an `AGPL-3.0` notice (`https://ultralytics.com/license`), whereas this repository's Python source code is MIT-licensed (`LICENSE`). Keeping weights out of Git ensures no third-party AGPL-3.0 binary is redistributed alongside MIT source code without explicit intent.

---

## Expected File Path

Place your trained weights at:

```text
models/best.pt
```

For convenience and backward compatibility with earlier clones, the CLI scripts (`src/run_inference.py` and `src/run_live_camera.py`) check for weights in this order when `--weights` is not specified:

1. `CATTLE_BREED_MODEL_PATH` environment variable (if set)
2. `models/best.pt` (canonical path)
3. `best.pt` (repository root fallback)
4. `models/best.pt` or `best.pt` relative to the current working directory

You can also pass `--weights /path/to/best.pt` explicitly.

---

## How to Obtain or Reproduce `best.pt`

### Option A: Use Your Existing Trained Checkpoint

If you already trained or downloaded the original checkpoint, copy it into `models/best.pt`.

### Option B: Retrain from Scratch via the Training Notebook or CLI

1. Obtain the dataset (`cattle-ddm3j/cattle-zocu9`, version `3`, CC BY 4.0) from Roboflow Universe (`https://universe.roboflow.com/cattle-ddm3j/cattle-zocu9/dataset/3`) using your own `ROBOFLOW_API_KEY`, or use `notebooks/YoloV8CustomObjectDetection.ipynb` in Google Colab (Tesla T4 recommended).
2. Train YOLOv8m with the repository configuration:
   ```bash
   yolo task=detect mode=train model=yolov8m.pt data=config/data.yaml epochs=50 imgsz=640 batch=16
   ```
3. Copy the resulting `runs/detect/train*/weights/best.pt` to `models/best.pt`.

---

## Verified Reference Checkpoint Metadata

The original `best.pt` artifact inspected locally has the following verified properties:

| Property | Value |
|---|---|
| Base architecture | YOLOv8m (`yolov8m.pt`, `nc=21`) |
| Ultralytics version | `8.3.202` |
| Checkpoint timestamp | `2025-09-21T08:07:18.431523` |
| Fused inference summary | 92 layers, 25,851,919 parameters, 78.8 GFLOPs |
| Unfused training summary | 169 layers, 25,868,479 parameters, 79.1 GFLOPs |
| File size | `52,052,882` bytes (~52.1 MB) |
| SHA-256 checksum | `8be57829e0c5180ab99670523e53709c4d5b95e14451fb90039e3a287f129ac1` |
| Embedded checkpoint license | `AGPL-3.0` (`https://ultralytics.com/license`) |

Verify your local weights checksum on Linux/macOS or Windows PowerShell:

```bash
# Linux / macOS
sha256sum models/best.pt
```

```powershell
# Windows PowerShell
Get-FileHash models\best.pt -Algorithm SHA256
```
