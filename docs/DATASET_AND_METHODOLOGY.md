# Dataset & Training Methodology

All figures in this document are verified directly from `config/data.yaml`, `README.dataset.txt`, `README.roboflow.txt`, local split label counts, `notebooks/YoloV8CustomObjectDetection.ipynb`, and `best.pt` checkpoint metadata.

---

## 1. Dataset Provenance

- **Roboflow Universe Project:** `cattle-ddm3j/cattle-zocu9` (version `3`)
- **Dataset URL:** `https://universe.roboflow.com/cattle-ddm3j/cattle-zocu9/dataset/3`
- **Export Timestamp:** September 21, 2025, 06:31 AM GMT
- **Annotation Format:** YOLOv8 (`nc: 21`)
- **Dataset License:** Creative Commons Attribution 4.0 (`CC BY 4.0`)

---

## 2. Dataset Split & Class Distribution

Across all three splits, the exported dataset contains **3,813 images** and **4,957 labeled object instances**:

| Split | Images | Label Files | Total Instances | Bounding-Box Lines | Polygon Lines |
|---|---:|---:|---:|---:|---:|
| `train` | 3,336 | 3,336 | 4,353 | 4,344 | 9 |
| `valid` | 318 | 318 | 411 | 411 | 0 |
| `test` | 159 | 159 | 193 | 193 | 0 |
| **Total** | **3,813** | **3,813** | **4,957** | **4,948** | **9** |

> **Mixed Box/Polygon Note:** Nine annotation lines in `train/labels/` (across 3 source groups: `Amritmahal_47`, `Amritmahal_62`, and `Pulikulam_84`, each appearing in 3 augmented copies) contain polygon vertices instead of 4-value bounding boxes. During training, Ultralytics emitted `WARNING: Box and segment counts should be equal, but got len(segments) = 12, len(boxes) = 4353`, automatically converted/dropped segment masks, and trained strictly on bounding boxes.

### Exact Class Inventory & Per-Split Counts

The table below preserves the **exact** class IDs and label strings stored in `config/data.yaml` and inside `best.pt` (`model.names`). Notice that the dataset contains minor upstream spelling/casing artifacts (`'jersery'`, `'verchur'`, `'ayrshire cross'`, `'khillari'`) which must be preserved so model class indices remain aligned with `best.pt`.

| ID | Exact Model / `data.yaml` Label | Type | Train Imgs / Inst | Valid Imgs / Inst | Test Imgs / Inst |
|---:|---|---|---:|---:|---:|
| 0 | `Amritmahal` | Indigenous Cattle | 192 / 351 | 18 / 28 | 13 / 22 |
| 1 | `Banni` | Buffalo | 117 / 117 | 9 / 9 | 8 / 8 |
| 2 | `Brown swiss cross` | Crossbreed Cattle | 51 / 57 | 2 / 4 | 3 / 3 |
| 3 | `Deoni` | Indigenous Cattle | 189 / 243 | 29 / 40 | 7 / 7 |
| 4 | `Frieswal` | Crossbreed Cattle | 39 / 39 | 4 / 4 | 2 / 2 |
| 5 | `Gir` | Indigenous Cattle | 210 / 300 | 18 / 21 | 9 / 10 |
| 6 | `Hallikar` | Indigenous Cattle | 396 / 549 | 42 / 59 | 19 / 24 |
| 7 | `Hariana` | Indigenous Cattle | 231 / 264 | 14 / 16 | 9 / 9 |
| 8 | `Holstein Friesian Cross` | Crossbreed Cattle | 57 / 84 | 2 / 2 | 1 / 2 |
| 9 | `Jaffarabadi` | Buffalo | 108 / 114 | 11 / 11 | 7 / 8 |
| 10 | `Krishna valley` | Indigenous Cattle | 195 / 216 | 21 / 21 | 13 / 17 |
| 11 | `Malnad gidda` | Indigenous Cattle | 213 / 330 | 26 / 30 | 7 / 13 |
| 12 | `Murrah` | Buffalo | 114 / 129 | 13 / 15 | 4 / 4 |
| 13 | `Nili Ravi` | Buffalo | 129 / 135 | 6 / 6 | 5 / 5 |
| 14 | `Pulikulam` | Indigenous Cattle | 258 / 378 | 28 / 36 | 10 / 10 |
| 15 | `Sahiwal` | Indigenous Cattle | 192 / 246 | 23 / 38 | 12 / 14 |
| 16 | `Surti` | Buffalo | 108 / 108 | 12 / 12 | 7 / 7 |
| 17 | `ayrshire cross` | Crossbreed Cattle | 51 / 51 | 4 / 4 | **0 / 0** |
| 18 | `jersery` | Exotic / Jersey Cattle | 48 / 63 | 2 / 2 | 2 / 2 |
| 19 | `khillari` | Indigenous Cattle | 231 / 276 | 16 / 27 | 14 / 17 |
| 20 | `verchur` | Indigenous Cattle | 222 / 303 | 18 / 26 | 7 / 9 |

> **Class Imbalance Observation:** `Hallikar` has 549 training instances and 59 validation instances, whereas crossbreed/exotic classes have very few examples (`Frieswal`: 39 train / 4 valid / 2 test; `ayrshire cross`: 51 train / 4 valid / 0 test; `Brown swiss cross`: 57 train / 4 valid / 3 test; `Holstein Friesian Cross`: 84 train / 2 valid / 2 test; `jersery`: 63 train / 2 valid / 2 test).

---

## 3. Preprocessing & Augmentation Pipeline

### A. Offline Roboflow Export Pipeline (`README.roboflow.txt`)

- **Auto-orientation** of pixel data (EXIF orientation stripped)
- **Resize:** `640x640` (Stretch)
- **Auto-contrast:** Contrast stretching
- **3x Dataset Augmentation** (3 versions generated per training source image, meaning 3,336 training images derive from roughly ~1,112 source images):
  - 50% horizontal flip; 50% vertical flip
  - Equal probability of 90-degree rotations: none, clockwise, counter-clockwise, upside-down
  - Random crop: 0% to 28%
  - Random rotation: -15° to +15°
  - Random shear: -13° to +13° horizontal, -15° to +15° vertical
  - Random brightness: -21% to +21%; random exposure: -15% to +15%
  - Random Gaussian blur: 0 to 4.3 px
  - Salt-and-pepper noise: 1.64% of pixels

### B. Online Ultralytics Training Augmentation (`best.pt` `train_args` & Colab log)

- **Color jitter:** `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`
- **Geometric:** `fliplr=0.5`, `flipud=0.0`, `translate=0.1`, `scale=0.5`, `degrees=0.0`, `shear=0.0`, `perspective=0.0`
- **Composition & occlusion:** `mosaic=1.0` (disabled for final 10 epochs via `close_mosaic=10`), `mixup=0.0`, `copy_paste=0.0`, `erasing=0.4`, `auto_augment=randaugment`
- **Albumentations (Ultralytics defaults):** `Blur(p=0.01)`, `MedianBlur(p=0.01)`, `ToGray(p=0.01)`, `CLAHE(p=0.01)`

---

## 4. Training Environment & Hyperparameters

Verified from `notebooks/YoloV8CustomObjectDetection.ipynb` (run `train3`) and `best.pt` checkpoint `train_args`:

| Parameter | Recorded Value | Source / Notes |
|---|---|---|
| Hardware | Google Colab Tesla T4 (15,095 MiB VRAM), 2× Xeon CPU @ 2.20 GHz, 12.67 GB RAM | `!nvidia-smi` / `!yolo checks` |
| Software | Python `3.12.11`, PyTorch `2.8.0+cu126`, CUDA `12.6`, Ultralytics `8.3.202` | Notebook outputs |
| Base model | `yolov8m.pt` (COCO-pretrained; 469/475 parameter tensors transferred, `nc` overridden 80 → 21) | Notebook `train3` log |
| Epochs | `50` (finished in `1.657 hours` / `5,965.74 s`; best checkpoint selected at Epoch 38) | `best.pt` `train_results` |
| Input size | `640` (`imgsz=640`) | `train3` args |
| Batch size | `16` (`nbs=64`) | `train3` args |
| Precision | AMP (`amp=True`), `model.22.dfl.conv.weight` frozen | `train3` log |
| Optimizer | `optimizer=auto` resolved to `AdamW(lr=0.0004, momentum=0.9)` (`weight_decay=0.0005`) | `train3` log (CLI `lr0=0.01` overridden) |
| Warmup & schedule | `warmup_epochs=3.0`, `warmup_momentum=0.8`, `cos_lr=False`, `patience=100` | `train3` args |
| Loss weights | `box=7.5`, `cls=0.5`, `dfl=1.5` | `train3` args |
| Seed | `0` (`deterministic=True`) | `train3` args |

> **Historical Notebook Note:** An earlier cell (`train2`) accidentally passed `imgsz=3813` (matching total dataset image count rather than pixel size) for `epochs=30` and was immediately interrupted via `^C` before Epoch 1 completed. The final model `best.pt` was produced solely by `train3`.
