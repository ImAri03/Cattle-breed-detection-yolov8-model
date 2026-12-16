# Model Evaluation & Metrics

This document documents the verified historical evaluation metrics recorded in `notebooks/YoloV8CustomObjectDetection.ipynb` and `best.pt`, clarifies metric definitions, and resolves earlier reporting ambiguities.

---

## 1. Metric Definitions (Why mAP ≠ Accuracy)

Object detection evaluates **both localization (where the animal is)** and **classification (which breed it is)** across confidence thresholds, so single-label classification "accuracy" does not apply:

- **IoU (Intersection over Union):** Overlap ratio between a predicted bounding box and the ground-truth box: $\text{IoU} = \frac{\text{Area}(B_p \cap B_{gt})}{\text{Area}(B_p \cup B_{gt})}$.
- **Precision ($P$):** Fraction of predicted detections that are true positives ($\frac{TP}{TP + FP}$). High precision means fewer false alarms or wrong-breed boxes.
- **Recall ($R$):** Fraction of ground-truth animals that were detected with the right breed and sufficient IoU ($\frac{TP}{TP + FN}$).
- **AP (Average Precision):** Area under the Precision–Recall curve for a single class at a given IoU threshold.
- **mAP@0.5 (`mAP50`):** Mean of per-class AP across all 21 classes using a lenient IoU match threshold of `0.50`.
- **mAP@0.5:0.95 (`mAP50-95`):** Mean AP averaged over 10 stricter IoU thresholds (`0.50, 0.55, ..., 0.95`), rewarding tight, well-aligned bounding boxes.

> **Clarification on Earlier "49.5% Accuracy" Mention:** In Epoch 50 of `train3`, the validation `mAP@0.5` printed `0.495` (49.5%). Referring to this as "49.5% accuracy" is incorrect—`0.495` is `mAP@0.5` at the final epoch, whereas `best.pt` (selected at Epoch 38 by validation fitness/`mAP@0.5:0.95`) achieved **49.2% `mAP@0.5`** and **29.6% `mAP@0.5:0.95`** in the end-of-training validation pass.

---

## 2. Verified Validation Results (`valid` Split)

**Evaluation split:** `valid` (**318 images**, **411 annotated instances**, `imgsz=640`, Tesla T4 GPU).

### Summary Across Recorded Notebook Evaluations

| Evaluation Pass | Source in Repo | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Speed (Pre / Inf / Post) |
|---|---|---:|---:|---:|---:|---|
| Epoch 38 (checkpoint saved as `best.pt`) | `best.pt` `train_metrics` & `train_results` | `0.3866` | `0.5351` | `0.4897` | `0.2944` | — |
| End-of-training validation of fused `best.pt` | Notebook `train3` final block | `0.386` | `0.535` | `0.492` | `0.296` | `0.2 / 10.5 / 2.8 ms` |
| Standalone `yolo mode=val` on `best.pt` | Notebook cell 12 (`runs/detect/val`) | `0.386` | `0.534` | `0.490` | `0.295` | `1.1 / 19.8 / 1.8 ms` |
| Epoch 50 (final epoch, `last.pt`) | Notebook `train3` epoch 50 / `train_results` | `0.459` | `0.497` | `0.495` | `0.283` | — |

> **Why `best.pt` came from Epoch 38 instead of Epoch 50:** Ultralytics selects `best.pt` using fitness dominated by `mAP@0.5:0.95`. Epoch 38 achieved the peak validation `mAP@0.5:0.95` of `0.2944` (vs. `0.2825` at Epoch 50 and `0.2897` at Epoch 40). Note also that small differences (`0.492`/`0.296` vs. `0.490`/`0.295`) between the end-of-training validation and standalone `mode=val` arise from batch-size / padding (`rect`) behavior in Ultralytics validation.

---

## 3. Per-Class Validation Breakdown (`best.pt`)

Recorded from the post-training validation of `best.pt` (`train3`, 318 images / 411 instances):

| Class Name | Val Images | Val Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| `Amritmahal` | 18 | 28 | 0.520 | 0.429 | 0.499 | 0.281 |
| `Banni` | 9 | 9 | 0.436 | 0.556 | 0.452 | 0.257 |
| `Brown swiss cross` | 2 | 4 | 0.126 | 0.188 | 0.104 | 0.0355 |
| `Deoni` | 29 | 40 | 0.450 | 0.575 | 0.545 | 0.348 |
| `Frieswal` | 4 | 4 | 0.192 | 0.250 | 0.329 | 0.287 |
| `Gir` | 18 | 21 | 0.474 | 0.810 | 0.633 | 0.363 |
| `Hallikar` | 42 | 59 | 0.459 | 0.373 | 0.460 | 0.221 |
| `Hariana` | 14 | 16 | 0.373 | 0.625 | 0.468 | 0.324 |
| `Holstein Friesian Cross` | 2 | 2 | 0.420 | 0.761 | 0.745 | 0.609 |
| `Jaffarabadi` | 11 | 11 | 0.359 | 0.612 | 0.352 | 0.265 |
| `Krishna valley` | 21 | 21 | 0.635 | 0.746 | 0.830 | 0.431 |
| `Malnad gidda` | 26 | 30 | 0.486 | 0.767 | 0.645 | 0.374 |
| `Murrah` | 13 | 15 | 0.536 | 0.933 | 0.819 | 0.428 |
| `Nili Ravi` | 6 | 6 | 0.121 | 0.504 | 0.423 | 0.291 |
| `Pulikulam` | 28 | 36 | 0.385 | 0.389 | 0.341 | 0.193 |
| `Sahiwal` | 23 | 38 | 0.466 | 0.395 | 0.437 | 0.270 |
| `Surti` | 12 | 12 | 0.306 | 0.167 | 0.335 | 0.222 |
| `ayrshire cross` | 4 | 4 | 0.255 | 0.250 | 0.578 | 0.329 |
| `jersery` | 2 | 2 | 0.244 | 1.000 | 0.497 | 0.228 |
| `khillari` | 16 | 27 | 0.465 | 0.407 | 0.416 | 0.251 |
| `verchur` | 18 | 26 | 0.404 | 0.500 | 0.416 | 0.214 |
| **All Classes** | **318** | **411** | **0.386** | **0.535** | **0.492** | **0.296** |

### Key Analytical Takeaways

1. **Stronger classes:** `Krishna valley` (`0.830` mAP@0.5), `Murrah` (`0.819`), `Malnad gidda` (`0.645`), `Gir` (`0.633`), and `Deoni` (`0.545`) have distinctive horn curvature, ear/face profiles, or coat markings and >100 training instances.
2. **Low-support statistical variance:** `Holstein Friesian Cross` (`0.745` mAP@0.5) and `jersery` (`1.000` recall) have **only 2 validation instances each**, while `Brown swiss cross`, `Frieswal`, and `ayrshire cross` have **4 validation instances each**. Single-image variance makes those per-class metrics statistically noisy.
3. **Hardest visual confusion clusters:** `Brown swiss cross` (`0.104` mAP@0.5), `Surti` (`0.335`), `Pulikulam` (`0.341`), and `Jaffarabadi` (`0.352`) suffer from low training diversity and strong visual overlap with related cattle/buffalo breeds.

---

## 4. Training Progression (`train3`, `best.pt` `train_results`)

| Epoch | `train/box_loss` | `train/cls_loss` | `train/dfl_loss` | `val/box_loss` | `val/cls_loss` | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Notes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 1.0874 | 3.0776 | 1.6427 | 1.7639 | 2.5972 | 0.2113 | 0.3654 | 0.1666 | 0.0947 | Warmup start |
| 10 | 0.9961 | 2.1858 | 1.5593 | 1.6233 | 2.1768 | 0.2489 | 0.4276 | 0.2893 | 0.1717 | — |
| 20 | 0.8979 | 1.8467 | 1.4744 | 1.5684 | 1.9300 | 0.3718 | 0.4633 | 0.3712 | 0.2159 | — |
| 30 | 0.8163 | 1.5045 | 1.4012 | 1.5607 | 1.8470 | 0.5196 | 0.4081 | 0.3984 | 0.2429 | — |
| **38** | **0.7492** | **1.2757** | **1.3352** | **1.5715** | **1.7392** | **0.3866** | **0.5351** | **0.4897** | **0.2944** | **Best fitness (`best.pt`)** |
| 40 | 0.7234 | 1.1957 | 1.3177 | 1.5895 | — | 0.4401 | 0.5347 | 0.4980 | 0.2897 | Last mosaic epoch |
| 41 | 0.7014 | 0.9238 | 1.4151 | 1.6346 | — | 0.4252 | 0.4413 | 0.4594 | 0.2644 | Mosaic disabled |
| 50 | 0.5315 | 0.5288 | 1.2457 | 1.6028 | — | 0.4593 | 0.4966 | 0.4946 | 0.2825 | Final epoch (`last.pt`) |

> **Training vs. Validation Divergence:** After Epoch 35–40, training losses continued dropping sharply (`train/cls_loss` dropped from `1.20` at Epoch 40 to `0.53` at Epoch 50 once mosaic closed), while `val/box_loss` plateaued around `1.57–1.63` and `mAP@0.5:0.95` peaked at Epoch 38 (`0.2944`), indicating mild late-epoch overfitting to the augmented training set.

---

## 5. Holdout `test` Split & Local CPU Latency

- **Holdout `test` split (159 images):** Only qualitative `mode=predict` (`conf=0.25`) was run in the original Colab notebook (no quantitative `mode=val split=test` table was generated or saved). Additionally, class 17 (`ayrshire cross`) has `0` test instances in the exported dataset, so a full 21-class test evaluation cannot be computed from this split without re-splitting.
- **Inference Speed Comparison:**
  - **Google Colab Tesla T4 GPU (from notebook):** `10.5 ms` (`train3` validation) to `19.8 ms` (standalone `mode=val`) per `640x640` image.
  - **Local Windows CPU (`best.pt`, verified via `src/run_inference.py`):** `264.2–540.8 ms` per image across the 6 samples in `examples/input/` (~1.8–3.8 FPS).
