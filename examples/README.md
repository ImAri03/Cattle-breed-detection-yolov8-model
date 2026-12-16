# Example Inputs & Genuine Inference Outputs

All sample inputs in `examples/input/` come from the **Roboflow Universe `cattle-ddm3j/cattle-zocu9` (version 3) `test` split**, licensed under **CC BY 4.0** (`https://universe.roboflow.com/cattle-ddm3j/cattle-zocu9/dataset/3`).

All annotated images in `examples/output/` were generated offline on CPU (`--conf 0.25 --device cpu`) with the project's `best.pt` checkpoint via:

```bash
python src/run_inference.py --source examples/input --output examples/output --device cpu --conf 0.25
```

## Sample Inventory & Provenance

| Filename | Ground Truth (`test/labels`) | Genuine `best.pt` Prediction (`conf=0.25`) | Notes |
|---|---|---|---|
| `Deoni_42_jpg.rf.ade3367de2931fa44de2a863404c2147.jpg` | `Deoni` | `Deoni (0.91)` | Foreground Deoni detected clearly; small distant background herd not boxed |
| `Gir_25_jpg.rf.9fa898b9c6b789ae708b8faed1a83942.jpg` | `Gir` | `Gir (0.79)` | Outdoor farm setting with handler present |
| `Murrah-30-_jpg.rf.dab9e877bfd409825e75d24f5f3bcea6.jpg` | `Murrah` | `Murrah (0.80)` | Seated buffalo in pasture foliage |
| `Nili-Ravi-27-_jpg.rf.6e4e7f54a60475adb7a87b59f7dba34d.jpg` | `Nili Ravi` | `Nili Ravi (0.53)` | Tightly framed buffalo near barn tree |
| `Amritmahal_33_png.rf.4b03409eb31685b22509a9f20e4463d0.jpg` | `2x Amritmahal` | `Amritmahal (0.85)`, `Amritmahal (0.69)`, `Amritmahal (0.25)` | Multi-animal scene showing an overlapping duplicate box at `conf=0.25` |
| `Hallikar_137_jpg.rf.e71c9276ae52b749a42525b9aa07f607.jpg` | `Hallikar` | `Deoni (0.42)`, `Pulikulam (0.32)` | Challenging inter-breed confusion example among grey/white indigenous cattle |
