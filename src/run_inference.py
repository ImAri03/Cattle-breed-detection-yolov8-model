"""CLI for offline batch and single-image cattle/buffalo breed detection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Sequence

# Support direct execution (`python src/run_inference.py`) and module execution (`python -m src.run_inference`).
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    InferenceResult,
    REPO_ROOT,
    collect_image_paths,
    format_detections_summary,
    load_image,
    load_model,
    predict_frame,
    resolve_device,
    save_annotated_image,
    validate_confidence,
    validate_imgsz,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for image inference."""
    parser = argparse.ArgumentParser(
        description="Run offline YOLOv8m cattle and buffalo breed detection on an image or directory.",
    )
    parser.add_argument(
        "-s",
        "--source",
        default=str(REPO_ROOT / "examples" / "input"),
        help="Path to an input image or directory of images (default: examples/input).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(REPO_ROOT / "output_images"),
        help="Directory where annotated output images are saved (default: output_images).",
    )
    parser.add_argument(
        "-w",
        "--weights",
        default=None,
        help="Path to YOLOv8 .pt weights (default: auto-resolve models/best.pt or best.pt).",
    )
    parser.add_argument(
        "-c",
        "--conf",
        type=float,
        default=DEFAULT_CONFIDENCE,
        help=f"Confidence threshold in [0.0, 1.0] (default: {DEFAULT_CONFIDENCE}).",
    )
    parser.add_argument(
        "-d",
        "--device",
        default="auto",
        help="Inference device: 'auto', 'cpu', 'cuda', '0', or 'mps' (default: auto).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help=f"Inference input image size (default: {DEFAULT_IMGSZ}).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Run inference and print results without writing output images to disk.",
    )
    return parser.parse_args(argv)


def process_images(
    source: str | Path,
    output_dir: str | Path,
    weights: str | Path | None = None,
    conf: float = DEFAULT_CONFIDENCE,
    device: str | None = "auto",
    imgsz: int = DEFAULT_IMGSZ,
    save_outputs: bool = True,
    model_factory: Callable[[str], object] | None = None,
) -> tuple[list[InferenceResult], list[tuple[Path, str]]]:
    """Run inference over a single image or directory of images.

    Returns a tuple of ``(successful_results, failures)`` where each failure is
    ``(image_path, error_message)``.
    """
    validated_conf = validate_confidence(conf)
    validated_imgsz = validate_imgsz(imgsz)
    resolved_device = resolve_device(device)
    image_paths = collect_image_paths(source)

    if not image_paths:
        print(f"No supported images found in '{source}'.")
        return [], []

    single_file_mode = Path(source).expanduser().is_file()
    preloaded_single_frame = load_image(image_paths[0]) if single_file_mode else None

    model, resolved_weights = load_model(weights=weights, model_factory=model_factory)
    print(f"Loaded weights: {resolved_weights}")
    print(f"Device: {resolved_device} | Confidence threshold: {validated_conf:.2f} | imgsz: {validated_imgsz}")

    out_path = Path(output_dir).expanduser()
    if save_outputs:
        out_path.mkdir(parents=True, exist_ok=True)

    results: list[InferenceResult] = []
    failures: list[tuple[Path, str]] = []

    for img_path in image_paths:
        try:
            frame = preloaded_single_frame if preloaded_single_frame is not None else load_image(img_path)
            result = predict_frame(
                model=model,
                frame=frame,
                conf=validated_conf,
                device=resolved_device,
                imgsz=validated_imgsz,
                source_name=str(img_path),
            )
            if save_outputs:
                dest_file = out_path / img_path.name
                saved_path = save_annotated_image(result.annotated_image, dest_file)
                saved_note = f" -> saved to {saved_path}"
            else:
                saved_note = ""

            print(
                f"[{img_path.name}] {format_detections_summary(result.detections)} "
                f"({result.inference_ms:.1f} ms){saved_note}"
            )
            results.append(result)
        except Exception as exc:
            if single_file_mode:
                raise
            failures.append((img_path, str(exc)))
            print(f"[{img_path.name}] ERROR: {exc}", file=sys.stderr)

    return results, failures


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for offline image inference."""
    args = parse_args(argv)
    try:
        results, failures = process_images(
            source=args.source,
            output_dir=args.output,
            weights=args.weights,
            conf=args.conf,
            device=args.device,
            imgsz=args.imgsz,
            save_outputs=not args.no_save,
        )
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if failures:
        print(
            f"Completed with {len(results)} succeeded and {len(failures)} failed image(s).",
            file=sys.stderr,
        )
        return 1

    if results:
        print(f"Processed {len(results)} image(s) successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
