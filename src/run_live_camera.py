"""CLI for offline live webcam cattle/buffalo breed detection using YOLOv8m."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Sequence

import cv2

# Support direct execution (`python src/run_live_camera.py`) and module execution (`python -m src.run_live_camera`).
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference import (
    DEFAULT_CONFIDENCE,
    DEFAULT_IMGSZ,
    format_detections_summary,
    load_model,
    predict_frame,
    resolve_device,
    validate_confidence,
    validate_imgsz,
)

DEFAULT_WINDOW_NAME = "Cattle Breed Detection - YOLOv8m"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for live webcam inference."""
    parser = argparse.ArgumentParser(
        description="Run offline YOLOv8m cattle and buffalo breed detection on a live webcam feed.",
    )
    parser.add_argument(
        "--camera",
        "--camera-index",
        dest="camera_index",
        type=int,
        default=0,
        help="Camera device index (default: 0).",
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
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process before exiting.",
    )
    parser.add_argument(
        "--window-name",
        default=DEFAULT_WINDOW_NAME,
        help=f"OpenCV display window title (default: '{DEFAULT_WINDOW_NAME}').",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Process camera frames and log detections to stdout without opening a GUI window.",
    )
    return parser.parse_args(argv)


def _should_exit_window(window_name: str) -> bool:
    """Return True if the user pressed 'q'/ESC or closed the OpenCV window."""
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):  # 'q' or ESC
        return True

    try:
        # Returns < 1 when the user clicks the window close button.
        if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            return True
    except cv2.error:
        return False

    return False


def run_camera(
    camera_index: int = 0,
    weights: str | Path | None = None,
    conf: float = DEFAULT_CONFIDENCE,
    device: str | None = "auto",
    imgsz: int = DEFAULT_IMGSZ,
    max_frames: int | None = None,
    window_name: str = DEFAULT_WINDOW_NAME,
    display: bool = True,
    model_factory: Callable[[str], object] | None = None,
    capture_factory: Callable[[int], object] | None = None,
) -> int:
    """Run live webcam inference loop with guaranteed resource cleanup.

    Returns the number of frames processed.
    """
    if camera_index < 0:
        raise ValueError(f"Camera index must be non-negative, got {camera_index}.")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"--max-frames must be a positive integer, got {max_frames}.")

    validated_conf = validate_confidence(conf)
    validated_imgsz = validate_imgsz(imgsz)
    resolved_device = resolve_device(device)
    model, resolved_weights = load_model(weights=weights, model_factory=model_factory)

    print(f"Loaded weights: {resolved_weights}")
    print(f"Device: {resolved_device} | Confidence threshold: {validated_conf:.2f} | Camera: {camera_index}")
    if display:
        print("Press 'q' or ESC in the preview window to quit.")

    cap_factory = capture_factory if capture_factory is not None else cv2.VideoCapture
    cap = cap_factory(camera_index)
    if cap is None or not cap.isOpened():
        if cap is not None:
            cap.release()
        raise RuntimeError(
            f"Unable to open camera at index {camera_index}. "
            "Check that a webcam is connected, not in use by another app, and try --camera 1 if external."
        )

    frames_processed = 0
    try:
        while max_frames is None or frames_processed < max_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                if frames_processed == 0:
                    raise RuntimeError(
                        f"Camera {camera_index} opened, but failed to deliver an initial frame."
                    )
                break

            result = predict_frame(
                model=model,
                frame=frame,
                conf=validated_conf,
                device=resolved_device,
                imgsz=validated_imgsz,
                source_name=f"camera:{camera_index}",
            )
            frames_processed += 1

            if display:
                cv2.imshow(window_name, result.annotated_image)
                if _should_exit_window(window_name):
                    break
            else:
                print(
                    f"[frame {frames_processed}] {format_detections_summary(result.detections)} "
                    f"({result.inference_ms:.1f} ms)"
                )
    except KeyboardInterrupt:
        print("\nInterrupted by user; shutting down camera stream.")
    finally:
        cap.release()
        if display:
            cv2.destroyAllWindows()

    return frames_processed


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for live webcam inference."""
    args = parse_args(argv)
    try:
        run_camera(
            camera_index=args.camera_index,
            weights=args.weights,
            conf=args.conf,
            device=args.device,
            imgsz=args.imgsz,
            max_frames=args.max_frames,
            window_name=args.window_name,
            display=not args.no_display,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except cv2.error as exc:
        print(
            f"OpenCV display/video error: {exc}. "
            "If running in a headless environment, retry with --no-display.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
