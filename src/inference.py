"""Shared offline YOLOv8m inference utilities for cattle and buffalo breed detection."""

from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IMGSZ = 640
MODEL_ENV_VAR = "CATTLE_BREED_MODEL_PATH"
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class Detection:
    """Single object detection emitted by the YOLO model."""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass
class InferenceResult:
    """Structured inference output for an image or video frame."""

    source: str
    detections: list[Detection]
    annotated_image: np.ndarray
    inference_ms: float


def validate_confidence(conf: float) -> float:
    """Validate that confidence threshold is a finite float in [0.0, 1.0]."""
    try:
        value = float(conf)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Confidence threshold must be numeric, got {conf!r}.") from exc

    if math.isnan(value) or math.isinf(value) or not (0.0 <= value <= 1.0):
        raise ValueError(
            f"Confidence threshold must be between 0.0 and 1.0 inclusive, got {conf!r}."
        )
    return value


def validate_imgsz(imgsz: int) -> int:
    """Validate that inference image size is a positive integer."""
    if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
        raise ValueError(f"Image size must be a positive integer, got {imgsz!r}.")
    return imgsz


def resolve_device(device: str | None = None) -> str:
    """Resolve and validate the inference device ('auto', 'cpu', 'cuda', 'mps', or GPU index)."""
    cuda_available = torch.cuda.is_available()
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = bool(mps_backend is not None and mps_backend.is_available())

    if device is None or str(device).strip().lower() in ("", "auto"):
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"

    normalized = str(device).strip()
    lower = normalized.lower()

    if lower.startswith("cuda") or lower.isdigit():
        if not cuda_available:
            raise RuntimeError(
                f"CUDA device '{normalized}' was requested, but CUDA is not available in this "
                "PyTorch environment. Use --device cpu or --device auto."
            )
        return normalized

    if lower == "mps" and not mps_available:
        raise RuntimeError(
            "MPS device 'mps' was requested, but MPS is not available on this host. "
            "Use --device cpu or --device auto."
        )

    return normalized


def resolve_model_path(
    weights: str | Path | None = None,
    repo_root: Path | None = None,
    cwd: Path | None = None,
) -> Path:
    """Resolve model weights path with clear actionable errors when missing.

    Resolution order when ``weights`` is omitted:
    1. ``CATTLE_BREED_MODEL_PATH`` environment variable (if set)
    2. ``<repo_root>/models/best.pt``
    3. ``<repo_root>/best.pt``
    4. ``<cwd>/models/best.pt`` and ``<cwd>/best.pt``
    """
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    current_dir = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()

    if weights is not None and str(weights).strip():
        raw_path = Path(weights).expanduser()
        candidates = [raw_path]
        if not raw_path.is_absolute():
            candidates.append(root / raw_path)

        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()

        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(
            f"Model weights file not found at '{weights}' (searched: {searched}). "
            "Place trained weights at 'models/best.pt' or see models/README.md for setup instructions."
        )

    env_override = os.environ.get(MODEL_ENV_VAR, "").strip()
    if env_override:
        env_path = Path(env_override).expanduser()
        if env_path.is_file():
            return env_path.resolve()
        raise FileNotFoundError(
            f"Environment variable {MODEL_ENV_VAR} points to '{env_override}', which does not exist "
            "or is not a file. Update the variable or place trained weights at 'models/best.pt'."
        )

    default_candidates: list[Path] = [
        root / "models" / "best.pt",
        root / "best.pt",
        current_dir / "models" / "best.pt",
        current_dir / "best.pt",
    ]

    # Deduplicate candidate paths while preserving lookup priority.
    unique_candidates: list[Path] = []
    seen: set[Path] = set()
    for candidate in default_candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_candidates.append(resolved)
            if resolved.is_file():
                return resolved

    searched = "\n  - ".join(str(p) for p in unique_candidates)
    raise FileNotFoundError(
        "Model weights 'best.pt' could not be found. Searched:\n"
        f"  - {searched}\n"
        "Place your trained YOLOv8m weights at 'models/best.pt', pass '--weights <path>', "
        f"or set {MODEL_ENV_VAR}. See models/README.md for details."
    )


def load_model(
    weights: str | Path | None = None,
    repo_root: Path | None = None,
    cwd: Path | None = None,
    model_factory: Callable[[str], Any] | None = None,
) -> tuple[Any, Path]:
    """Resolve weights and instantiate a local YOLO model offline."""
    resolved_weights = resolve_model_path(weights=weights, repo_root=repo_root, cwd=cwd)
    if model_factory is None:
        from ultralytics import YOLO  # Deferred import keeps CLI startup/help fast and testable.

        factory: Callable[[str], Any] = YOLO
    else:
        factory = model_factory

    logger.info("Loading YOLOv8 model from %s", resolved_weights)
    try:
        model = factory(str(resolved_weights))
    except (FileNotFoundError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model weights from '{resolved_weights}': {exc}. "
            "Verify the file is a valid YOLOv8 .pt checkpoint (see models/README.md)."
        ) from exc
    return model, resolved_weights


def validate_image_file(
    image_path: str | Path,
    allowed_extensions: Sequence[str] = SUPPORTED_IMAGE_EXTENSIONS,
) -> Path:
    """Validate that an input path points to an existing, non-empty supported image file."""
    path = Path(image_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Input image not found: {path}")
    if not path.is_file():
        raise ValueError(f"Input path is not a file: {path}")

    suffix = path.suffix.lower()
    allowed = tuple(ext.lower() for ext in allowed_extensions)
    if suffix not in allowed:
        raise ValueError(
            f"Unsupported image extension '{suffix or '<none>'}' for '{path.name}'. "
            f"Supported formats: {', '.join(allowed)}"
        )

    if path.stat().st_size == 0:
        raise ValueError(f"Input image file is empty (0 bytes): {path}")

    return path.resolve()


def load_image(image_path: str | Path) -> np.ndarray:
    """Validate and decode an image from disk as a BGR numpy array."""
    validated_path = validate_image_file(image_path)
    frame = cv2.imread(str(validated_path), cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError(
            f"Could not decode image file '{validated_path}'. The file may be corrupted or not a valid image."
        )
    return frame


def collect_image_paths(
    source: str | Path,
    allowed_extensions: Sequence[str] = SUPPORTED_IMAGE_EXTENSIONS,
) -> list[Path]:
    """Collect validated image path(s) from either a single file or a directory."""
    source_path = Path(source).expanduser()
    if not source_path.exists():
        raise FileNotFoundError(f"Input source does not exist: {source_path}")

    if source_path.is_file():
        return [validate_image_file(source_path, allowed_extensions=allowed_extensions)]

    if not source_path.is_dir():
        raise ValueError(f"Input source must be an image file or directory: {source_path}")

    allowed = {ext.lower() for ext in allowed_extensions}
    image_paths = [
        entry.resolve()
        for entry in sorted(source_path.iterdir(), key=lambda p: p.name.lower())
        if entry.is_file() and entry.suffix.lower() in allowed
    ]
    return image_paths


def _lookup_class_name(
    class_id: int,
    names: dict[int, str] | Sequence[str] | None,
) -> str:
    """Map numeric class ID to breed label with safe fallback."""
    if isinstance(names, dict):
        if class_id in names:
            return str(names[class_id])
        str_key = str(class_id)
        if str_key in names:
            return str(names[str_key])  # type: ignore[index]
    elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return f"class_{class_id}"


def _to_scalar(value: Any) -> float:
    """Convert a 0-d or 1-element tensor/ndarray/scalar into a Python float."""
    if hasattr(value, "item"):
        return float(value.item())
    if isinstance(value, (list, tuple)):
        return float(value[0])
    return float(value)


def _to_bbox_tuple(coords: Any) -> tuple[float, float, float, float]:
    """Convert xyxy coordinates into a 4-float tuple."""
    if hasattr(coords, "tolist"):
        values = coords.tolist()
    else:
        values = list(coords)
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def extract_detections(
    result: Any,
    class_names: dict[int, str] | Sequence[str] | None = None,
) -> list[Detection]:
    """Extract structured detections sorted by descending confidence."""
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    names = class_names if class_names is not None else getattr(result, "names", None)
    detections: list[Detection] = []
    for box in boxes:
        cls_id = int(_to_scalar(box.cls[0]))
        conf = float(_to_scalar(box.conf[0]))
        xyxy = _to_bbox_tuple(box.xyxy[0])
        label = _lookup_class_name(cls_id, names)
        detections.append(
            Detection(
                class_id=cls_id,
                class_name=label,
                confidence=conf,
                bbox_xyxy=xyxy,
            )
        )

    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections


def predict_frame(
    model: Any,
    frame: np.ndarray,
    conf: float = DEFAULT_CONFIDENCE,
    device: str | None = None,
    imgsz: int = DEFAULT_IMGSZ,
    source_name: str = "<frame>",
) -> InferenceResult:
    """Run offline YOLOv8 prediction on a single BGR numpy image frame."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Input frame must be a non-empty numpy ndarray.")
    if frame.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image array, got shape {frame.shape}.")

    validated_conf = validate_confidence(conf)
    validated_imgsz = validate_imgsz(imgsz)
    resolved_device = resolve_device(device)

    start_time = time.perf_counter()
    results = model.predict(
        source=frame,
        conf=validated_conf,
        device=resolved_device,
        imgsz=validated_imgsz,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    if not results:
        return InferenceResult(
            source=source_name,
            detections=[],
            annotated_image=frame.copy(),
            inference_ms=elapsed_ms,
        )

    first_result = results[0]
    model_names = getattr(model, "names", None)
    detections = extract_detections(first_result, class_names=model_names)
    annotated = first_result.plot()

    return InferenceResult(
        source=source_name,
        detections=detections,
        annotated_image=annotated,
        inference_ms=elapsed_ms,
    )


def save_annotated_image(annotated_image: np.ndarray, output_path: str | Path) -> Path:
    """Save an annotated BGR image to disk, creating parent directories if needed."""
    if annotated_image is None or not isinstance(annotated_image, np.ndarray) or annotated_image.size == 0:
        raise ValueError("Annotated image must be a non-empty numpy ndarray.")

    dest = Path(output_path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(dest), annotated_image)
    if not success:
        raise OSError(f"Failed to write annotated image to '{dest}'.")
    return dest.resolve()


def format_detections_summary(detections: Sequence[Detection]) -> str:
    """Format detections into a concise human-readable summary string."""
    if not detections:
        return "no detections"
    return ", ".join(f"{det.class_name} ({det.confidence:.2f})" for det in detections)
