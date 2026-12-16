"""Unit and optional real-model integration tests for src.inference."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import yaml

from src.inference import (
    MODEL_ENV_VAR,
    REPO_ROOT,
    collect_image_paths,
    extract_detections,
    format_detections_summary,
    load_image,
    load_model,
    predict_frame,
    resolve_device,
    resolve_model_path,
    save_annotated_image,
    validate_confidence,
    validate_image_file,
    validate_imgsz,
)

EXPECTED_CLASS_NAMES = [
    "Amritmahal",
    "Banni",
    "Brown swiss cross",
    "Deoni",
    "Frieswal",
    "Gir",
    "Hallikar",
    "Hariana",
    "Holstein Friesian Cross",
    "Jaffarabadi",
    "Krishna valley",
    "Malnad gidda",
    "Murrah",
    "Nili Ravi",
    "Pulikulam",
    "Sahiwal",
    "Surti",
    "ayrshire cross",
    "jersery",
    "khillari",
    "verchur",
]


def _has_local_weights() -> bool:
    try:
        resolve_model_path()
        return True
    except FileNotFoundError:
        return False


def _make_mock_box(cls_id: int, conf: float, xyxy: tuple[float, float, float, float]) -> SimpleNamespace:
    return SimpleNamespace(
        cls=np.array([cls_id], dtype=np.float32),
        conf=np.array([conf], dtype=np.float32),
        xyxy=np.array([list(xyxy)], dtype=np.float32),
    )


class TestModelPathResolution(unittest.TestCase):
    def test_prefers_models_dir_over_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "best.pt").write_bytes(b"root-weights")
            models_dir = root / "models"
            models_dir.mkdir()
            preferred = models_dir / "best.pt"
            preferred.write_bytes(b"models-weights")

            with patch.dict(os.environ, {MODEL_ENV_VAR: ""}, clear=False):
                resolved = resolve_model_path(repo_root=root, cwd=root)
            self.assertEqual(resolved, preferred.resolve())

    def test_falls_back_to_repo_root_best_pt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            root_weights = root / "best.pt"
            root_weights.write_bytes(b"root-weights")

            with patch.dict(os.environ, {MODEL_ENV_VAR: ""}, clear=False):
                resolved = resolve_model_path(repo_root=root, cwd=root)
            self.assertEqual(resolved, root_weights.resolve())

    def test_uses_environment_variable_when_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom = Path(tmp) / "custom.pt"
            custom.write_bytes(b"weights")
            with patch.dict(os.environ, {MODEL_ENV_VAR: str(custom)}, clear=False):
                resolved = resolve_model_path(repo_root=Path(tmp), cwd=Path(tmp))
            self.assertEqual(resolved, custom.resolve())

    def test_explicit_weights_relative_to_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subdir = root / "weights_store"
            subdir.mkdir()
            weights = subdir / "trained.pt"
            weights.write_bytes(b"weights")

            resolved = resolve_model_path(weights="weights_store/trained.pt", repo_root=root, cwd=Path(tmp) / "other")
            self.assertEqual(resolved, weights.resolve())

    def test_missing_weights_raises_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.dict(os.environ, {MODEL_ENV_VAR: ""}, clear=False):
                with self.assertRaises(FileNotFoundError) as ctx:
                    resolve_model_path(repo_root=root, cwd=root)
            self.assertIn("models/best.pt", str(ctx.exception))
            self.assertIn("models/README.md", str(ctx.exception))

    def test_missing_explicit_weights_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError) as ctx:
                resolve_model_path(weights="nonexistent.pt", repo_root=Path(tmp), cwd=Path(tmp))
            self.assertIn("nonexistent.pt", str(ctx.exception))

    def test_load_model_uses_factory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "best.pt"
            weights.write_bytes(b"weights")
            fake_model = object()
            factory = MagicMock(return_value=fake_model)

            with patch.dict(os.environ, {MODEL_ENV_VAR: ""}, clear=False):
                model, path = load_model(repo_root=root, cwd=root, model_factory=factory)

            self.assertIs(model, fake_model)
            self.assertEqual(path, weights.resolve())
            factory.assert_called_once_with(str(weights.resolve()))


class TestValidationAndImageIO(unittest.TestCase):
    def test_validate_confidence_accepts_boundaries(self) -> None:
        self.assertEqual(validate_confidence(0.0), 0.0)
        self.assertEqual(validate_confidence(0.25), 0.25)
        self.assertEqual(validate_confidence(1.0), 1.0)

    def test_validate_confidence_rejects_invalid_values(self) -> None:
        for bad in (-0.01, 1.01, float("nan"), float("inf"), "not-a-number"):
            with self.assertRaises(ValueError):
                validate_confidence(bad)  # type: ignore[arg-type]

    def test_validate_imgsz(self) -> None:
        self.assertEqual(validate_imgsz(640), 640)
        for bad in (0, -32, True, "640"):
            with self.assertRaises(ValueError):
                validate_imgsz(bad)  # type: ignore[arg-type]

    def test_resolve_device_auto_and_explicit(self) -> None:
        with patch("src.inference.torch.cuda.is_available", return_value=False):
            with patch("src.inference.torch.backends", SimpleNamespace(mps=None)):
                self.assertEqual(resolve_device("auto"), "cpu")
                self.assertEqual(resolve_device(None), "cpu")
                self.assertEqual(resolve_device("cpu"), "cpu")
                with self.assertRaises(RuntimeError):
                    resolve_device("cuda")
                with self.assertRaises(RuntimeError):
                    resolve_device("0")

        with patch("src.inference.torch.cuda.is_available", return_value=True):
            self.assertEqual(resolve_device("auto"), "cuda")
            self.assertEqual(resolve_device("cuda:0"), "cuda:0")

    def test_validate_and_load_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_img = root / "sample.jpg"
            arr = np.zeros((64, 64, 3), dtype=np.uint8)
            arr[:, :, 1] = 180
            self.assertTrue(cv2.imwrite(str(valid_img), arr))

            self.assertEqual(validate_image_file(valid_img), valid_img.resolve())
            loaded = load_image(valid_img)
            self.assertEqual(loaded.shape, (64, 64, 3))

            bad_ext = root / "notes.txt"
            bad_ext.write_text("hello", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_image_file(bad_ext)

            empty_img = root / "empty.png"
            empty_img.write_bytes(b"")
            with self.assertRaises(ValueError):
                validate_image_file(empty_img)

            corrupt_img = root / "corrupt.jpg"
            corrupt_img.write_bytes(b"not-valid-jpeg-bytes")
            with self.assertRaises(ValueError):
                load_image(corrupt_img)

            with self.assertRaises(FileNotFoundError):
                validate_image_file(root / "missing.jpg")

            with self.assertRaises(ValueError):
                validate_image_file(root)

    def test_collect_image_paths_from_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b.PNG").write_bytes(b"x")
            (root / "a.jpg").write_bytes(b"x")
            (root / "ignore.txt").write_text("x", encoding="utf-8")
            (root / "subdir").mkdir()

            collected = collect_image_paths(root)
            self.assertEqual([p.name for p in collected], ["a.jpg", "b.PNG"])

    def test_save_annotated_image_creates_nested_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "nested" / "dir" / "annotated.png"
            img = np.full((32, 48, 3), 128, dtype=np.uint8)
            saved = save_annotated_image(img, out_file)
            self.assertTrue(saved.is_file())
            reloaded = cv2.imread(str(saved))
            self.assertIsNotNone(reloaded)
            self.assertEqual(reloaded.shape, (32, 48, 3))

            with self.assertRaises(ValueError):
                save_annotated_image(np.array([], dtype=np.uint8), out_file)


class TestPredictionProcessingAndConfig(unittest.TestCase):
    def test_data_yaml_class_mapping_preserved(self) -> None:
        data_yaml_path = REPO_ROOT / "config" / "data.yaml"
        with data_yaml_path.open("r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        self.assertEqual(cfg["nc"], 21)
        self.assertEqual(len(cfg["names"]), 21)
        self.assertEqual(cfg["names"], EXPECTED_CLASS_NAMES)

    def test_extract_detections_sorts_and_maps_labels(self) -> None:
        boxes = [
            _make_mock_box(5, 0.62, (10, 20, 100, 200)),
            _make_mock_box(12, 0.91, (50, 60, 180, 240)),
        ]
        fake_result = SimpleNamespace(boxes=boxes, names={5: "Gir", 12: "Murrah"})

        detections = extract_detections(fake_result)
        self.assertEqual(len(detections), 2)
        self.assertEqual(detections[0].class_id, 12)
        self.assertEqual(detections[0].class_name, "Murrah")
        self.assertAlmostEqual(detections[0].confidence, 0.91, places=5)
        self.assertEqual(detections[1].class_name, "Gir")
        self.assertIn("Murrah (0.91)", format_detections_summary(detections))

    def test_extract_detections_empty_boxes(self) -> None:
        self.assertEqual(extract_detections(SimpleNamespace(boxes=None)), [])
        self.assertEqual(extract_detections(SimpleNamespace(boxes=[])), [])
        self.assertEqual(format_detections_summary([]), "no detections")

    def test_predict_frame_invokes_model_with_config(self) -> None:
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        annotated = np.ones((100, 120, 3), dtype=np.uint8) * 255
        mock_result = MagicMock()
        mock_result.boxes = [_make_mock_box(3, 0.85, (1, 2, 50, 80))]
        mock_result.plot.return_value = annotated

        mock_model = MagicMock()
        mock_model.names = {i: name for i, name in enumerate(EXPECTED_CLASS_NAMES)}
        mock_model.predict.return_value = [mock_result]

        with patch("src.inference.torch.cuda.is_available", return_value=False):
            output = predict_frame(
                model=mock_model,
                frame=frame,
                conf=0.4,
                device="cpu",
                imgsz=640,
                source_name="sample.jpg",
            )

        mock_model.predict.assert_called_once()
        _, kwargs = mock_model.predict.call_args
        self.assertEqual(kwargs["conf"], 0.4)
        self.assertEqual(kwargs["device"], "cpu")
        self.assertEqual(kwargs["imgsz"], 640)
        self.assertFalse(kwargs["verbose"])
        self.assertEqual(len(output.detections), 1)
        self.assertEqual(output.detections[0].class_name, "Deoni")
        self.assertTrue(np.array_equal(output.annotated_image, annotated))

    def test_predict_frame_rejects_invalid_frame(self) -> None:
        mock_model = MagicMock()
        with self.assertRaises(ValueError):
            predict_frame(mock_model, None)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            predict_frame(mock_model, np.zeros((0, 0, 3), dtype=np.uint8))


class TestRealModelIntegration(unittest.TestCase):
    @unittest.skipUnless(_has_local_weights(), "Trained weights best.pt not found locally")
    def test_cpu_inference_on_sample_image(self) -> None:
        model, weights_path = load_model()
        self.assertTrue(weights_path.is_file())

        model_names = [model.names[i] for i in range(len(model.names))]
        self.assertEqual(model_names, EXPECTED_CLASS_NAMES)

        sample_images = collect_image_paths(REPO_ROOT / "examples" / "input")
        self.assertGreater(len(sample_images), 0, "Expected sample images in examples/input")

        sample_path = sample_images[0]
        frame = load_image(sample_path)
        result = predict_frame(
            model=model,
            frame=frame,
            conf=0.25,
            device="cpu",
            imgsz=640,
            source_name=str(sample_path),
        )
        self.assertEqual(result.annotated_image.shape, frame.shape)
        self.assertGreater(result.inference_ms, 0.0)
        for det in result.detections:
            self.assertIn(det.class_name, EXPECTED_CLASS_NAMES)
            self.assertGreaterEqual(det.confidence, 0.25)
            self.assertLessEqual(det.confidence, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            out_path = save_annotated_image(result.annotated_image, Path(tmp) / sample_path.name)
            self.assertTrue(out_path.is_file())


if __name__ == "__main__":
    unittest.main()
