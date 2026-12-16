"""Tests for CLI entrypoints src.run_inference and src.run_live_camera."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src import run_inference, run_live_camera


class TestRunInferenceCLI(unittest.TestCase):
    def test_main_returns_nonzero_when_weights_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "cow.jpg"
            cv2.imwrite(str(img_path), np.zeros((32, 32, 3), dtype=np.uint8))

            exit_code = run_inference.main(
                ["--source", str(img_path), "--weights", str(Path(tmp) / "missing.pt")]
            )
            self.assertEqual(exit_code, 1)

    def test_process_images_batch_with_mocked_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "best.pt"
            weights.write_bytes(b"weights")

            in_dir = root / "in"
            in_dir.mkdir()
            valid_img = in_dir / "sample.jpg"
            cv2.imwrite(str(valid_img), np.zeros((48, 48, 3), dtype=np.uint8))
            corrupt_img = in_dir / "broken.png"
            corrupt_img.write_bytes(b"corrupt")

            out_dir = root / "nested" / "out"

            fake_box = SimpleNamespace(
                cls=np.array([5], dtype=np.float32),
                conf=np.array([0.88], dtype=np.float32),
                xyxy=np.array([[2.0, 3.0, 40.0, 44.0]], dtype=np.float32),
            )
            fake_result = MagicMock()
            fake_result.boxes = [fake_box]
            fake_result.plot.return_value = np.full((48, 48, 3), 200, dtype=np.uint8)

            fake_model = MagicMock()
            fake_model.names = {5: "Gir"}
            fake_model.predict.return_value = [fake_result]

            results, failures = run_inference.process_images(
                source=in_dir,
                output_dir=out_dir,
                weights=weights,
                conf=0.3,
                device="cpu",
                save_outputs=True,
                model_factory=lambda _: fake_model,
            )

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].detections[0].class_name, "Gir")
            self.assertEqual(len(failures), 1)
            self.assertEqual(failures[0][0].name, "broken.png")
            self.assertTrue((out_dir / "sample.jpg").is_file())

    def test_no_save_skips_creating_output_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "best.pt"
            weights.write_bytes(b"weights")
            img_path = root / "cow.jpg"
            cv2.imwrite(str(img_path), np.zeros((32, 32, 3), dtype=np.uint8))
            out_dir = root / "unused_output"

            fake_result = MagicMock()
            fake_result.boxes = []
            fake_result.plot.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
            fake_model = MagicMock()
            fake_model.names = {}
            fake_model.predict.return_value = [fake_result]

            results, failures = run_inference.process_images(
                source=img_path,
                output_dir=out_dir,
                weights=weights,
                device="cpu",
                save_outputs=False,
                model_factory=lambda _: fake_model,
            )

            self.assertEqual(len(results), 1)
            self.assertEqual(failures, [])
            self.assertFalse(out_dir.exists())

    def test_main_rejects_invalid_cli_args_and_corrupt_single_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corrupt_weights = root / "bad_weights.pt"
            corrupt_weights.write_bytes(b"weights")
            valid_img = root / "ok.jpg"
            cv2.imwrite(str(valid_img), np.zeros((32, 32, 3), dtype=np.uint8))
            corrupt = root / "bad.jpg"
            corrupt.write_bytes(b"not-an-image")

            self.assertEqual(
                run_inference.main(["--source", str(corrupt), "--weights", str(corrupt_weights), "--conf", "1.5"]),
                1,
            )
            self.assertEqual(
                run_inference.main(["--source", str(corrupt), "--weights", str(corrupt_weights), "--imgsz", "0"]),
                1,
            )
            self.assertEqual(
                run_inference.main(["--source", str(corrupt), "--weights", str(corrupt_weights), "--device", "cpu"]),
                1,
            )
            self.assertEqual(
                run_inference.main(["--source", str(valid_img), "--weights", str(corrupt_weights), "--device", "cpu"]),
                1,
            )

    def test_parse_args_accepts_all_flags(self) -> None:
        args = run_inference.parse_args(
            [
                "--source",
                "custom_in",
                "--output",
                "custom_out",
                "--weights",
                "custom.pt",
                "--conf",
                "0.42",
                "--device",
                "cpu",
                "--imgsz",
                "320",
                "--no-save",
            ]
        )
        self.assertEqual(args.source, "custom_in")
        self.assertEqual(args.output, "custom_out")
        self.assertEqual(args.weights, "custom.pt")
        self.assertAlmostEqual(args.conf, 0.42)
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.imgsz, 320)
        self.assertTrue(args.no_save)


class TestRunLiveCameraCLI(unittest.TestCase):
    def test_camera_open_failure_releases_and_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "best.pt"
            weights.write_bytes(b"weights")

            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = False

            with self.assertRaises(RuntimeError) as ctx:
                run_live_camera.run_camera(
                    camera_index=0,
                    weights=weights,
                    device="cpu",
                    display=False,
                    model_factory=lambda _: MagicMock(),
                    capture_factory=lambda _: fake_cap,
                )

            self.assertIn("Unable to open camera", str(ctx.exception))
            fake_cap.release.assert_called_once()

    def test_camera_loop_releases_resources_on_normal_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "best.pt"
            weights.write_bytes(b"weights")

            frame = np.zeros((40, 40, 3), dtype=np.uint8)
            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = True
            fake_cap.read.return_value = (True, frame)

            fake_result = MagicMock()
            fake_result.boxes = []
            fake_result.plot.return_value = frame
            fake_model = MagicMock()
            fake_model.names = {}
            fake_model.predict.return_value = [fake_result]

            with (
                patch("src.run_live_camera.cv2.imshow") as mock_imshow,
                patch("src.run_live_camera.cv2.waitKey", return_value=ord("q")),
                patch("src.run_live_camera.cv2.destroyAllWindows") as mock_destroy,
            ):
                processed = run_live_camera.run_camera(
                    camera_index=0,
                    weights=weights,
                    device="cpu",
                    display=True,
                    model_factory=lambda _: fake_model,
                    capture_factory=lambda _: fake_cap,
                )

            self.assertEqual(processed, 1)
            mock_imshow.assert_called_once()
            fake_cap.release.assert_called_once()
            mock_destroy.assert_called_once()

    def test_camera_loop_releases_resources_on_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "best.pt"
            weights.write_bytes(b"weights")

            frame = np.zeros((40, 40, 3), dtype=np.uint8)
            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = True
            fake_cap.read.return_value = (True, frame)

            failing_model = MagicMock()
            failing_model.predict.side_effect = RuntimeError("inference boom")

            with (
                patch("src.run_live_camera.cv2.destroyAllWindows") as mock_destroy,
                self.assertRaises(RuntimeError),
            ):
                run_live_camera.run_camera(
                    camera_index=0,
                    weights=weights,
                    device="cpu",
                    display=True,
                    model_factory=lambda _: failing_model,
                    capture_factory=lambda _: fake_cap,
                )

            fake_cap.release.assert_called_once()
            mock_destroy.assert_called_once()

    def test_main_missing_weights_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"CATTLE_BREED_MODEL_PATH": ""}, clear=False):
                code = run_live_camera.main(["--weights", str(Path(tmp) / "missing.pt"), "--no-display"])
            self.assertEqual(code, 1)

    def test_no_display_mode_respects_max_frames_without_gui(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "best.pt"
            weights.write_bytes(b"weights")

            frame = np.zeros((40, 40, 3), dtype=np.uint8)
            fake_cap = MagicMock()
            fake_cap.isOpened.return_value = True
            fake_cap.read.return_value = (True, frame)

            fake_result = MagicMock()
            fake_result.boxes = []
            fake_result.plot.return_value = frame
            fake_model = MagicMock()
            fake_model.names = {}
            fake_model.predict.return_value = [fake_result]

            with (
                patch("src.run_live_camera.cv2.imshow") as mock_imshow,
                patch("src.run_live_camera.cv2.destroyAllWindows") as mock_destroy,
            ):
                processed = run_live_camera.run_camera(
                    camera_index=0,
                    weights=weights,
                    device="cpu",
                    max_frames=2,
                    display=False,
                    model_factory=lambda _: fake_model,
                    capture_factory=lambda _: fake_cap,
                )

            self.assertEqual(processed, 2)
            mock_imshow.assert_not_called()
            mock_destroy.assert_not_called()
            fake_cap.release.assert_called_once()

    def test_invalid_camera_and_max_frames_return_nonzero(self) -> None:
        self.assertEqual(run_live_camera.main(["--camera", "-1", "--no-display"]), 1)
        self.assertEqual(run_live_camera.main(["--max-frames", "0", "--no-display"]), 1)

    def test_live_camera_parse_args(self) -> None:
        args = run_live_camera.parse_args(
            ["--camera-index", "1", "--conf", "0.5", "--device", "cpu", "--max-frames", "3", "--no-display"]
        )
        self.assertEqual(args.camera_index, 1)
        self.assertAlmostEqual(args.conf, 0.5)
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.max_frames, 3)
        self.assertTrue(args.no_display)


if __name__ == "__main__":
    unittest.main()
