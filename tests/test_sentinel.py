"""Run with python -m unittest discover -s tests. No weights or dataset required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

import app
from inference_api import analyze_video, get_transforms, predict_faces_in_frame, verdict
from splits import save_manifest, source_id, training_sets, validation_set


class TestServer(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.weights = Path(folder.name) / "checkpoint.pth"
        self.enter_patch(patch.object(app, "WEIGHTS", self.weights))

    def enter_patch(self, change):
        result = change.start()
        self.addCleanup(change.stop)
        return result

    def test_missing_checkpoint(self):
        with TestClient(app.app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertFalse(client.get("/api/status").json()["model_loaded"])
            self.assertEqual(client.post("/api/analyze", files={"file": ("file.png", b"x")}).status_code, 503)

    def test_corrupt_checkpoint(self):
        self.weights.write_bytes(b"invalid")
        with self.assertLogs("uvicorn.error", level="ERROR"), TestClient(app.app) as client:
            self.assertFalse(client.get("/api/status").json()["model_loaded"])

    def ready(self):
        self.weights.touch()
        self.model = self.enter_patch(patch.object(app, "load_model_for_api")).return_value
        detector = self.enter_patch(patch.object(app, "MTCNN")).return_value
        detector.detect.return_value = None, None
        return TestClient(app.app)

    def test_validation(self):
        with self.ready() as client:
            for name, data, code in [("doc.txt", b"file", 400), ("empty.jpg", b"", 422),
                                    ("broken.jpg", b"bad", 422)]:
                response = client.post("/api/analyze", files={"file": (name, data)})
                self.assertEqual(response.status_code, code)
            with patch.object(app, "MAX_UPLOAD", 1):
                self.assertEqual(client.post("/api/analyze", files={"file": ("big.jpg", b"xx")}).status_code, 413)
            with app.scan_lock:
                self.assertEqual(client.post("/api/analyze", files={"file": ("busy.jpg", b"x")}).status_code, 409)

    def test_no_face_image(self):
        data = cv2.imencode(".png", np.zeros((60, 60, 3), np.uint8))[1].tobytes()
        with self.ready() as client:
            result = client.post("/api/analyze", files={"file": ("image.PNG", data)}).json()
            self.assertIsNone(result["overall_fake_probability"])
            self.assertEqual(result["overall_label"], "INCONCLUSIVE")
            self.model.assert_not_called()

    def test_temporary_file_removed_on_failure(self):
        paths = []

        def fail(path, *args):
            paths.append(Path(path))
            raise RuntimeError("internal detail")

        with self.ready() as client, patch.object(app, "analyze_file", fail), self.assertLogs("uvicorn.error"):
            response = client.post("/api/analyze", files={"file": ("x.jpg", b"x")})
            self.assertEqual(response.status_code, 500)
            self.assertNotIn("internal detail", response.text)
            self.assertFalse(paths[0].exists())
            self.assertFalse(app.scan_lock.locked())


class TestDetection(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(verdict([0.49])["overall_label"], "REAL")
        self.assertEqual(verdict([0.1, 0.9])["overall_label"], "FAKE")

    def test_filter_and_crop(self):
        detector, model = Mock(), Mock()
        detector.detect.return_value = [[0, 0, 60, 60], [-5, -5, 75, 75]], [0.2, 0.99]
        model.return_value = torch.tensor([[2.]])
        faces = predict_faces_in_frame(np.zeros((60, 60, 3), np.uint8), detector,
                                       model, get_transforms(), "cpu")
        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0]["bbox"], [0, 0, 60, 60])
        self.assertEqual(faces[0]["label"], "FAKE")
        self.assertEqual(tuple(model.call_args.args[0].shape), (1, 3, 300, 300))

    def test_no_face_video_spans_full_clip(self):
        detector, model = Mock(), Mock()
        detector.detect.return_value = None, None
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "test.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
            for i in range(17):
                writer.write(np.full((64, 64, 3), i, np.uint8))
            writer.release()
            result = analyze_video(path, model, "cpu", detector, None, max_frames=4)
        self.assertEqual(result["overall_label"], "INCONCLUSIVE")
        self.assertIsNone(result["overall_fake_probability"])
        self.assertEqual([frame["frame_idx"] for frame in result["frames"]], [0, 5, 10, 16])
        self.assertEqual(len(result["preview_frames"]), 4)
        self.assertIsNone(result["peak_sample"])
        self.assertIsNone(result["coverage_warning"])
        model.assert_not_called()


    @patch("inference_api._draw_faces", side_effect=lambda frame, faces: frame)
    @patch("inference_api.predict_faces_in_frame")
    @patch("inference_api.cv2.VideoCapture")
    def test_sparse_video_timeline(self, capture, predict, draw):
        cap = capture.return_value
        cap.get.side_effect = [10, 25]
        cap.read.return_value = True, np.zeros((60, 60, 3), np.uint8)
        predict.side_effect = [[]] * 8 + [[{"fake_probability": 0.1}, {"fake_probability": 0.7}],
                                         [{"fake_probability": 0.65}]]
        result = analyze_video("test.mp4", None, None, None, None)
        self.assertIsNone(result["frames"][0]["mean_score"])
        self.assertAlmostEqual(result["frames"][8]["mean_score"], 0.4)
        self.assertAlmostEqual(result["overall_fake_probability"], 1.45 / 3)
        self.assertEqual(result["peak_sample"], 9)
        self.assertEqual(result["frames_with_faces"], 2)
        self.assertTrue(result["coverage_warning"])
        cap.release.assert_called_once()


class TestSplit(unittest.TestCase):
    def test_group_names(self):
        self.assertEqual(source_id("a_b_f9_face1.jpg"), source_id("a_b_frame_13.jpg"))
        with self.assertRaises(ValueError):
            source_id("anonymous.jpg")

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for label in ["real", "fake"]:
                (root / label).mkdir()
                for video in range(12):
                    for frame in range(2):
                        (root / label / f"{label}_{video}_f{frame}_face0.jpg").touch()
            train, val, manifest = training_sets(root, 0.3)
            groups = {source_id(train.dataset.filepaths[i]) for i in train.indices}
            self.assertTrue(groups.isdisjoint(manifest["validation_sources"]))
            self.assertTrue(train.dataset.is_train)
            self.assertFalse(val.dataset.is_train)
            weights = root / "weights.pth"
            weights.write_bytes(b"checkpoint")
            with self.assertRaisesRegex(ValueError, "manifest"):
                validation_set(root, weights)
            save_manifest(weights, manifest)
            self.assertEqual(validation_set(root, weights).indices, val.indices)
            weights.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "Checkpoint"):
                validation_set(root, weights)
            weights.write_bytes(b"checkpoint")
            (root / "fake" / "new_f3_face0.jpg").touch()
            with self.assertRaisesRegex(ValueError, "filenames"):
                validation_set(root, weights)
