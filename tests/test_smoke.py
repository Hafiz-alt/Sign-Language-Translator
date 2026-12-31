"""Local API/model smoke tests. No webcam, training data or external service needed."""

import base64
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from camera import ISLModel

# Collection must be disabled for the test suite: never write webcam samples.
os.environ["ISL_COLLECTION_MODE"] = "0"
from app import app, model


class ModelTests(unittest.TestCase):
    def test_bundled_model_has_expected_input_and_output(self):
        self.assertEqual(model.backend, "onnx")
        self.assertEqual(set(model.labels.values()), {*"abcdefghijklmnopqrstuvwxyz", "no_sign"})
        self.assertEqual(model.model.get_inputs()[0].shape[1:], [3, 224, 224])
        self.assertEqual(model.model.get_outputs()[0].shape[-1], len(model.labels))

    def test_confidence_gate(self):
        # Controlled probabilities isolate decision logic from recognition accuracy.
        detector = ISLModel.__new__(ISLModel)
        detector.model = object()
        detector.labels = {"0": "a", "1": "b", "2": "no_sign"}
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        with patch("camera.MIN_CONFIDENCE", 0.70), patch("camera.MIN_MARGIN", 0.15):
            for scores, expected in [
                ([0.90, 0.06, 0.04], "accepted"),
                ([0.49, 0.48, 0.03], "uncertain"),
                ([0.03, 0.02, 0.95], "no_sign"),
            ]:
                with self.subTest(scores=scores), patch.object(
                    detector, "_predict_probabilities", return_value=np.array(scores)
                ):
                    result = detector.predict_details(image)
                    self.assertEqual(result["status"], expected)
                    self.assertEqual(result["accepted"], expected == "accepted")
                    self.assertEqual(result["label"], "a" if expected == "accepted" else "")

    def test_margin_gate_independently(self):
        detector = ISLModel.__new__(ISLModel)
        detector.model = object()
        detector.labels = {"0": "a", "1": "b"}
        with patch("camera.MIN_CONFIDENCE", 0.50), patch("camera.MIN_MARGIN", 0.15), patch.object(
            detector, "_predict_probabilities", return_value=np.array([0.55, 0.45])
        ):
            result = detector.predict_details(np.zeros((224, 224, 3), dtype=np.uint8))
            self.assertEqual(result["status"], "uncertain")
            self.assertFalse(result["accepted"])


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_homepage_and_stylesheet(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"ISL Alphabet Recognizer", response.data)
        self.assertIn(b"Live Fingerspelling", response.data)
        with self.client.get("/static/style.css") as stylesheet:
            self.assertEqual(stylesheet.status_code, 200)
            self.assertTrue(stylesheet.content_type.startswith("text/css"))

    def test_missing_image_is_rejected(self):
        response = self.client.post("/predict_frame", json={})
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.get_json())

    def test_collection_disabled(self):
        self.assertEqual(self.client.post("/collect_sample", json={}).status_code, 403)

    def test_real_model_rejects_uniform_frames(self):
        # Synthetic blank inputs exercise real preprocessing + ONNX inference.
        # This is a regression smoke check, not a sign-recognition accuracy test.
        for shade in (0, 128, 255):
            with self.subTest(shade=shade):
                success, encoded = cv2.imencode(
                    ".jpg", np.full((224, 224, 3), shade, dtype=np.uint8)
                )
                self.assertTrue(success)
                image = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
                response = self.client.post("/predict_frame", json={"image": image})
                self.assertEqual(response.status_code, 200)
                data = response.get_json()
                self.assertEqual(set(data), {"label", "candidate", "confidence", "margin", "accepted", "status"})
                self.assertIn(data["status"], {"no_sign", "uncertain"})
                self.assertFalse(data["accepted"])
                self.assertEqual(data["label"], "")
                self.assertTrue(0 <= data["confidence"] <= 100)
                self.assertTrue(0 <= data["margin"] <= 100)


if __name__ == "__main__":
    unittest.main()
