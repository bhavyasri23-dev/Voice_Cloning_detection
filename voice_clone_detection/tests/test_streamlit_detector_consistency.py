from __future__ import annotations

import unittest
from pathlib import Path

from app.services.detection_service import DetectionService
from src.model_hub import Detector


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLES = (
    ("genuine", PROJECT_ROOT / "data" / "raw" / "small_dataset" / "real" / "LA_T_1160090.flac"),
    ("ai_generated", PROJECT_ROOT / "data" / "raw" / "small_dataset" / "fake" / "LA_T_1032079.flac"),
)


class StreamlitDetectorConsistencyTests(unittest.TestCase):
    def test_streamlit_adapter_preserves_direct_detector_outputs(self) -> None:
        for label, path in SAMPLES:
            self.assertTrue(path.is_file(), f"Test audio is missing: {path}")
        detector = Detector()
        service = DetectionService(detector_provider=lambda: detector)
        for label, path in SAMPLES:
            with self.subTest(label=label):
                direct = detector.predict(path)
                through_streamlit = service.predict_bytes(path.read_bytes(), path.name)[0]
                self.assertEqual(through_streamlit["verdict"], direct["verdict"])
                self.assertEqual(through_streamlit["scores"], direct["scores"])
                self.assertEqual(through_streamlit["confidence"], direct["confidence"])
                self.assertEqual(through_streamlit["models_agree"], direct["models_agree"])
                self.assertEqual(through_streamlit["threshold"], direct["threshold"])
                self.assertEqual(through_streamlit["duration_sec"], direct["duration_sec"])
                self.assertEqual(through_streamlit["notes"], direct["notes"])
                self.assertEqual(set(direct["scores"]), {"random_forest", "svm", "cnn", "ensemble"})
                self.assertIn(direct["verdict"], {"REAL", "FAKE"})


if __name__ == "__main__":
    unittest.main()
