from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import soundfile as sf

from app.services.biometric_store import BiometricStore
from app.services.registration_service import SpeakerRegistrationService
from app.services.speaker_embedding_service import AudioValidationError, SpeakerEmbeddingService


def wav_bytes(seconds: float = 3.0, amplitude: float = 0.2) -> bytes:
    import io

    sr = 16000
    time = np.arange(int(sr * seconds), dtype=np.float32) / sr
    stream = io.BytesIO()
    sf.write(stream, amplitude * np.sin(2 * np.pi * 220 * time), sr, format="WAV")
    return stream.getvalue()


class SpeakerRegistrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "profiles.sqlite3"
        self.store = BiometricStore(self.db, encryption_key=b"K" * 32)

    def test_multiple_samples_are_encrypted_and_deletable(self) -> None:
        extractor = Mock()
        extractor.MODEL_SOURCE = "test-ecapa"
        extractor.extract_embedding.side_effect = [np.array([1.0, 0.2]), np.array([0.8, 0.6])]
        service = SpeakerRegistrationService(self.store, extractor)
        profile = service.register("Sample Person", [("one.wav", b"one"), ("two.wav", b"two")])

        self.assertTrue(profile["profile_id"].startswith("spk_"))
        self.assertEqual(profile["sample_count"], 2)
        self.assertEqual(len(self.store.get_embeddings(profile["profile_id"])), 2)
        ciphertext = self.store.encrypted_payloads(profile["profile_id"])
        self.assertEqual(len(ciphertext), 2)
        self.assertTrue(all(b"one" not in item and b"two" not in item for item in ciphertext))
        self.assertTrue(self.store.delete_profile(profile["profile_id"]))
        self.assertEqual(self.store.list_profiles(), [])
        self.assertEqual(self.store.encrypted_payloads(profile["profile_id"]), [])

    def test_requires_multiple_samples(self) -> None:
        service = SpeakerRegistrationService(self.store, Mock())
        with self.assertRaises(ValueError):
            service.register("Person", [("one.wav", b"one")])

    def test_invalid_unsupported_and_oversized_audio_are_rejected(self) -> None:
        with self.assertRaises(AudioValidationError):
            SpeakerEmbeddingService.prepare_audio(b"not audio", "broken.wav")
        with self.assertRaises(AudioValidationError):
            SpeakerEmbeddingService.prepare_audio(b"payload", "recording.txt")
        with self.assertRaises(AudioValidationError):
            SpeakerEmbeddingService.prepare_audio(b"x" * (20 * 1024 * 1024 + 1), "large.wav")

    def test_audio_duration_and_quality_validation(self) -> None:
        with self.assertRaises(AudioValidationError):
            SpeakerEmbeddingService.prepare_audio(wav_bytes(0.5), "short.wav")
        with self.assertRaises(AudioValidationError):
            SpeakerEmbeddingService.prepare_audio(wav_bytes(3.0, amplitude=0.0), "silent.wav")
        prepared = SpeakerEmbeddingService.prepare_audio(wav_bytes(), "valid.wav")
        self.assertEqual(prepared.sample_rate, 16000)
        self.assertAlmostEqual(prepared.duration_sec, 3.0, places=2)


if __name__ == "__main__":
    unittest.main()

