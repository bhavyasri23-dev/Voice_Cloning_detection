from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from app.services.biometric_store import BiometricStore
from app.services.registration_service import SpeakerRegistrationService
from app.services.speaker_embedding_service import SpeakerEmbeddingService
from app.services.speaker_verification_service import SpeakerVerificationService


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_AUDIO = PROJECT_ROOT / "data" / "raw" / "small_dataset" / "real" / "LA_T_1160090.flac"
OTHER_REAL_AUDIO = PROJECT_ROOT / "data" / "raw" / "small_dataset" / "real" / "LA_T_1161711.flac"
FAKE_AUDIO = PROJECT_ROOT / "data" / "raw" / "small_dataset" / "fake" / "LA_T_1032079.flac"


@unittest.skipUnless(os.environ.get("VOXGUARD_RUN_ECAPA_SMOKE") == "1", "set VOXGUARD_RUN_ECAPA_SMOKE=1 to load the pretrained model")
class EcapaAudioWorkflowSmokeTests(unittest.TestCase):
    def test_real_fake_embedding_registration_and_comparison_flow(self) -> None:
        for path in (REAL_AUDIO, OTHER_REAL_AUDIO, FAKE_AUDIO):
            self.assertTrue(path.is_file(), f"Audio sample is missing: {path}")
        model = SpeakerEmbeddingService()
        real_embedding = model.extract_embedding(REAL_AUDIO.read_bytes(), REAL_AUDIO.name)
        fake_embedding = model.extract_embedding(FAKE_AUDIO.read_bytes(), FAKE_AUDIO.name)
        self.assertEqual(real_embedding.shape, (192,))
        self.assertEqual(fake_embedding.shape, (192,))
        self.assertTrue(np.isfinite(real_embedding).all())
        self.assertTrue(np.isfinite(fake_embedding).all())

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source_audio, sample_rate = sf.read(REAL_AUDIO, dtype="float32", always_2d=True)
            gain_variant = temp / "same_content_gain_variant.wav"
            sf.write(gain_variant, source_audio * 0.8, sample_rate, format="WAV")
            db = temp / "speaker_profiles.sqlite3"
            store = BiometricStore(db, encryption_key=b"S" * 32)
            registration = SpeakerRegistrationService(store, model)
            profile = registration.register(
                "Smoke Test Speaker",
                [(REAL_AUDIO.name, REAL_AUDIO.read_bytes()), (gain_variant.name, gain_variant.read_bytes())],
            )
            self.assertEqual(profile["sample_count"], 2)
            self.assertEqual(len(store.get_embeddings(profile["profile_id"])), 2)
            self.assertEqual(len(store.encrypted_payloads(profile["profile_id"])), 2)
            self.assertNotIn(REAL_AUDIO.read_bytes(), db.read_bytes())

            verification = SpeakerVerificationService(store, model)
            same_recording = verification.verify(profile["profile_id"], REAL_AUDIO.read_bytes(), REAL_AUDIO.name)
            another_recording = verification.verify(profile["profile_id"], OTHER_REAL_AUDIO.read_bytes(), OTHER_REAL_AUDIO.name)
            self.assertEqual(same_recording["identity_outcome"], "UNCERTAIN")
            self.assertEqual(another_recording["identity_outcome"], "UNCERTAIN")
            self.assertTrue(-1.0 <= same_recording["similarity_score"] <= 1.0)
            self.assertTrue(-1.0 <= another_recording["similarity_score"] <= 1.0)
            self.assertTrue(store.delete_profile(profile["profile_id"]))
            self.assertEqual(store.list_profiles(), [])


if __name__ == "__main__":
    unittest.main()
