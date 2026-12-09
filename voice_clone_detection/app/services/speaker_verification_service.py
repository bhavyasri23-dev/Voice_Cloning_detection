from __future__ import annotations

from typing import Any

import numpy as np

from app.services.biometric_store import BiometricStore
from app.services.speaker_embedding_service import SpeakerEmbeddingService


class SpeakerVerificationService:
    """Compare an incoming embedding to an enrolled profile without asserting an unvalidated identity decision."""

    def __init__(self, store: BiometricStore | None = None, embeddings: SpeakerEmbeddingService | None = None) -> None:
        self.store = store or BiometricStore()
        self.embedding_service = embeddings or SpeakerEmbeddingService()

    def verify(self, profile_id: str, payload: bytes, filename: str) -> dict[str, Any]:
        profile = self.store.get_profile(profile_id)
        if profile is None:
            raise KeyError(f"Speaker profile '{profile_id}' was not found.")
        enrolled = self.store.get_embeddings(profile_id)
        if not enrolled:
            return self._uncertain(profile, None, [], "The selected profile has no usable enrollment embeddings.")

        incoming = self._unit_vector(self.embedding_service.extract_embedding(payload, filename))
        if profile["model_id"] != self.embedding_service.MODEL_SOURCE:
            return self._uncertain(profile, None, [], "The enrollment and verification model versions differ; their scores are not comparable.")
        if any(vector.size != incoming.size for vector in enrolled):
            return self._uncertain(profile, None, [], "The enrollment and incoming embedding dimensions differ.")

        scores = [float(np.dot(incoming, self._unit_vector(vector))) for vector in enrolled]
        mean_score = float(np.mean(scores))
        return self._uncertain(
            profile,
            mean_score,
            scores,
            "No speaker-verification threshold has been validated for this project. The similarity score is not a probability and cannot establish identity.",
        )

    @staticmethod
    def _unit_vector(value: np.ndarray) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError("The speaker model returned an invalid embedding.")
        norm = float(np.linalg.norm(vector))
        if norm <= 1e-12:
            raise ValueError("The speaker model returned a zero-magnitude embedding.")
        return vector / norm

    @staticmethod
    def _uncertain(profile: dict, score: float | None, per_sample: list[float], reason: str) -> dict[str, Any]:
        return {
            "profile_id": profile["profile_id"],
            "display_name": profile["display_name"],
            "identity_outcome": "UNCERTAIN",
            "similarity_score": score,
            "score_type": "cosine_similarity",
            "score_range": "-1 to 1; not a probability",
            "per_enrollment_scores": per_sample,
            "enrollment_sample_count": profile["sample_count"],
            "threshold_validated": False,
            "decision_reason": reason,
        }
