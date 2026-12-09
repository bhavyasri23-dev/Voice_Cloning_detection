from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from app.services.biometric_store import BiometricStore
from app.services.speaker_embedding_service import SpeakerEmbeddingService


class SpeakerRegistrationService:
    """Create speaker profiles from multiple temporary audio samples."""

    MIN_SAMPLES = 2

    def __init__(self, store: BiometricStore | None = None, embeddings: SpeakerEmbeddingService | None = None) -> None:
        self.store = store or BiometricStore()
        self.embedding_service = embeddings or SpeakerEmbeddingService()

    def register(self, display_name: str, samples: Sequence[tuple[str, bytes]]) -> dict[str, Any]:
        if len(samples) < self.MIN_SAMPLES:
            raise ValueError(f"Provide at least {self.MIN_SAMPLES} voice samples for registration.")
        vectors: list[np.ndarray] = []
        for filename, payload in samples:
            vectors.append(self.embedding_service.extract_embedding(payload, filename))
        return self.store.create_profile(
            display_name=display_name,
            embeddings=vectors,
            model_id=self.embedding_service.MODEL_SOURCE,
        )

    def list_profiles(self) -> list[dict[str, Any]]:
        return self.store.list_profiles()

    def delete_profile(self, profile_id: str) -> bool:
        return self.store.delete_profile(profile_id)
