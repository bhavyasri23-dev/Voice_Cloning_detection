from __future__ import annotations

from typing import Any


class CombinedAnalysisService:
    """Combine independent speaker-identity and synthetic-speech detector outcomes."""

    _DECISIONS = {
        ("MATCH", "REAL"): (
            "LIKELY_GENUINE_REGISTERED_SPEAKER",
            "Identity evidence matched the registered profile and the spoof detector returned REAL. This is not proof of identity.",
        ),
        ("MATCH", "FAKE"): (
            "POSSIBLE_CLONED_VOICE_IMPERSONATION",
            "The identity analysis matched the profile while the spoof detector returned FAKE; a cloned voice may be impersonating the registered speaker.",
        ),
        ("MISMATCH", "REAL"): (
            "IDENTITY_NOT_VERIFIED_OTHER_SPEAKER_POSSIBLE",
            "The identity analysis did not match the selected profile and the spoof detector returned REAL. The voice may belong to another person; mismatch alone is not evidence of synthetic speech.",
        ),
        ("MISMATCH", "FAKE"): (
            "POSSIBLE_SYNTHETIC_IMPERSONATION",
            "The identity analysis did not match the selected profile and the spoof detector returned FAKE, indicating possible synthetic impersonation.",
        ),
    }

    def analyze(self, identity_result: dict[str, Any] | None, spoof_result: dict[str, Any] | None) -> dict[str, Any]:
        identity = self._normalise_identity(identity_result)
        spoof = self._normalise_spoof(spoof_result)
        result: dict[str, Any] = {
            "security_decision": "INSUFFICIENT_EVIDENCE",
            "summary": "Both identity and spoof analyses must provide usable evidence for a combined decision.",
            "identity_outcome": identity,
            "spoof_verdict": spoof,
            "identity_similarity_score": identity_result.get("similarity_score") if identity_result else None,
            "identity_score_type": identity_result.get("score_type") if identity_result else None,
            "spoof_scores": dict(spoof_result.get("scores", {})) if spoof_result and isinstance(spoof_result.get("scores"), dict) else {},
            "spoof_confidence": spoof_result.get("confidence") if spoof_result else None,
            "spoof_threshold": spoof_result.get("threshold") if spoof_result else None,
            "identity_threshold_validated": bool(identity_result.get("threshold_validated", False)) if identity_result else False,
        }
        if identity in {"MATCH", "MISMATCH"} and spoof in {"REAL", "FAKE"}:
            decision, summary = self._DECISIONS[(identity, spoof)]
            result["security_decision"] = decision
            result["summary"] = summary
        return result

    @staticmethod
    def _normalise_identity(identity_result: dict[str, Any] | None) -> str:
        if not isinstance(identity_result, dict):
            return "UNCERTAIN"
        value = str(identity_result.get("identity_outcome", "UNCERTAIN")).upper()
        return value if value in {"MATCH", "MISMATCH", "UNCERTAIN"} else "UNCERTAIN"

    @staticmethod
    def _normalise_spoof(spoof_result: dict[str, Any] | None) -> str:
        if not isinstance(spoof_result, dict):
            return "UNCERTAIN"
        value = str(spoof_result.get("verdict", "UNCERTAIN")).upper()
        return value if value in {"REAL", "FAKE", "UNCERTAIN"} else "UNCERTAIN"
