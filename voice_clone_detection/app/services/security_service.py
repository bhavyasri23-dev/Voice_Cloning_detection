"""Explain detection risk without treating speech classification as identity proof."""
from __future__ import annotations

from typing import Any


class SecurityAnalysisService:
    """Translate independent detector evidence into cautious security guidance."""

    _ASSESSMENTS = {
        "FAKE": {
            "risk": "HIGH",
            "reason": "The existing detector classified this recording as synthetic or cloned speech.",
            "recommendation": "Pause sensitive requests and verify the speaker through a separate trusted channel.",
            "action": "Request secondary verification; hold the request until verified.",
        },
        "REAL": {
            "risk": "LOWER SIGNAL RISK",
            "reason": "The existing detector classified this recording as genuine speech.",
            "recommendation": "A REAL result does not authenticate the speaker. Continue normal identity checks for sensitive requests.",
            "action": "Proceed only after standard identity and transaction checks.",
        },
        "UNCERTAIN": {
            "risk": "UNRESOLVED",
            "reason": "The detector did not provide enough evidence for a reliable class.",
            "recommendation": "Do not use this result as identity verification; request an independent confirmation.",
            "action": "Hold sensitive activity until identity is verified independently.",
        },
    }

    _COMBINED_ASSESSMENTS = {
        "LIKELY_GENUINE_REGISTERED_SPEAKER": {
            "risk": "LOWER SIGNAL RISK",
            "reason": "The identity analysis matched the selected profile and the spoof detector returned REAL. Neither result guarantees identity or absence of cloning.",
            "recommendation": "For sensitive requests, confirm through a separate trusted channel.",
            "action": "Continue only after standard identity and transaction checks.",
        },
        "POSSIBLE_CLONED_VOICE_IMPERSONATION": {
            "risk": "HIGH",
            "reason": "The identity analysis matched the selected profile while the spoof detector returned FAKE, so a cloned voice impersonation is possible.",
            "recommendation": "Pause sensitive requests and verify through a separate trusted channel.",
            "action": "Hold the request and ask for secondary verification.",
        },
        "IDENTITY_NOT_VERIFIED_OTHER_SPEAKER_POSSIBLE": {
            "risk": "IDENTITY UNVERIFIED",
            "reason": "The identity analysis did not match the selected profile, while the spoof detector returned REAL. The speaker may be another genuine person.",
            "recommendation": "Verify the claimed identity independently; a mismatch alone is not evidence of AI-generated speech.",
            "action": "Do not authenticate this speaker from the voice result alone.",
        },
        "POSSIBLE_SYNTHETIC_IMPERSONATION": {
            "risk": "HIGH",
            "reason": "The identity analysis did not match the selected profile and the spoof detector returned FAKE, indicating possible synthetic impersonation.",
            "recommendation": "Pause sensitive requests and verify through a separate trusted channel.",
            "action": "Hold the request and ask for secondary verification.",
        },
        "INSUFFICIENT_EVIDENCE": {
            "risk": "UNRESOLVED",
            "reason": "At least one analysis is missing or uncertain, so the system cannot make a combined security decision.",
            "recommendation": "Treat the identity as unverified and request an independent confirmation.",
            "action": "Hold sensitive activity until independent verification is complete.",
        },
    }

    def assess(self, prediction: dict[str, Any]) -> dict[str, str]:
        verdict = str(prediction.get("verdict", "UNCERTAIN")).upper()
        return {"verdict": verdict, **self._ASSESSMENTS.get(verdict, self._ASSESSMENTS["UNCERTAIN"])}

    def assess_combined(self, analysis: dict[str, Any]) -> dict[str, str]:
        decision = str(analysis.get("security_decision", "INSUFFICIENT_EVIDENCE")).upper()
        return {"security_decision": decision, **self._COMBINED_ASSESSMENTS.get(decision, self._COMBINED_ASSESSMENTS["INSUFFICIENT_EVIDENCE"])}

    @staticmethod
    def describe_action(action: str) -> str:
        return f"Simulation only: {action} selected. No call, account, or security control was changed."
