"""Explain detection risk without treating speech classification as identity proof."""
from __future__ import annotations

from typing import Any


class SecurityAnalysisService:
    """Translate the actual detector verdict into cautious guidance and a risk tier."""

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

    def assess(self, prediction: dict[str, Any]) -> dict[str, str]:
        verdict = str(prediction.get("verdict", "UNCERTAIN")).upper()
        return {"verdict": verdict, **self._ASSESSMENTS.get(verdict, self._ASSESSMENTS["UNCERTAIN"])}

    @staticmethod
    def describe_action(action: str) -> str:
        return f"Simulation only: {action} selected. No call, account, or security control was changed."
