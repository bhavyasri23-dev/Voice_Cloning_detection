"""Read-only access to saved evaluation artifacts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import METRICS_FILE


class MetricsService:
    def __init__(self, report_path: Path = METRICS_FILE) -> None:
        self.report_path = Path(report_path)

    def load(self) -> dict[str, Any]:
        if not self.report_path.is_file():
            raise FileNotFoundError(f"Evaluation report not found: {self.report_path}")
        try:
            report = json.loads(self.report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid evaluation report JSON: {exc}") from exc
        if not isinstance(report.get("models"), dict):
            raise ValueError("Evaluation report does not contain a models mapping.")
        return report

    def relative_source(self) -> str:
        from app.config import PROJECT_ROOT

        try:
            return self.report_path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return str(self.report_path)
