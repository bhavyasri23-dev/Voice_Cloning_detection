from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_PAGES = [
    "Home",
    "Dashboard",
    "Original Voice Registration",
    "Voice Identity Verification",
    "AI Voice Detection",
    "Cybersecurity Analysis",
    "Detection History",
    "Model Performance",
    "About Project",
]


class StreamlitNavigationTests(unittest.TestCase):
    def test_all_nine_pages_render(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "ui-history.sqlite3"
            with patch.dict(os.environ, {"VOXGUARD_BIOMETRIC_DB": str(db_path)}):
                app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py")).run(timeout=60)
                self.assertFalse(app.exception, str(app.exception))
                self.assertEqual(app.radio[0].options, EXPECTED_PAGES)
                for page in EXPECTED_PAGES:
                    with self.subTest(page=page):
                        app.radio[0].set_value(page).run(timeout=60)
                        self.assertFalse(app.exception, f"{page}: {app.exception}")


if __name__ == "__main__":
    unittest.main()
