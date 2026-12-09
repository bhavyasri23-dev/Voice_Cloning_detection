from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.services.biometric_store import BiometricStore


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
    def test_all_nine_pages_render_with_encryption_ready(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            env = {
                "VOXGUARD_BIOMETRIC_DB": str(Path(temp_dir) / "ui-history.sqlite3"),
                "VOXGUARD_EMBEDDING_KEY": BiometricStore.generate_key(),
            }
            with patch.dict(os.environ, env):
                app = AppTest.from_file(str(PROJECT_ROOT / "streamlit_app.py")).run(timeout=60)
                self.assertFalse(app.exception, str(app.exception))
                self.assertEqual(app.radio[0].options, EXPECTED_PAGES)
                for page in EXPECTED_PAGES:
                    with self.subTest(page=page):
                        app.radio[0].set_value(page).run(timeout=60)
                        self.assertFalse(app.exception, f"{page}: {app.exception}")



if __name__ == "__main__":
    unittest.main()



