import io
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import app, diagnostics
from reliability import explain_verdict


class ScanTests(unittest.TestCase):
    def test_region_only_skips_jpeg(self):
        with patch("app.margin", return_value=0), patch("app.compare_jpeg") as jpeg:
            result = diagnostics(Image.new("RGB", (256, 256)), include_jpeg=False)
            self.assertEqual(result["regions"], [0.5] * 4)
            self.assertNotIn("check", result)
            self.assertEqual(result["regionBoxes"], [
                (0, 0, 154, 154), (102, 0, 256, 154),
                (0, 102, 154, 256), (102, 102, 256, 256),
            ])
            jpeg.assert_not_called()

    def test_failed_inference_does_not_return_a_verdict(self):
        buf = io.BytesIO()
        Image.new("RGB", (256, 256)).save(buf, "PNG")
        with patch("forensic.load") as load, TestClient(app) as client:
            load.return_value.run.return_value = [np.array([np.nan])]
            with patch("scorer.worker", None):
                response = client.post(
                    "/api/scan",
                    content=buf.getvalue(),
                    headers={"Content-Type": "application/octet-stream"},
                )
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("verdict", response.json())

    def test_explanation_uses_decision_path(self):
        result = {
            "verdict": "Low AI signal",
            "models": {"Detectra": 0.1, "Guard Small": 0.6},
        }
        self.assertIn("Detectra", explain_verdict(result))
        result.update(original=0.45, check=0.2)
        self.assertIn("JPEG", explain_verdict(result))
        result.update(verdict="Inconclusive", reason="Thumbnail")
        self.assertEqual(explain_verdict(result), "Thumbnail")
