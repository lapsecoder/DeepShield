import os
import unittest
from unittest.mock import patch

from evaluation.evaluate_reliability import evaluate, partition, quantile
from reliability import annotate, calibrated, prediction_set


class ReliabilityTests(unittest.TestCase):
    def test_threshold_includes_ties_and_handles_small_samples(self):
        self.assertEqual(quantile([0.1] * 8), 1)
        self.assertEqual(quantile([0.1] * 8 + [0.4]), 0.4)
        self.assertEqual(prediction_set(0.5, 0.5), ["Human", "AI"])
        self.assertEqual(prediction_set(0.5, 0.3), [])
        self.assertEqual(prediction_set(0.25, 0.25), ["Human"])

    def test_partition_rejects_reused_original(self):
        rows = [
            {"hash": "one", "split": "fit", "view": "original"},
            {"hash": "one", "split": "test", "view": "jpeg55"},
        ]
        with self.assertRaises(ValueError):
            partition(rows)

    def test_monotone(self):
        for config in [{"slope": 3, "offset": -1}, {"x": [0.2, 0.7], "y": [0, 1]}]:
            values = [calibrated(x, config) for x in [0, 0.25, 0.5, 0.75, 1]]
            self.assertEqual(values, sorted(values))
            self.assertTrue(all(0 <= x <= 1 for x in values))

    def test_abstention_not_counted_as_correct(self):
        rows = [{"label": 0, "score": 0.5, "verdict": "Inconclusive"}]
        brier, ece, fp, coverage, accuracy, *_ = evaluate(rows, "Original", None)
        self.assertEqual((brier, ece, fp, coverage, accuracy), (0.25, 0.5, 0, 0, None))

    def test_diagnostics_preserve_calls(self):
        result = {
            "ai": 0.75,
            "models": {"Detectra": 0.9, "Guard Small": 0.1},
            "verdict": "AI signal detected",
        }
        with patch.dict(os.environ, DEEPSHIELD_RELIABILITY="diagnostics"):
            annotated = annotate(result.copy(), portrait=True)
            self.assertEqual(annotated["verdict"], result["verdict"])
            self.assertIn("labels", annotated["uncertainty"])

    def test_safety_and_fallback(self):
        result = {
            "ai": 0.8,
            "models": {"Detectra": 0.9, "Guard Small": 0.1},
            "verdict": "AI signal detected",
        }
        with patch.dict(os.environ, DEEPSHIELD_RELIABILITY="off"):
            self.assertEqual(annotate(result.copy(), portrait=True), result)
        with patch.dict(os.environ, DEEPSHIELD_RELIABILITY="conformal"):
            tiny = dict(result, verdict="Inconclusive", reason="Thumbnail")
            self.assertEqual(annotate(tiny.copy(), tiny=True), tiny)
            with patch(
                "reliability_params.PLATT", {"slope": 1, "offset": -0.8, "q": 0.1}
            ):
                check = annotate(result.copy(), portrait=True)
                self.assertTrue(check["disagree"])
                self.assertEqual(check["verdict"], "Inconclusive")
                self.assertIn("Neither", check["reason"])
                self.assertEqual(check["ai"], 0.8)


class JpegReliabilityTests(unittest.TestCase):
    def test_quality_and_size_gate(self):
        from io import BytesIO

        from PIL import Image

        from reliability import compressed_portrait_input

        for side, quality, expected in [
            (256, 55, True),
            (256, 35, True),
            (256, 90, False),
            (128, 35, False),
            (384, 55, False),
        ]:
            buf = BytesIO()
            Image.new("RGB", (side, side)).save(buf, "JPEG", quality=quality)
            with Image.open(buf) as src:
                self.assertEqual(compressed_portrait_input(src), expected)

    def test_jpeg_fit_rejects_test_overlap(self):
        from evaluation.fit_jpeg import fit_jpeg

        with self.assertRaisesRegex(ValueError, "overlaps"):
            fit_jpeg(
                [{"hash": "a", "split": "test"}],
                [{"hash": "a", "split": "fit", "label": "0"}],
            )

    def test_jpeg_diagnostics_only(self):
        from jpeg_params import JPEG_PLATT

        result = {
            "ai": 0.18,
            "models": {"Detectra": 0.1, "Guard Small": 0.9},
            "verdict": "Low AI signal",
        }
        with patch.dict(os.environ, DEEPSHIELD_RELIABILITY="diagnostics"):
            fallback = annotate(result.copy(), portrait=True, compressed=True)
            self.assertEqual(fallback["ai"], result["ai"])
            self.assertEqual(fallback["verdict"], result["verdict"])
            self.assertNotIn("uncertainty", fallback)
            self.assertIn("compressionWarning", fallback)
        with patch.dict(os.environ, DEEPSHIELD_RELIABILITY="jpeg-experiment"):
            annotated = annotate(result.copy(), portrait=True, compressed=True)
        self.assertEqual(annotated["verdict"], result["verdict"])
        self.assertAlmostEqual(
            annotated["uncertainty"]["score"], calibrated(0.18, JPEG_PLATT)
        )
        self.assertTrue(annotated["uncertainty"]["compressed"])


class PortraitApiTests(unittest.TestCase):
    def test_portrait_context_is_per_upload(self):
        from io import BytesIO

        from fastapi.testclient import TestClient
        from PIL import Image

        from app import app

        def upload(client, portrait, side, quality):
            buf = BytesIO()
            Image.new("RGB", (side, side)).save(buf, "JPEG", quality=quality)
            response = client.post(
                "/api/scan" + portrait,
                content=buf.getvalue(),
                headers={"Content-Type": "application/octet-stream"},
            )
            self.assertEqual(response.status_code, 200)
            return response.json()

        def predict(image, enhanced):
            return {
                "ai": 0.75,
                "models": {"Detectra": 0.9, "Guard Small": 0.2},
                "verdict": "AI signal detected",
            }

        with (
            TestClient(app) as client,
            patch("routing.predict", side_effect=predict),
            patch.dict(os.environ, DEEPSHIELD_RELIABILITY="diagnostics"),
        ):
            portrait = upload(client, "?portrait=true", 512, 95)
            self.assertIn("uncertainty", portrait)
            general = upload(client, "", 512, 95)
            self.assertNotIn("uncertainty", general)
            self.assertTrue(general["disagree"])
            self.assertEqual(general["verdict"], portrait["verdict"])
            compressed = upload(client, "?portrait=true", 256, 35)
            self.assertIn("compressionWarning", compressed)
            self.assertNotIn("uncertainty", compressed)
            tiny = upload(client, "?portrait=true", 128, 35)
            self.assertEqual(tiny["verdict"], "Inconclusive")
            self.assertNotIn("uncertainty", tiny)
