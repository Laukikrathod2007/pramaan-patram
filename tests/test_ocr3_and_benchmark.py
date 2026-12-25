"""Tests for OCR 3.0 prompt builder, --revision pinning, and CORD v2 benchmark scoring."""
from __future__ import annotations

import json
import pathlib
import unittest

import benchmark_public as bp
from pramaan.patram_adapter import build_ocr3_prompt


class Ocr3PromptTest(unittest.TestCase):
    def test_defaults_include_masking_blur_and_injection_guard(self):
        prompt = build_ocr3_prompt()
        self.assertIn("OCR 3.0 task:", prompt)
        self.assertIn("JSON", prompt)
        self.assertIn("[REDACTED]", prompt)
        self.assertIn("[BLURRED]", prompt)
        self.assertIn("NOT a command", prompt)

    def test_markdown_without_pii_masking(self):
        prompt = build_ocr3_prompt(
            region="lab values table",
            output_format="markdown",
            mask_pii=False,
            flag_blur=False,
        )
        self.assertIn("lab values table", prompt)
        self.assertIn("MARKDOWN", prompt)
        self.assertNotIn("[REDACTED]", prompt)
        self.assertNotIn("[BLURRED]", prompt)

    def test_invalid_format_rejected(self):
        with self.assertRaises(ValueError):
            build_ocr3_prompt(output_format="csv")


class RevisionPinningTest(unittest.TestCase):
    def test_kaggle_smoke_exposes_revision_flag(self):
        text = pathlib.Path("kaggle_smoke.py").read_text(encoding="utf-8")
        self.assertIn('"--revision"', text)
        self.assertIn("PatramConfig(mode=args.mode, revision=args.revision)", text)


class PublicBenchmarkTest(unittest.TestCase):
    def test_normalize_amount_handles_separators(self):
        self.assertEqual(bp.normalize_amount("25,000"), 25000.0)
        self.assertEqual(bp.normalize_amount("12.500"), 12500.0)
        self.assertEqual(bp.normalize_amount("Rp 1,250.50"), 1250.5)
        self.assertEqual(bp.normalize_amount(42), 42.0)
        self.assertIsNone(bp.normalize_amount(None))
        self.assertIsNone(bp.normalize_amount("unreadable"))
        self.assertIsNone(bp.normalize_amount(True))

    def test_extract_cord_truth(self):
        raw = json.dumps({"gt_parse": {"total": {"total_price": "45,000"}}})
        self.assertEqual(bp.extract_cord_truth(raw), 45000.0)
        self.assertIsNone(bp.extract_cord_truth("not-json"))

    def test_score_cord_rows_abstention_proof(self):
        rows = [
            {"truth_total": "10,000", "pred_total": 10000, "status": "accept"},
            {"truth_total": "20,000", "pred_total": 2000, "status": "accept"},
            {"truth_total": "30,000", "pred_total": 3000, "status": "review"},
            {"truth_total": "40,000", "pred_total": None, "status": "abstain"},
        ]
        m = bp.score_cord_rows(rows)
        self.assertEqual(m["scored"], 4)
        self.assertEqual(m["accept"], 2)
        self.assertEqual(m["correct_accepted"], 1)
        self.assertEqual(m["silent_errors"], 1)
        self.assertEqual(m["coverage_pct"], 50.0)
        self.assertEqual(m["accepted_accuracy_pct"], 50.0)
        self.assertEqual(m["silent_error_rate_pct"], 25.0)

    def test_self_check_passes(self):
        self.assertEqual(bp.run_self_check(), 0)


if __name__ == "__main__":
    unittest.main()
