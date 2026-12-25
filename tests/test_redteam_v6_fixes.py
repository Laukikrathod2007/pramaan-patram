"""Red-team v6 fixes (22 Dec 2026, second read while Kaggle rerun runs).

Covers: date/frequency notation-normalised evidence support (prompt
requires ISO dates + canonical frequency pattern while evidence quotes
the printed form -- before this those fields could never accept),
prompt stating that contract, extraction-failure rows in analyze
provenance, and package/notebook honesty (OOD is a seen dev stress
set, not held-out; smoke notebook must not run from /kaggle/working).
No GPU, token, or network.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import analyze_results  # noqa: E402
from pramaan.patram_adapter import build_extraction_prompt  # noqa: E402
from pramaan.verify import evidence_supports_value, verify_extraction  # noqa: E402


class NotationEvidenceTest(unittest.TestCase):
    def test_dd_mm_yyyy_evidence_supports_iso_value(self):
        self.assertTrue(evidence_supports_value(
            "admission_date", "2026-12-01", "Admission: 01/12/2026"))
        self.assertTrue(evidence_supports_value(
            "discharge_date", "2026-12-01", "Discharge: 01-12-2026"))

    def test_wrong_date_in_evidence_still_rejected(self):
        self.assertFalse(evidence_supports_value(
            "admission_date", "2026-12-01", "Admission: 02/12/2026"))
        self.assertFalse(evidence_supports_value(
            "admission_date", "2026-12-01", "Admission: 01/11/2026"))

    def test_devanagari_digit_date_evidence(self):
        self.assertTrue(evidence_supports_value(
            "admission_date", "2026-12-01", "Admission: ०१/१२/२०२६"))

    def test_frequency_abbreviation_evidence(self):
        self.assertTrue(evidence_supports_value(
            "frequency", "1-0-1", "Tab. Paracetamol 500 mg BD"))
        self.assertTrue(evidence_supports_value(
            "frequency_2", "0-0-1", "Cetirizine 10 mg HS"))
        self.assertFalse(evidence_supports_value(
            "frequency", "0-0-1", "Tab. Paracetamol 500 mg BD"))

    def test_ood_date_doc_can_accept_end_to_end(self):
        def f(v, ev):
            return {"value": v, "evidence_text": ev, "confidence": 0.95,
                    "model_status": "accept"}
        result = verify_extraction(
            {"doc_id": "ood-x", "doc_type": "discharge_summary",
             "fields": {
                 "admission_date": f("2026-12-01", "Admission: 01/12/2026"),
                 "discharge_date": f("2026-12-05", "Discharge: 05/12/2026")},
             "raw_response": "{}"},
            critical_fields={"admission_date", "discharge_date"},
            expected_fields=["admission_date", "discharge_date"])
        self.assertEqual(result["routing"], "green")


class PromptContractTest(unittest.TestCase):
    def test_prompt_states_date_and_frequency_normalisation(self):
        for variant in ("primary", "second_read"):
            prompt = build_extraction_prompt(
                "prescription", ["frequency"], variant=variant)
            self.assertIn("day-first", prompt)
            self.assertIn('BD = "1-0-1"', prompt)
            self.assertIn('HS (bedtime) = "0-0-1"', prompt)


class ExtractionErrorProvenanceTest(unittest.TestCase):
    def test_extraction_error_row_warns_and_stays_in_denominator(self):
        data = {
            "model": "m", "mode": "fp16_split", "dataset": "d",
            "second_read": "blind_full_page_re_extraction",
            "complete": True, "smoke_test_only": False, "documents": 1,
            "rows": [{
                "doc_id": "x", "doc_type": "prescription",
                "language": "en", "variant": "clean",
                "input_mode": "pre-rendered image (x.png)",
                "routing": "red", "injection_detected": False,
                "extraction_error": "RuntimeError: boom",
                "second_read_generations": 0,
                "ground_truth": {"dose_amount": {"value": 5,
                                                 "critical": True}},
                "verified_fields": {"dose_amount": {
                    "value": None, "status": "abstain",
                    "model_status": "abstain", "confidence": None,
                    "critical": True, "evidence_text": "",
                    "issues": ["missing_value"]}},
                "raw_response": ""}]}
        report = analyze_results.analyze(data)
        self.assertEqual(report["original"]["coverage_pct"], 0.0)
        self.assertEqual(report["original"]["critical_fields"], 1)
        self.assertTrue(any("extraction_error" in w
                            for w in report["warnings"]), report["warnings"])


class NotebookHonestyTest(unittest.TestCase):
    def _nb_text(self, rel):
        # kaggle_package/ is pruned from the public repo; skip there
        # like the zip guard, run in full in the local tree.
        if not (ROOT / rel).is_file():
            self.skipTest("kaggle_package pruned in public clone")
        nb = json.loads((ROOT / rel).read_text())
        return "\n".join("".join(c.get("source", []))
                         for c in nb["cells"])

    def test_full_notebook_ood_not_claimed_held_out(self):
        text = self._nb_text("kaggle_package/full/pramaan_full_run.ipynb")
        self.assertNotIn("held-out docs", text)
        self.assertIn("seen dev stress set", text)

    def test_smoke_notebook_runs_from_tmp_not_working(self):
        text = self._nb_text("kaggle_package/pramaan_smoke.ipynb")
        self.assertIn("/tmp/pramaan-patram-smoke", text)
        self.assertNotIn("copytree(src,dst)\nprint('copied',src,'->',dst)\n"
                         "%cd /kaggle/working", text)


if __name__ == "__main__":
    unittest.main()
