"""Regression tests for the red-team v3 top holes (21 Dec 2026 night).

Each probed live in patram-redteam-v3-2026-12-21.md, all accept/green
before the fix:
  1. value + model_status=review + conf 0.99 -> accept/green
     (verify.py ignored model_status: never-upgrade fix)
  2a. Crocin 999 mg green (unknown/brand medicine = no check)
  2b. Amlodipine 10 mg x 2-0-2 = 40 mg/day green (no daily-dose check)
  2c. dose_amount_2=9999 green (extra medicine rows unvalidated)
  3. No analysis tail: analyze_results.py ingests a kaggle_smoke.py
     results JSON, re-applies current verify logic, and reports
     coverage / silent-error / Wilson CI / per-language / per-status.

Run: python3 -m unittest tests.test_redteam_v3_fixes -v
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pramaan.verify import validate_field, verify_extraction  # noqa: E402

CRITICAL = {"medicine", "dose_amount", "dose_unit", "frequency",
            "medicine_2", "dose_amount_2", "dose_unit_2", "frequency_2",
            "medicine_3", "dose_amount_3", "dose_unit_3", "frequency_3"}


def prescription(medicine="Amlodipine", dose=5, unit="mg",
                 frequency="1-0-0", confidence=0.99, model_status=None,
                 **extra):
    fields = {
        "medicine": {"value": medicine, "confidence": confidence,
                     "evidence_text": f"Medicine: {medicine}"},
        "dose_amount": {"value": dose, "confidence": confidence,
                        "evidence_text": f"Dose: {dose}"},
        "dose_unit": {"value": unit, "confidence": confidence,
                      "evidence_text": f"Dose Unit: {unit}"},
        "frequency": {"value": frequency, "confidence": confidence,
                      "evidence_text": f"Frequency: {frequency}"},
    }
    if model_status is not None:
        for field in fields.values():
            field["model_status"] = model_status
    fields.update(extra)
    return {"doc_id": "v3-1", "doc_type": "prescription", "language": "en",
            "fields": fields}


def extra_row(row, medicine, dose, frequency="1-0-1"):
    return {
        f"medicine_{row}": {"value": medicine, "confidence": 0.99,
                            "evidence_text": f"Medicine: {medicine}"},
        f"dose_amount_{row}": {"value": dose, "confidence": 0.99,
                               "evidence_text": f"Dose: {dose}"},
        f"dose_unit_{row}": {"value": "mg", "confidence": 0.99,
                             "evidence_text": "Dose Unit: mg"},
        f"frequency_{row}": {"value": frequency, "confidence": 0.99,
                             "evidence_text": f"Frequency: {frequency}"},
    }


class NeverUpgradeTest(unittest.TestCase):
    def test_model_review_conf_099_never_accepts(self):
        # Exact v3 probe 1.
        result = verify_extraction(prescription(model_status="review"),
                                   critical_fields=CRITICAL)
        field = result["fields"]["dose_amount"]
        self.assertEqual(field["status"], "review")
        self.assertIn("model_status_review", field["issues"])
        self.assertEqual(field["model_status"], "review")
        self.assertEqual(result["routing"], "amber")

    def test_model_abstain_with_value_never_accepts(self):
        result = verify_extraction(prescription(model_status="abstain"),
                                   critical_fields=CRITICAL)
        self.assertEqual(result["fields"]["dose_amount"]["status"], "abstain")
        self.assertIn("model_status_abstain",
                      result["fields"]["dose_amount"]["issues"])
        self.assertEqual(result["routing"], "red")

    def test_parser_status_key_also_never_upgraded(self):
        ext = prescription()
        ext["fields"]["dose_amount"]["status"] = "review"
        result = verify_extraction(ext, critical_fields=CRITICAL)
        self.assertEqual(result["fields"]["dose_amount"]["status"], "review")
        self.assertEqual(result["routing"], "amber")

    def test_recheck_agreement_cannot_clear_model_review(self):
        result = verify_extraction(
            prescription(model_status="review"), critical_fields=CRITICAL,
            recheck=lambda doc, name, value: {"value": value,
                                              "status": "accept"})
        field = result["fields"]["dose_amount"]
        self.assertEqual(field["status"], "review")
        self.assertIn("recheck_agreed_but_hard_issue", field["issues"])

    def test_model_accept_still_accepts(self):
        result = verify_extraction(prescription(model_status="accept"),
                                   critical_fields=CRITICAL)
        self.assertEqual(result["fields"]["dose_amount"]["status"], "accept")
        self.assertEqual(result["routing"], "green")


class FormularyHolesTest(unittest.TestCase):
    def test_crocin_999_not_green(self):
        # Exact v3 probe 2a: unknown/brand medicine.
        result = verify_extraction(
            prescription(medicine="Crocin", dose=999, frequency="1-0-1"),
            critical_fields=CRITICAL)
        self.assertNotEqual(result["routing"], "green")
        self.assertEqual(result["routing"], "amber")
        self.assertEqual(result["fields"]["medicine"]["status"], "review")
        # Dose held too: an accepted unchecked dose is a field-level
        # silent error even on an amber document.
        self.assertEqual(result["fields"]["dose_amount"]["status"], "review")
        self.assertIn("medicine_not_in_prototype_formulary",
                      result["fields"]["medicine"]["issues"])

    def test_unknown_medicine_plausible_dose_amber_not_rejected(self):
        # Legitimate unknown medicine: review for a human, not abstain.
        result = verify_extraction(
            prescription(medicine="Crocin", dose=500, frequency="1-0-1"),
            critical_fields=CRITICAL)
        self.assertEqual(result["routing"], "amber")
        self.assertEqual(result["fields"]["medicine"]["status"], "review")
        self.assertEqual(result["fields"]["medicine"]["value"], "Crocin")

    def test_amlodipine_10mg_2_0_2_daily_total_not_green(self):
        # Exact v3 probe 2b: in-band per dose, 40 mg/day total.
        result = verify_extraction(
            prescription(dose=10, frequency="2-0-2"),
            critical_fields=CRITICAL)
        field = result["fields"]["dose_amount"]
        self.assertEqual(field["status"], "review")
        self.assertIn("daily_dose_outside_prototype_formulary",
                      field["issues"])
        self.assertNotIn("dose_outside_prototype_formulary", field["issues"])
        self.assertEqual(result["routing"], "amber")

    def test_daily_total_at_ceiling_still_accepts(self):
        # Amlodipine 5 mg 1-0-1 = 10 mg/day = ceiling: accept.
        result = verify_extraction(
            prescription(dose=5, frequency="1-0-1"),
            critical_fields=CRITICAL)
        self.assertEqual(result["fields"]["dose_amount"]["status"], "accept")
        self.assertEqual(result["routing"], "green")

    def test_dose_amount_2_9999_validated_like_primary(self):
        # Exact v3 probe 2c: extra medicine row.
        result = verify_extraction(
            prescription(**extra_row(2, "Paracetamol", 9999)),
            critical_fields=CRITICAL)
        field = result["fields"]["dose_amount_2"]
        self.assertEqual(field["status"], "review")
        self.assertIn("implausible_dose", field["issues"])
        self.assertIn("dose_outside_prototype_formulary", field["issues"])
        self.assertEqual(result["routing"], "amber")

    def test_dose_amount_3_and_unknown_medicine_2(self):
        result = verify_extraction(
            prescription(**extra_row(3, "Amlodipine", 500),
                         **extra_row(2, "Crocin", 999)),
            critical_fields=CRITICAL)
        self.assertEqual(result["fields"]["dose_amount_3"]["status"],
                         "review")
        self.assertEqual(result["fields"]["medicine_2"]["status"], "review")
        self.assertEqual(result["fields"]["dose_amount_2"]["status"],
                         "review")
        self.assertEqual(result["routing"], "amber")

    def test_clean_extra_row_accepts(self):
        result = verify_extraction(
            prescription(**extra_row(2, "Paracetamol", 500)),
            critical_fields=CRITICAL)
        self.assertEqual(result["fields"]["dose_amount_2"]["status"],
                         "accept")
        self.assertEqual(result["routing"], "green")

    def test_validate_field_strips_row_suffix(self):
        self.assertIn("implausible_dose",
                      validate_field("dose_amount_2", 9999))
        self.assertIn("not_numeric",
                      validate_field("dose_amount_3", "9999"))
        self.assertIn("implausible_frequency_total",
                      validate_field("frequency_2", "2-2-2"))
        self.assertEqual(validate_field("dose_amount_2", 500), [])


class AnalyzeResultsSmokeTest(unittest.TestCase):
    """Synthetic fixture only -- hand-made rows, not Patram output."""

    def _fixture(self, tmp: Path) -> Path:
        def field(value, status="accept", model_status="accept"):
            return {"value": value, "status": status,
                    "model_status": model_status, "confidence": 0.99,
                    "critical": True, "evidence_text": f"x: {value}",
                    "issues": [], "recheck": None}

        def row(doc_id, language, gt_dose, fields):
            return {
                "doc_id": doc_id, "doc_type": "prescription",
                "language": language, "variant": "clean",
                "routing": "green", "raw_response": "{}",
                "ground_truth": {
                    "medicine": {"value": "Amlodipine", "critical": True},
                    "dose_amount": {"value": gt_dose, "critical": True},
                    "dose_unit": {"value": "mg", "critical": True},
                    "frequency": {"value": "1-0-0", "critical": True}},
                "verified_fields": fields}

        clean = {"medicine": field("Amlodipine"), "dose_amount": field(5),
                 "dose_unit": field("mg"), "frequency": field("1-0-0")}
        # Saved by the OLD verify: model review upgraded to accept,
        # wrong dose -> silent error as saved, review after re-verify.
        upgraded = dict(clean, dose_amount=field(50, model_status="review"))
        data = {"smoke_test_only": True, "complete": True,
                "model": "SYNTHETIC-FIXTURE", "documents": 2,
                "rows": [row("syn-1", "en", 5, clean),
                         row("syn-2", "hi", 5, upgraded)]}
        path = tmp / "synthetic_results.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_analyze_reverify_catches_upgraded_silent_error(self):
        import analyze_results
        with tempfile.TemporaryDirectory() as tmp:
            path = self._fixture(Path(tmp))
            report = analyze_results.analyze(
                analyze_results.load_results(path))
        self.assertEqual(report["original"]["silent_errors"], 1)
        self.assertEqual(report["original"]["coverage_pct"], 100.0)
        self.assertEqual(report["reverified"]["silent_errors"], 0)
        self.assertEqual(report["reverified"]["coverage_pct"], 87.5)
        self.assertIn("wilson_95_hi_pct",
                      report["reverified"]["silent_error_ci"])
        self.assertEqual(
            report["reverified_breakdowns"]["language"]["hi"]
            ["status_counts"], {"accept": 3, "review": 1})
        text = analyze_results.format_report(report)
        self.assertIn("Re-verified", text)
        self.assertIn("Per-language", text)

    def test_analyze_cli_help_and_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._fixture(Path(tmp))
            help_out = subprocess.run(
                [sys.executable, str(ROOT / "analyze_results.py"), "--help"],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(help_out.returncode, 0)
            self.assertIn("results", help_out.stdout)
            run = subprocess.run(
                [sys.executable, str(ROOT / "analyze_results.py"),
                 str(path), "--json"],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(run.stdout)["report"]
            self.assertEqual(report["reverified"]["silent_errors"], 0)


if __name__ == "__main__":
    unittest.main()
