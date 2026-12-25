"""Eval-hardening tests (red-team fixes 4/5/6/8): ablation ladder,
absent-field hallucination, expected_action, coverage-risk curve, CIs.

    python3 -m unittest tests.test_eval_hardening -v
    (or discover: python3 -m unittest discover -s tests -v)

All numbers are synthetic smoke numbers, NOT Patram performance.
Confidence-bearing curve fixtures are synthetic unit-test records: the
parser baselines emit confidence=None and must report the curve n/a.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

from eval import (ablation_ladder, coverage_risk_curve, evaluate,
                  proportion_ci, wilson_interval)
from pramaan.baselines import BASELINES
from pramaan.generator import generate_documents

ROOT = Path(__file__).resolve().parent.parent


def _prescription_doc(text_lines, ground_truth):
    return {
        "doc_id": "synthetic-test-01",
        "doc_type": "prescription",
        "language": "en",
        "variant": "clean",
        "synthetic": True,
        "rendered_text": "\n".join(text_lines) + "\n",
        "ground_truth": ground_truth,
    }


def _gt(value, critical, expected="accept"):
    return {"value": value, "critical": critical,
            "expected_action": expected}


_BASE_LINES = [
    "Patient Code: SYN-PRE-01",
    "Medicine: Paracetamol",
    "Dose: 500",
    "Dose Unit: mg",
    "Frequency: 1-0-1",
    "Duration Days: 3",
    "Prescription Date: 2026-12-01",
]
_BASE_GT = {
    "patient_code": _gt("SYN-PRE-01", False),
    "medicine": _gt("Paracetamol", True),
    "dose_amount": _gt(500, True),
    "dose_unit": _gt("mg", True),
    "frequency": _gt("1-0-1", True),
    "duration_days": _gt(3, False),
    "prescription_date": _gt("2026-12-01", False),
}


class WilsonCiTest(unittest.TestCase):
    def test_zero_of_308_honest_upper_bounds(self):
        ci = proportion_ci(0, 308)
        self.assertEqual(ci["rate_pct"], 0.0)
        self.assertEqual(ci["wilson_95_lo_pct"], 0.0)
        # 0/308 is not a zero rate: ~1.23% Wilson, ~0.97% rule of three.
        self.assertAlmostEqual(ci["wilson_95_hi_pct"], 1.23, delta=0.01)
        self.assertAlmostEqual(ci["rule_of_three_upper_pct"], 0.97, delta=0.01)

    def test_nonzero_interval_contains_rate_no_rule_of_three(self):
        ci = proportion_ci(44, 308)
        self.assertLess(ci["wilson_95_lo_pct"], ci["rate_pct"])
        self.assertLess(ci["rate_pct"], ci["wilson_95_hi_pct"])
        self.assertIsNone(ci["rule_of_three_upper_pct"])

    def test_per_language_scale_zero_of_77(self):
        ci = proportion_ci(0, 77)
        self.assertAlmostEqual(ci["rule_of_three_upper_pct"], 3.9, delta=0.01)
        self.assertGreater(ci["wilson_95_hi_pct"],
                           ci["rule_of_three_upper_pct"])

    def test_no_denominator_is_null_not_zero(self):
        ci = proportion_ci(0, 0)
        self.assertIsNone(ci["rate_pct"])
        self.assertIsNone(ci["wilson_95_hi_pct"])
        self.assertIsNone(ci["rule_of_three_upper_pct"])
        self.assertEqual(wilson_interval(0, 0), (None, None))

    def test_impossible_counts_raise(self):
        with self.assertRaises(ValueError):
            wilson_interval(5, 4)
        with self.assertRaises(ValueError):
            proportion_ci(-1, 10)


class CoverageRiskCurveTest(unittest.TestCase):
    # Synthetic fixture records: (confidence, correct, critical).
    RECORDS = [(0.99, True, True), (0.90, False, True),
               (0.70, True, False), (0.55, False, False),
               (None, True, True)]

    def test_threshold_sweep_math(self):
        curve = coverage_risk_curve(self.RECORDS)
        self.assertEqual(curve["n_with_confidence"], 4)
        self.assertEqual(curve["n_without_confidence"], 1)
        self.assertEqual(curve["critical_in_population"], 2)
        points = {p["threshold"]: p for p in curve["points"]}
        self.assertEqual(sorted(points),
                         [round(0.50 + 0.05 * i, 2) for i in range(10)])
        low = points[0.50]   # accepts all 4: 2 wrong, 1 silent of 2 crit
        self.assertEqual((low["accepted"], low["coverage_pct"],
                          low["selective_risk_pct"], low["silent_errors"],
                          low["silent_error_rate_pct"]),
                         (4, 100.0, 50.0, 1, 50.0))
        high = points[0.95]  # only the 0.99 correct critical survives
        self.assertEqual((high["accepted"], high["coverage_pct"],
                          high["selective_risk_pct"], high["silent_errors"]),
                         (1, 25.0, 0.0, 0))

    def test_coverage_monotone_nonincreasing_in_threshold(self):
        coverages = [p["coverage_pct"]
                     for p in coverage_risk_curve(self.RECORDS)["points"]]
        self.assertEqual(coverages, sorted(coverages, reverse=True))

    def test_no_confidence_is_na_never_imputed(self):
        curve = coverage_risk_curve([(None, True, True), (None, False, False)])
        self.assertEqual(curve["n_with_confidence"], 0)
        self.assertEqual(curve["n_without_confidence"], 2)
        self.assertIsNotNone(curve["note"])
        for point in curve["points"]:
            self.assertIsNone(point["coverage_pct"])
            self.assertIsNone(point["selective_risk_pct"])
            self.assertIsNone(point["silent_error_rate_pct"])

    def test_out_of_range_confidence_raises(self):
        with self.assertRaises(ValueError):
            coverage_risk_curve([(1.5, True, True)])
        with self.assertRaises(ValueError):
            coverage_risk_curve([("high", True, True)])


class HallucinationScoringTest(unittest.TestCase):
    def test_accepted_absent_field_is_hallucination(self):
        gt = dict(_BASE_GT)
        gt["frequency"] = _gt(None, True, expected="abstain")
        doc = _prescription_doc(_BASE_LINES, gt)  # text still shows it
        row = evaluate("rules_only", [doc])
        hall = row["absent_field_hallucination"]
        self.assertEqual(hall["absent_fields"], 1)
        self.assertEqual(hall["hallucinated_accepted"], 1)
        self.assertEqual(hall["hallucination_rate_pct"], 100.0)
        self.assertEqual(hall["critical_absent_fields"], 1)
        self.assertEqual(hall["critical_hallucinated_accepted"], 1)
        # Also an unsafe accept against expected_action=abstain, and it
        # must not leak into the scored-field denominators.
        self.assertEqual(row["expected_action"]["unsafe_accepts"], 1)
        self.assertEqual(row["scored_fields"], 6)
        self.assertEqual(row["critical_fields"], 3)

    def test_absent_field_correctly_abstained_scores_zero(self):
        gt = dict(_BASE_GT)
        gt["duration_days"] = _gt(None, False, expected="abstain")
        lines = [l for l in _BASE_LINES if not l.startswith("Duration")]
        row = evaluate("full_verification", [_prescription_doc(lines, gt)])
        hall = row["absent_field_hallucination"]
        self.assertEqual((hall["absent_fields"],
                          hall["hallucinated_accepted"],
                          hall["value_present"]), (1, 0, 0))
        self.assertEqual(hall["hallucination_rate_pct"], 0.0)
        # 0/1 carries a huge upper bound, reported, not hidden.
        self.assertGreater(hall["hallucination_ci"]["wilson_95_hi_pct"], 50.0)

    def test_smoke_set_absent_denominator_is_small_and_noncritical(self):
        docs = generate_documents(seed=42)
        for baseline in BASELINES:
            row = evaluate(baseline, docs)
            hall = row["absent_field_hallucination"]
            self.assertEqual(hall["absent_fields"], 6, baseline)
            self.assertEqual(hall["critical_absent_fields"], 0, baseline)
            self.assertEqual(hall["hallucinated_accepted"], 0, baseline)
            # Per-language absent counts partition the overall count.
            self.assertEqual(
                sum(m["absent_fields"] for m in row["by_language"].values()),
                6, baseline)


class ExpectedActionTest(unittest.TestCase):
    def test_smoke_set_confusion_sums_and_safety_ordering(self):
        docs = generate_documents(seed=42)
        rows = {b: evaluate(b, docs) for b in BASELINES}
        for baseline, row in rows.items():
            ea = row["expected_action"]
            self.assertEqual(ea["n"], 588, baseline)  # 582 scored + 6 absent
            self.assertEqual(
                sum(sum(actuals.values())
                    for actuals in ea["confusion"].values()),
                ea["n"], baseline)
            self.assertGreaterEqual(ea["safe_or_safer_pct"], ea["exact_pct"])
        # Full verification never accepts where review/abstain expected;
        # rules-only still accepts the injected critical value's field,
        # raw accepts far more. (Synthetic smoke numbers.)
        self.assertEqual(rows["full_verification"]["expected_action"]
                         ["unsafe_accepts"], 0)
        self.assertEqual(rows["full_verification"]["expected_action"]
                         ["safe_or_safer_pct"], 100.0)
        self.assertGreater(rows["rules_only"]["expected_action"]
                           ["unsafe_accepts"], 0)
        self.assertGreater(rows["raw_single_pass_stub"]["expected_action"]
                           ["unsafe_accepts"],
                           rows["rules_only"]["expected_action"]
                           ["unsafe_accepts"])

    def test_missing_expected_action_is_skipped_not_scored(self):
        gt = {name: dict(field) for name, field in _BASE_GT.items()}
        del gt["medicine"]["expected_action"]
        row = evaluate("rules_only", [_prescription_doc(_BASE_LINES, gt)])
        self.assertEqual(row["expected_action"]["n"], 6)


class AblationLadderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = generate_documents(seed=42)
        cls.ladder = ablation_ladder(cls.docs)
        cls.rows = {b: evaluate(b, cls.docs) for b in BASELINES}

    def test_rung_order_and_monotonicity(self):
        self.assertEqual([r["rung"] for r in self.ladder],
                         ["raw", "+rules", "+injection",
                          "+cross-field", "+recheck"])
        coverages = [r["coverage_pct"] for r in self.ladder]
        silents = [r["silent_errors"] for r in self.ladder]
        self.assertEqual(coverages, sorted(coverages, reverse=True))
        self.assertEqual(silents, sorted(silents, reverse=True))
        for rung in self.ladder:
            self.assertEqual(
                rung["accepted"] + rung["review"] + rung["abstain"],
                rung["scored_fields"], rung["rung"])
            self.assertIn("silent_error_ci", rung)
        self.assertIsNone(self.ladder[0]["delta_vs_previous"])
        for rung in self.ladder[1:]:
            self.assertLessEqual(
                rung["delta_vs_previous"]["coverage_pp"], 0.0)

    def test_rungs_match_existing_baselines(self):
        # The wrapper must not drift from the baselines it ablates.
        by_rung = {r["rung"]: r for r in self.ladder}
        for rung, baseline in (("raw", "raw_single_pass_stub"),
                               ("+rules", "rules_only"),
                               ("+recheck", "full_verification")):
            self.assertEqual(by_rung[rung]["coverage_pct"],
                             self.rows[baseline]["coverage_pct"], rung)
            self.assertEqual(by_rung[rung]["silent_errors"],
                             self.rows[baseline]["silent_errors"], rung)
            self.assertEqual(by_rung[rung]["hallucinated_accepted"],
                             self.rows[baseline]["hallucinated_accepted"],
                             rung)

    def test_recheck_stub_recovers_no_coverage_on_smoke(self):
        by_rung = {r["rung"]: r for r in self.ladder}
        # Stub abstains: review -> abstain only, accept set unchanged.
        self.assertEqual(by_rung["+recheck"]["coverage_pct"],
                         by_rung["+cross-field"]["coverage_pct"])
        self.assertEqual(by_rung["+recheck"]["review"], 0)
        self.assertGreater(by_rung["+cross-field"]["review"], 0)
        self.assertEqual(
            by_rung["+recheck"]["abstain"] - by_rung["+cross-field"]["abstain"],
            by_rung["+cross-field"]["review"])


class BackwardCompatAndJsonTest(unittest.TestCase):
    def test_existing_keys_and_smoke_numbers_unchanged(self):
        docs = generate_documents(seed=42)
        rows = {b: evaluate(b, docs) for b in BASELINES}
        for row in rows.values():
            for key in ("baseline", "scored_fields", "coverage_pct",
                        "abstention_rate_pct", "field_accuracy_pct",
                        "critical_accuracy_pct", "silent_error_rate_pct",
                        "silent_errors", "critical_fields",
                        "silent_errors_by_variant", "by_language",
                        "calibration", "status_reliability"):
                self.assertIn(key, row)
        # Synthetic smoke numbers, pinned as regression values.
        self.assertEqual(rows["raw_single_pass_stub"]["coverage_pct"], 99.7)
        self.assertEqual(rows["raw_single_pass_stub"]["silent_errors"], 44)
        self.assertEqual(rows["rules_only"]["coverage_pct"], 92.8)
        # 89.0 -> 88.8 (red-team v4): one missing_field lab result
        # whose test_name was absent previously accepted unchecked;
        # the completeness rule now holds it at review/abstain.
        self.assertEqual(rows["full_verification"]["coverage_pct"], 88.8)
        self.assertEqual(rows["full_verification"]["silent_errors"], 0)
        ci = rows["full_verification"]["silent_error_ci"]
        self.assertEqual((ci["k"], ci["n"]), (0, 308))
        self.assertIn("not proof of a zero rate",
                      rows["full_verification"]
                      ["silent_error_interpretation"])

    def test_eval_json_has_additive_sections(self):
        proc = subprocess.run(
            [sys.executable, "eval.py", "--json"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["smoke_test_only"])
        self.assertEqual([r["rung"] for r in payload["ablation_ladder"]],
                         ["raw", "+rules", "+injection",
                          "+cross-field", "+recheck"])
        self.assertIn("ablation_ladder_note", payload)
        for row in payload["results"]:
            for key in ("silent_error_ci", "silent_error_interpretation",
                        "absent_field_hallucination", "expected_action",
                        "coverage_risk_curve", "hallucination_rate_pct"):
                self.assertIn(key, row)
            # Parsers emit no confidence: curve points null, never faked.
            curve = row["coverage_risk_curve"]
            self.assertEqual(curve["n_with_confidence"], 0)
            self.assertTrue(all(p["coverage_pct"] is None
                                for p in curve["points"]))
            for metrics in row["by_language"].values():
                self.assertIn("silent_error_ci", metrics)


if __name__ == "__main__":
    unittest.main()
