"""Tests for user-facing messages, calibration, latency, cost notes.

Run: python3 -m unittest discover -s tests -v
Dataset-size independent on purpose: assertions are relationships and
known-answer unit cases, not counts from the synthetic set.
"""
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

from eval import COST_NOTES, evaluate, measure_latency
from pramaan.baselines import BASELINES, run_baseline
from pramaan.calibration import calibration_summary
from pramaan.generator import generate_documents
from pramaan.messages import (
    SUPPORTED_LANGUAGES, field_message, messages_for_result,
    normalize_language, routing_message,
)
from pramaan.verify import verify_extraction

ROOT = Path(__file__).resolve().parent.parent
DEVANAGARI = re.compile(r"[\u0900-\u097F]")


class RoutingMessageTest(unittest.TestCase):
    def test_every_routing_every_language_is_complete(self):
        for routing in ("green", "amber", "red"):
            texts = {}
            for lang in SUPPORTED_LANGUAGES:
                msg = routing_message(routing, language=lang,
                                      doc_type="prescription")
                self.assertEqual(msg["language"], lang)
                self.assertFalse(msg["language_fallback"])
                for part in ("title", "body", "action", "safety", "text"):
                    self.assertTrue(msg[part].strip(), (routing, lang, part))
                texts[lang] = msg["text"]
            # Translations are actually different strings.
            self.assertEqual(len(set(texts.values())), 3, routing)
            self.assertTrue(DEVANAGARI.search(texts["hi"]), routing)
            self.assertTrue(DEVANAGARI.search(texts["mr"]), routing)

    def test_amber_and_red_say_who_to_ask_and_never_guess_dose(self):
        who = {"en": "pharmacist", "hi": "फार्मासिस्ट", "mr": "फार्मासिस्ट"}
        never_guess = {"en": "Never guess a dose",
                       "hi": "खुराक का अंदाज़ा कभी न लगाएँ",
                       "mr": "डोस अंदाजाने कधीही घेऊ नका"}
        for routing in ("amber", "red"):
            for lang in SUPPORTED_LANGUAGES:
                msg = routing_message(routing, language=lang,
                                      doc_type="prescription")
                self.assertIn(who[lang], msg["text"], (routing, lang))
                self.assertIn(never_guess[lang], msg["text"], (routing, lang))

    def test_who_to_ask_depends_on_doc_type(self):
        lab = routing_message("red", language="en", doc_type="lab_report")
        self.assertIn("laboratory", lab["action"])
        discharge = routing_message("amber", language="en",
                                    doc_type="discharge_summary")
        self.assertIn("hospital", discharge["action"])

    def test_injection_red_has_its_own_message(self):
        plain = routing_message("red", language="hi", doc_type="prescription")
        injected = routing_message("red", language="hi",
                                   doc_type="prescription",
                                   injection_detected=True)
        self.assertNotEqual(plain["body"], injected["body"])
        self.assertTrue(injected["injection_detected"])

    def test_language_fallback_is_explicit(self):
        self.assertEqual(normalize_language("hi-IN"), ("hi", False))
        self.assertEqual(normalize_language("mr"), ("mr", False))
        for unknown in ("mixed", "unknown", None, ""):
            self.assertEqual(normalize_language(unknown), ("en", True), unknown)
        msg = routing_message("amber", language="mixed")
        self.assertEqual((msg["language"], msg["language_fallback"]), ("en", True))
        self.assertEqual(msg["requested_language"], "mixed")

    def test_unknown_routing_or_status_raises(self):
        with self.assertRaises(ValueError):
            routing_message("yellow")
        with self.assertRaises(ValueError):
            field_message("maybe")

    def test_message_api_cannot_leak_a_value(self):
        # No parameter accepts an extracted value, and no digit appears
        # in amber/red text except none at all: a guessed dose cannot
        # be rendered into the warning.
        for routing in ("amber", "red"):
            for lang in SUPPORTED_LANGUAGES:
                msg = routing_message(routing, language=lang,
                                      doc_type="prescription")
                self.assertFalse(any(ch.isdigit() for ch in msg["text"]),
                                 (routing, lang, msg["text"]))


class FieldMessageTest(unittest.TestCase):
    def test_critical_abstain_is_stronger_and_translated(self):
        for lang in SUPPORTED_LANGUAGES:
            plain = field_message("abstain", language=lang)
            critical = field_message("abstain", language=lang, critical=True)
            self.assertNotEqual(plain["text"], critical["text"], lang)
            if lang != "en":
                self.assertTrue(DEVANAGARI.search(critical["text"]), lang)

    def test_issue_codes_get_plain_language_reasons(self):
        msg = field_message("abstain", language="mr", critical=True,
                            issues=["ambiguous_digits_in_source",
                                    "some_future_code"])
        self.assertEqual(len(msg["reasons"]), 2)
        self.assertTrue(all(DEVANAGARI.search(r) for r in msg["reasons"]))
        self.assertEqual(msg["issue_codes"],
                         ["ambiguous_digits_in_source", "some_future_code"])


class VerifyIntegrationTest(unittest.TestCase):
    def test_verify_attaches_message_in_document_language(self):
        docs = generate_documents(seed=42)
        doc = next(d for d in docs
                   if d["variant"] == "prompt_injection" and d["language"] == "hi")
        result = run_baseline("full_verification", doc)
        self.assertEqual(result["routing"], "red")
        self.assertEqual(result["user_message"]["language"], "hi")
        self.assertTrue(DEVANAGARI.search(result["user_message"]["text"]))
        # Every non-accepted field has a message; accepted fields don't.
        non_accept = {n for n, f in result["fields"].items()
                      if f["status"] != "accept"}
        self.assertEqual(set(result["field_messages"]), non_accept)

    def test_verify_language_override_and_fallback_flag(self):
        # Complete prescription row: a lone dose_amount with no
        # medicine/unit/frequency is held at review by the formulary
        # completeness rule (red-team v4), so it cannot fixture green.
        ext = {"doc_id": "x", "doc_type": "prescription", "language": "mixed",
               "fields": {
                   "medicine": {"value": "Paracetamol", "confidence": None,
                                "evidence_text": "Medicine: Paracetamol"},
                   "dose_amount": {"value": 500, "confidence": None,
                                   "evidence_text": "Dose: 500"},
                   "dose_unit": {"value": "mg", "confidence": None,
                                 "evidence_text": "Dose Unit: mg"},
                   "frequency": {"value": "1-0-1", "confidence": None,
                                 "evidence_text": "Frequency: 1-0-1"}}}
        result = verify_extraction(ext, critical_fields={"dose_amount"})
        self.assertEqual(result["routing"], "green")
        self.assertEqual(result["user_message"]["language"], "en")
        self.assertTrue(result["user_message"]["language_fallback"])
        result_mr = verify_extraction(ext, critical_fields={"dose_amount"},
                                      language="mr")
        self.assertEqual(result_mr["user_message"]["language"], "mr")

    def test_messages_for_result_defaults_to_red_without_routing(self):
        out = messages_for_result({"doc_type": "prescription", "fields": {}})
        self.assertEqual(out["user_message"]["routing"], "red")

    def test_schema_documents_user_message(self):
        schema = json.loads(
            (ROOT / "schema/extraction_output.schema.json").read_text())
        props = schema["properties"]
        self.assertIn("user_message", props)
        self.assertIn("field_messages", props)
        self.assertEqual(
            props["user_message"]["properties"]["language"]["enum"],
            ["en", "hi", "mr"])


class CalibrationSummaryTest(unittest.TestCase):
    def test_perfectly_calibrated_pairs_have_zero_ece(self):
        # 10 pairs at conf 0.8, exactly 8 correct -> bin gap 0.
        pairs = [(0.8, True)] * 8 + [(0.8, False)] * 2
        summary = calibration_summary(pairs)
        self.assertEqual(summary["ece"], 0.0)
        self.assertEqual(summary["n_with_confidence"], 10)
        bin8 = summary["bins"][8]
        self.assertEqual((bin8["n"], bin8["mean_confidence"],
                          bin8["accuracy_pct"], bin8["gap_pct"]),
                         (10, 0.8, 80.0, 0.0))

    def test_overconfident_pairs_known_ece_and_brier(self):
        # All conf 0.9, half correct: ECE = |0.5 - 0.9| = 0.4.
        # Brier = 0.5*(0.1^2) + 0.5*(0.9^2) = 0.41.
        summary = calibration_summary([(0.9, True), (0.9, False)])
        self.assertEqual(summary["ece"], 0.4)
        self.assertEqual(summary["ece_pct"], 40.0)
        self.assertEqual(summary["mce_pct"], 40.0)
        self.assertEqual(summary["brier_score"], 0.41)

    def test_confidence_one_lands_in_last_bin(self):
        summary = calibration_summary([(1.0, True), (0.0, False)])
        self.assertEqual(summary["bins"][-1]["n"], 1)
        self.assertEqual(summary["bins"][0]["n"], 1)
        self.assertEqual(summary["ece"], 0.0)

    def test_no_confidence_means_ece_not_applicable_not_zero(self):
        summary = calibration_summary([(None, True), (None, False)])
        self.assertIsNone(summary["ece"])
        self.assertIsNone(summary["brier_score"])
        self.assertEqual(summary["n_with_confidence"], 0)
        self.assertEqual(summary["n_without_confidence"], 2)
        self.assertTrue(all(b["n"] == 0 for b in summary["bins"]))
        self.assertIn("not applicable", summary["note"])

    def test_out_of_range_confidence_raises(self):
        for bad in (1.5, -0.1, "high", True):
            with self.assertRaises(ValueError, msg=repr(bad)):
                calibration_summary([(bad, True)])


class EvalCalibrationLatencyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = generate_documents(seed=42)
        cls.rows = {b: evaluate(b, cls.docs) for b in BASELINES}

    def test_baseline_calibration_is_honestly_not_applicable(self):
        for baseline, row in self.rows.items():
            cal = row["calibration"]
            # Deterministic parsers emit no confidence; ECE must be
            # null, and every value-present scored field is accounted.
            self.assertEqual(cal["n_with_confidence"], 0, baseline)
            self.assertIsNone(cal["ece"], baseline)
            self.assertGreater(cal["n_without_confidence"], 0, baseline)
            self.assertEqual(len(cal["bins"]), 10, baseline)

    def test_status_reliability_partitions_scored_fields(self):
        for baseline, row in self.rows.items():
            sr = row["status_reliability"]
            self.assertEqual(sum(s["n"] for s in sr.values()),
                             row["scored_fields"], baseline)
            for s in sr.values():
                self.assertLessEqual(s["value_correct"], s["value_present"])
                self.assertLessEqual(s["value_present"], s["n"])
        # Accepted values under full verification are all correct on
        # the smoke set (that is the zero-silent-error claim restated).
        accept = self.rows["full_verification"]["status_reliability"]["accept"]
        self.assertEqual(accept["value_correct_pct"], 100.0)

    def test_latency_measurement_shape_and_ordering(self):
        lat = measure_latency("full_verification", self.docs, repeats=3)
        self.assertEqual(lat["documents"], len(self.docs))
        self.assertGreater(lat["ms_per_doc_median"], 0)
        self.assertLessEqual(lat["ms_per_doc_min"], lat["ms_per_doc_median"])
        self.assertLessEqual(lat["ms_per_doc_median"], lat["ms_per_doc_max"])
        self.assertGreater(lat["docs_per_second_at_median"], 0)
        self.assertIn("NOT Patram", lat["note"])
        with self.assertRaises(ValueError):
            measure_latency("full_verification", self.docs, repeats=0)

    def test_cost_notes_cover_free_only_and_unmeasured_model_cost(self):
        joined = " ".join(COST_NOTES)
        self.assertIn("$0", joined)
        self.assertIn("NOT measured", joined)
        self.assertIn("Human review", joined)

    def test_eval_cli_calibration_and_json_sections(self):
        proc = subprocess.run(
            [sys.executable, "eval.py", "--calibration",
             "--latency-repeats", "2"],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for needle in ("Confidence calibration", "ECE n/a",
                       "reliability bins", "Latency (local CPU",
                       "Cost notes:", "ms"):
            self.assertIn(needle, proc.stdout)

        proc = subprocess.run(
            [sys.executable, "eval.py", "--json", "--latency-repeats", "2"],
            cwd=ROOT, capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["smoke_test_only"])
        self.assertEqual(payload["cost_notes"], COST_NOTES)
        for row in payload["results"]:
            # Backward-compatible keys still present alongside new ones.
            for key in ("baseline", "coverage_pct", "silent_error_rate_pct",
                        "by_language", "calibration", "status_reliability",
                        "latency"):
                self.assertIn(key, row)
            self.assertIsNone(row["calibration"]["ece"])
            self.assertGreater(row["latency"]["ms_per_doc_median"], 0)


if __name__ == "__main__":
    unittest.main()
