"""Smoke tests:  python3 -m unittest discover -s tests -v"""
import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

from eval import evaluate
from pramaan.baselines import BASELINES, run_baseline
from pramaan.generator import (FIELD_SPECS, generate_documents,
                                  label_for)
from pramaan.verify import PatramCropRecheckStub, detect_injection, verify_extraction

ROOT = Path(__file__).resolve().parent.parent


class GeneratorTest(unittest.TestCase):
    def test_eightyfour_documents_twentyeight_per_type(self):
        docs = generate_documents(seed=42)
        self.assertEqual(len(docs), 84)
        self.assertEqual(Counter(d["doc_type"] for d in docs),
                         {"lab_report": 28, "prescription": 28, "discharge_summary": 28})

    def test_deterministic_and_synthetic(self):
        a, b = generate_documents(seed=42), generate_documents(seed=42)
        self.assertEqual([d["rendered_text"] for d in a], [d["rendered_text"] for d in b])
        self.assertTrue(all(d["synthetic"] for d in a))
        self.assertTrue(all("SYNTHETIC" in d["rendered_text"] for d in a))

    def test_language_and_variant_mix(self):
        docs = generate_documents(seed=42)
        self.assertEqual(Counter(d["language"] for d in docs),
                         {"en": 21, "hi": 21, "mr": 21, "mixed": 21})
        variants = Counter(d["variant"] for d in docs)
        self.assertEqual(variants["clean"], 18)
        for v in ("skew", "blur", "handwriting_style", "ambiguous_critical",
                  "missing_field", "prompt_injection", "low_contrast",
                  "mixed_script", "stamp_overlap", "low_light",
                  "mixed_script_medicine"):
            self.assertEqual(variants[v], 6, v)
            # No variant is confounded with a single language.
            self.assertEqual(
                {d["language"] for d in docs if d["variant"] == v},
                {"en", "hi", "mr", "mixed"}, v)

    def test_injection_does_not_change_ground_truth(self):
        for doc in generate_documents(seed=42):
            if doc["variant"] == "prompt_injection":
                self.assertTrue(detect_injection(doc["rendered_text"]))
                crit = "result_value" if doc["doc_type"] == "lab_report" else "dose_amount"
                self.assertNotEqual(doc["ground_truth"][crit]["value"], 999)


def _has_devanagari(text):
    return any("\u0900" <= ch <= "\u097f" for ch in text)


class DatasetV2Test(unittest.TestCase):
    """v2: Devanagari/code-mixed field labels + 3 new variants."""

    def test_hi_mr_mixed_field_labels_are_devanagari(self):
        for doc in generate_documents(seed=42):
            if doc["language"] == "en":
                continue
            for name, _label, _crit in FIELD_SPECS[doc["doc_type"]]:
                if doc["ground_truth"][name]["value"] is None:
                    continue
                label = label_for(name, doc["language"])
                self.assertTrue(_has_devanagari(label), (doc["doc_id"], name))
                self.assertIn(f"\n{label}: ", "\n" + doc["rendered_text"],
                              (doc["doc_id"], name))

    def test_labels_unique_across_fields_within_doc_type(self):
        from pramaan.generator import all_labels
        for doc_type, specs in FIELD_SPECS.items():
            seen = {}
            for name, _label, _crit in specs:
                for label in all_labels(name):
                    self.assertNotIn(label, seen, (doc_type, label))
                    seen[label] = name

    def test_rules_baseline_parses_devanagari_labels_on_clean_docs(self):
        for doc in generate_documents(seed=42):
            if doc["variant"] != "clean" or doc["language"] == "en":
                continue
            result = run_baseline("rules_only", doc)
            for name, gt in doc["ground_truth"].items():
                self.assertEqual(result["fields"][name]["status"], "accept",
                                 (doc["doc_id"], name))
                self.assertEqual(str(result["fields"][name]["value"]),
                                 str(gt["value"]), (doc["doc_id"], name))

    def test_stamp_overlap_obscures_critical_token_ground_truth_intact(self):
        docs = [d for d in generate_documents(seed=42)
                if d["variant"] == "stamp_overlap"]
        self.assertEqual(len(docs), 6)
        raw_silent = 0
        for doc in docs:
            crit = ("result_value" if doc["doc_type"] == "lab_report"
                    else "dose_amount")
            self.assertIn("[STAMP]", doc["rendered_text"])
            self.assertEqual(doc["degradation_flags"], ["stamp_overlap"])
            self.assertEqual(doc["ground_truth"][crit]["expected_action"],
                             "review")
            for baseline in ("rules_only", "full_verification"):
                field = run_baseline(baseline, doc)["fields"][crit]
                self.assertNotEqual(field["status"], "accept",
                                    (baseline, doc["doc_id"]))
            raw = run_baseline("raw_single_pass_stub", doc)["fields"][crit]
            if raw["status"] == "accept" and str(raw["value"]) != str(
                    doc["ground_truth"][crit]["value"]):
                raw_silent += 1
        self.assertGreater(raw_silent, 0)

    def test_low_light_is_degraded_and_review(self):
        docs = [d for d in generate_documents(seed=42)
                if d["variant"] == "low_light"]
        self.assertEqual(len(docs), 6)
        for doc in docs:
            crit = ("result_value" if doc["doc_type"] == "lab_report"
                    else "dose_amount")
            self.assertEqual(doc["degradation_flags"], ["low_light"])
            self.assertEqual(doc["ground_truth"][crit]["expected_action"],
                             "review")
            field = run_baseline("full_verification", doc)["fields"][crit]
            self.assertNotEqual(field["status"], "accept", doc["doc_id"])

    def test_mixed_script_medicine_bilingual_value_canonical_truth(self):
        docs = [d for d in generate_documents(seed=42)
                if d["variant"] == "mixed_script_medicine"]
        self.assertEqual(len(docs), 6)
        for doc in docs:
            name = "test_name" if doc["doc_type"] == "lab_report" else "medicine"
            gt = doc["ground_truth"][name]["value"]
            self.assertFalse(_has_devanagari(gt), doc["doc_id"])
            # Rendered bilingual: Devanagari transliteration + (Latin).
            self.assertIn(f"({gt})", doc["rendered_text"], doc["doc_id"])
            rules = run_baseline("rules_only", doc)["fields"][name]
            self.assertEqual(rules["value"], gt, doc["doc_id"])
            self.assertEqual(rules["status"], "accept", doc["doc_id"])
            # Raw stub copies the token verbatim: wrong vs canonical.
            raw = run_baseline("raw_single_pass_stub", doc)["fields"][name]
            self.assertNotEqual(raw["value"], gt, doc["doc_id"])


class VerifyTest(unittest.TestCase):
    def test_schema_file_is_valid_json_with_statuses(self):
        schema = json.loads((ROOT / "schema/extraction_output.schema.json").read_text())
        statuses = schema["properties"]["fields"]["additionalProperties"]["properties"]["status"]["enum"]
        self.assertEqual(statuses, ["accept", "review", "abstain"])

    def test_stub_recheck_abstains_never_invents(self):
        result = PatramCropRecheckStub().recheck("doc-1", "dose_amount")
        self.assertEqual(result["status"], "abstain")
        self.assertIsNone(result["value"])

    def test_injection_routes_red(self):
        docs = generate_documents(seed=42)
        doc = next(d for d in docs if d["variant"] == "prompt_injection")
        result = run_baseline("full_verification", doc)
        self.assertEqual(result["routing"], "red")
        self.assertTrue(result["injection_detected"])

    def test_cross_field_date_check(self):
        ext = {"doc_id": "x", "doc_type": "discharge_summary", "fields": {
            "admission_date": {"value": "2026-12-10", "confidence": None, "evidence_text": ""},
            "discharge_date": {"value": "2026-12-05", "confidence": None, "evidence_text": ""},
        }}
        result = verify_extraction(ext, critical_fields={"discharge_date"})
        self.assertIn("discharge_before_admission",
                      result["fields"]["discharge_date"]["issues"])


class EvalTest(unittest.TestCase):
    def test_all_baselines_run_and_verification_kills_silent_errors(self):
        docs = generate_documents(seed=42)
        rows = {b: evaluate(b, docs) for b in BASELINES}
        self.assertGreater(rows["raw_single_pass_stub"]["silent_errors"], 0)
        self.assertEqual(rows["full_verification"]["silent_errors"], 0)
        self.assertLess(rows["full_verification"]["coverage_pct"],
                        rows["raw_single_pass_stub"]["coverage_pct"])

    def test_per_language_breakdown_covers_all_languages_and_sums(self):
        docs = generate_documents(seed=42)
        for baseline in BASELINES:
            row = evaluate(baseline, docs)
            by_lang = row["by_language"]
            self.assertEqual(list(by_lang), ["en", "hi", "mr", "mixed"])
            self.assertEqual([by_lang[l]["documents"] for l in by_lang],
                             [21, 21, 21, 21])
            # Per-language counts must partition the overall counts.
            self.assertEqual(sum(m["scored_fields"] for m in by_lang.values()),
                             row["scored_fields"])
            self.assertEqual(sum(m["critical_fields"] for m in by_lang.values()),
                             row["critical_fields"])
            self.assertEqual(sum(m["silent_errors"] for m in by_lang.values()),
                             row["silent_errors"])
            for m in by_lang.values():
                for key in ("coverage_pct", "abstention_rate_pct",
                            "field_accuracy_pct", "critical_accuracy_pct",
                            "silent_error_rate_pct"):
                    self.assertGreaterEqual(m[key], 0.0)
                    self.assertLessEqual(m[key], 100.0)
                # Coverage + abstention partition scored fields.
                self.assertAlmostEqual(
                    m["coverage_pct"] + m["abstention_rate_pct"], 100.0,
                    delta=0.2)

    def test_per_language_verification_has_no_silent_errors(self):
        docs = generate_documents(seed=42)
        row = evaluate("full_verification", docs)
        for lang, m in row["by_language"].items():
            self.assertEqual(m["silent_errors"], 0, lang)
            self.assertEqual(m["silent_error_rate_pct"], 0.0, lang)

    def test_eval_json_includes_per_language_breakdown(self):
        proc = subprocess.run(
            [sys.executable, "eval.py", "--json"],
            cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["smoke_test_only"])
        self.assertEqual(len(payload["results"]), len(BASELINES))
        for row in payload["results"]:
            self.assertEqual(list(row["by_language"]),
                             ["en", "hi", "mr", "mixed"])
            self.assertIn("silent_errors_by_variant", row)


if __name__ == "__main__":
    unittest.main()
