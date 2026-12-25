"""Full-run / OOD packaging tests for kaggle_smoke.py.

python3 -m unittest tests.test_kaggle_full -v

Covers: --n covering a whole dataset picks every document (84 main,
16 OOD), requested_fields default is the unchanged FIELD_SPECS schema,
extra medicine rows are requested uniformly (no ground-truth oracle),
score() treats an unrequested ground-truth field as abstention instead
of crashing, and the pre-rendered OOD images + manifest are intact.
No GPU, token, or font needed.
"""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import analyze_results  # noqa: E402
import kaggle_smoke  # noqa: E402
from pramaan.generator import FIELD_SPECS  # noqa: E402

MAIN = kaggle_smoke.load_documents(ROOT / "data" / "documents.jsonl")
OOD = kaggle_smoke.load_documents(ROOT / "data" / "ood_documents.jsonl")


class PickAllTest(unittest.TestCase):
    def test_n84_picks_all_main_docs(self):
        picked = kaggle_smoke.pick_documents(MAIN, 84)
        self.assertEqual(len(picked), 84)
        self.assertEqual({d["doc_id"] for d in picked},
                         {d["doc_id"] for d in MAIN})

    def test_n16_picks_all_ood_docs(self):
        picked = kaggle_smoke.pick_documents(OOD, 16)
        self.assertEqual(len(picked), 16)
        self.assertEqual({d["doc_id"] for d in picked},
                         {d["doc_id"] for d in OOD})


class RequestedFieldsTest(unittest.TestCase):
    def test_default_is_unchanged_field_specs(self):
        for doc in MAIN + OOD:
            names, critical = kaggle_smoke.requested_fields(doc)
            self.assertEqual(
                names, [n for n, _l, _c in FIELD_SPECS[doc["doc_type"]]])
            self.assertEqual(
                critical,
                {n for n, _l, c in FIELD_SPECS[doc["doc_type"]] if c})

    def test_extra_rows_uniform_for_every_prescription(self):
        # Same requested schema whether or not the doc actually has a
        # second/third medicine: no per-document oracle.
        schemas = set()
        for doc in OOD:
            if doc["doc_type"] != "prescription":
                continue
            names, critical = kaggle_smoke.requested_fields(doc, 2)
            schemas.add(tuple(names))
            for extra in ("medicine_2", "dose_amount_2", "dose_unit_2",
                          "frequency_2", "medicine_3", "dose_amount_3",
                          "dose_unit_3", "frequency_3"):
                self.assertIn(extra, names)
                self.assertIn(extra, critical)
            self.assertNotIn("duration_days_2", critical)
            # Every OOD ground-truth field is requestable.
            self.assertTrue(set(doc["ground_truth"]) <= set(names),
                            doc["doc_id"])
        self.assertEqual(len(schemas), 1)

    def test_extra_rows_do_not_touch_other_doc_types(self):
        for doc in OOD:
            if doc["doc_type"] == "prescription":
                continue
            names, _ = kaggle_smoke.requested_fields(doc, 2)
            self.assertEqual(
                names, [n for n, _l, _c in FIELD_SPECS[doc["doc_type"]]])


class ScoreGuardTest(unittest.TestCase):
    def test_unrequested_ground_truth_field_abstains_not_crashes(self):
        doc = next(d for d in OOD if "medicine_2" in d["ground_truth"])
        row = {"ground_truth": doc["ground_truth"],
               "verified_fields": {}}  # nothing verified at all
        metrics = kaggle_smoke.score([row])
        self.assertEqual(metrics["coverage_pct"], 0.0)
        self.assertEqual(metrics["silent_errors"], 0)
        self.assertGreater(metrics["scored_fields"], 0)


class ScoreAbsentFieldTest(unittest.TestCase):
    """Absent (ground-truth null) fields: hallucinated accepts must be
    visible in score() without entering coverage/silent denominators."""

    ROW = {
        "ground_truth": {
            "dose": {"value": 5, "critical": True},
            "medicine_2": {"value": None, "critical": True},
            "note": {"value": None, "critical": False},
            "extra_note": {"value": None, "critical": False},
        },
        "verified_fields": {
            "dose": {"status": "accept", "value": 5},
            # Hallucinated critical absent field, accepted:
            "medicine_2": {"status": "accept", "value": "InventedDrug"},
            # Absent but only flagged for review: not an accepted hallucination.
            "note": {"status": "review", "value": "maybe"},
            # extra_note never verified: counts absent, not accepted.
        },
    }

    def test_hallucinated_absent_critical_is_counted_separately(self):
        m = kaggle_smoke.score([self.ROW])
        self.assertEqual(m["absent_fields"], 3)
        self.assertEqual(m["absent_accepted"], 1)
        self.assertEqual(m["critical_absent_fields"], 1)
        self.assertEqual(m["critical_absent_accepted"], 1)
        self.assertEqual(m["hallucination_rate_pct"], 33.3)

    def test_absent_fields_do_not_enter_headline_denominators(self):
        m = kaggle_smoke.score([self.ROW])
        # Only the one present field is scored/critical; the accepted
        # hallucination neither inflates coverage nor the silent rate.
        self.assertEqual(m["scored_fields"], 1)
        self.assertEqual(m["critical_fields"], 1)
        self.assertEqual(m["coverage_pct"], 100.0)
        self.assertEqual(m["silent_errors"], 0)
        self.assertEqual(m["silent_error_rate_pct"], 0.0)

    def test_no_absent_fields_rate_is_none_not_zero(self):
        row = {"ground_truth": {"dose": {"value": 5, "critical": True}},
               "verified_fields": {"dose": {"status": "abstain",
                                             "value": None}}}
        m = kaggle_smoke.score([row])
        self.assertEqual((m["absent_fields"], m["absent_accepted"],
                          m["critical_absent_fields"],
                          m["critical_absent_accepted"]), (0, 0, 0, 0))
        self.assertIsNone(m["hallucination_rate_pct"])

    def test_analyze_results_agrees_with_score_on_absent_counts(self):
        overall, _breakdowns, _silent = analyze_results.score_rows(
            [self.ROW], lambda r: (r["verified_fields"], None))
        m = kaggle_smoke.score([self.ROW])
        for key in ("absent_fields", "absent_accepted",
                    "critical_absent_fields", "critical_absent_accepted",
                    "hallucination_rate_pct"):
            self.assertEqual(overall[key], m[key], key)
        # Legacy analyze naming stays in sync with the score() naming.
        self.assertEqual(overall["absent_critical_fields"],
                         m["critical_absent_fields"])
        self.assertEqual(overall["absent_critical_accepted"],
                         m["critical_absent_accepted"])

    def test_analyze_warns_when_embedded_absent_counts_disagree(self):
        data = {"rows": [{**self.ROW, "doc_id": "d1"}],
                "metrics": {"absent_accepted": 0,
                            "critical_absent_accepted": 0}}
        report = analyze_results.analyze(data, reverify=False)
        joined = "\n".join(report["warnings"])
        self.assertIn("embedded metrics disagree", joined)
        self.assertIn("absent_accepted", joined)
        self.assertIn("critical_absent_accepted", joined)


class OodImagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(
            (ROOT / "data" / "ood_images" / "manifest.json")
            .read_text(encoding="utf-8"))

    def test_manifest_covers_all_ood_docs(self):
        self.assertEqual(self.manifest["count"], 16)
        self.assertEqual(self.manifest["source"], "ood_documents.jsonl")
        self.assertEqual([e["doc_id"] for e in self.manifest["images"]],
                         [d["doc_id"] for d in OOD])
        for entry in self.manifest["images"]:
            self.assertIn("devanagari=NotoSansDevanagari", entry["font"])

    def test_files_are_real_pngs_matching_manifest(self):
        for entry in self.manifest["images"]:
            path = ROOT / "data" / "ood_images" / entry["file"]
            data = path.read_bytes()
            self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"),
                            entry["file"])
            self.assertEqual(len(data), entry["bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(),
                             entry["sha256"])

    def test_prerendered_image_loads_for_ood(self):
        result = kaggle_smoke.prerendered_image(
            OOD[0], ROOT / "data" / "ood_images")
        self.assertIsNotNone(result)
        image, path = result
        self.assertEqual(path.name, "ood-01.png")
        self.assertGreaterEqual(image.width, 1100)


if __name__ == "__main__":
    unittest.main()
