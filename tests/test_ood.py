"""OOD probe tests:  python3 -m unittest tests.test_ood -v

Covers count, determinism, schema parity with the main dataset,
variant coverage, and the missing-critical-field abstain case.
"""
import json
import re
import unittest
from collections import Counter
from pathlib import Path

from pramaan.generator import FIELD_SPECS
from pramaan.ood import (OOD_SEED, OOD_VARIANTS, generate_ood_documents,
                            load_ood_documents, score_ood,
                            to_devanagari_numerals, verification_inputs)

ROOT = Path(__file__).resolve().parent.parent
MAIN_KEYS = {"doc_id", "doc_type", "language", "variant", "synthetic",
             "degradation_flags", "missing_field", "ground_truth",
             "rendered_text", "rendered_html"}


class OodSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = generate_ood_documents(seed=OOD_SEED)

    def test_count_is_16(self):
        self.assertEqual(len(self.docs), 16)
        self.assertEqual(len({d["doc_id"] for d in self.docs}), 16)

    def test_deterministic_and_distinct_from_main(self):
        again = generate_ood_documents(seed=OOD_SEED)
        self.assertEqual(self.docs, again)
        main_ids = set()
        with (ROOT / "data" / "documents.jsonl").open(
                encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    main_ids.add(json.loads(line)["doc_id"])
        self.assertTrue(main_ids.isdisjoint(
            d["doc_id"] for d in self.docs))
        self.assertTrue(all(d["doc_id"].startswith("ood-")
                            for d in self.docs))
        self.assertTrue(all(
            d["ground_truth"]["patient_code"]["value"].startswith(
                "SYN-OOD-") for d in self.docs))

    def test_schema_keys_match_main_plus_ood_tags(self):
        for doc in self.docs:
            self.assertTrue(MAIN_KEYS <= set(doc), doc["doc_id"])
            self.assertTrue(doc["synthetic"])
            self.assertTrue(doc["ood"])
            self.assertEqual(doc["seed"], 43)
            self.assertIn(doc["ood_variant"], OOD_VARIANTS)
            self.assertEqual(doc["variant"], f"ood_{doc['ood_variant']}")
            self.assertEqual(doc["variant_tags"],
                             ["ood", "held_out", doc["ood_variant"]])
            # Leakage guard is explicit on every doc.
            self.assertEqual(
                doc["rendered_text_role"],
                "rendering_source_only_not_verification_input")
            self.assertEqual(doc["verification_input"],
                             "rendered_image_only")
            self.assertIn("SYNTHETIC", doc["rendered_text"])
            # All main-schema fields present in ground truth, same shape.
            for name, _label, critical in FIELD_SPECS[doc["doc_type"]]:
                field = doc["ground_truth"][name]
                self.assertEqual(set(field),
                                 {"value", "critical", "expected_action"})
                self.assertEqual(field["critical"], critical)
            for field in doc["ground_truth"].values():
                self.assertEqual(set(field),
                                 {"value", "critical", "expected_action"})

    def test_variant_coverage_two_each(self):
        self.assertEqual(Counter(d["ood_variant"] for d in self.docs),
                         {v: 2 for v in OOD_VARIANTS})
        self.assertEqual(set(OOD_VARIANTS), {
            "devanagari_numerals", "dd_mm_yyyy_dates",
            "brand_name_medicine", "two_medicines_one_prescription",
            "abbreviations_tab_bd_hs", "multi_row_medicine_table",
            "missing_critical_field", "free_text_diagnosis"})

    def test_missing_critical_field_present_and_abstain(self):
        missing = [d for d in self.docs
                   if d["ood_variant"] == "missing_critical_field"]
        self.assertEqual(len(missing), 2)
        self.assertEqual({d["missing_field"] for d in missing},
                         {"dose_amount", "result_value"})
        for doc in missing:
            field = doc["ground_truth"][doc["missing_field"]]
            self.assertTrue(field["critical"], doc["doc_id"])
            self.assertIsNone(field["value"])
            self.assertEqual(field["expected_action"], "abstain")

    def test_variant_surface_forms(self):
        by_variant = {}
        for doc in self.docs:
            by_variant.setdefault(doc["ood_variant"], []).append(doc)

        for doc in by_variant["devanagari_numerals"]:
            self.assertRegex(doc["rendered_text"], r"[०-९]")
        self.assertIn("५००", by_variant["devanagari_numerals"][0]
                      ["rendered_text"])
        self.assertEqual(to_devanagari_numerals(12.5), "१२.५")

        for doc in by_variant["dd_mm_yyyy_dates"]:
            self.assertRegex(doc["rendered_text"],
                             r"\b\d{2}/\d{2}/2026\b")
            for name, field in doc["ground_truth"].items():
                if name.endswith("_date"):
                    self.assertRegex(field["value"],
                                     r"^2026-12-\d{2}$")

        brands = {"Crocin": "Paracetamol", "Glycomet": "Metformin"}
        for doc in by_variant["brand_name_medicine"]:
            generic = doc["ground_truth"]["medicine"]["value"]
            brand = next(b for b, g in brands.items() if g == generic)
            self.assertIn(brand, doc["rendered_text"])
            self.assertNotIn(generic, doc["rendered_text"])

        for doc in by_variant["two_medicines_one_prescription"]:
            self.assertIn("medicine_2", doc["ground_truth"])
            self.assertIn("dose_amount_2", doc["ground_truth"])
            self.assertIn("Medicine 2:", doc["rendered_text"])

        abbr_text = "\n".join(
            d["rendered_text"]
            for d in by_variant["abbreviations_tab_bd_hs"])
        for token in ("Tab.", "BD", "HS"):
            self.assertIn(token, abbr_text)
        self.assertEqual(
            {d["ground_truth"]["frequency"]["value"]
             for d in by_variant["abbreviations_tab_bd_hs"]},
            {"1-0-1", "0-0-1"})

        for doc in by_variant["multi_row_medicine_table"]:
            self.assertIn("medicine_3", doc["ground_truth"])
            rows = [ln for ln in doc["rendered_text"].splitlines()
                    if " | " in ln]
            self.assertEqual(len(rows), 4)  # header + 3 medicine rows

        for doc in by_variant["free_text_diagnosis"]:
            self.assertEqual(doc["doc_type"], "discharge_summary")
            diagnosis = doc["ground_truth"]["diagnosis"]["value"]
            self.assertIn(diagnosis, doc["rendered_text"])
            self.assertNotIn(f"Diagnosis: {diagnosis}",
                             doc["rendered_text"])

    def test_generated_file_matches_generator(self):
        on_disk = load_ood_documents()
        self.assertEqual(on_disk, self.docs)

    def test_verification_inputs_do_not_leak(self):
        for doc in self.docs:
            inputs = verification_inputs(doc)
            self.assertNotIn("rendered_text", inputs)
            self.assertNotIn("ground_truth", inputs)
            self.assertNotIn("ood_notes", inputs)


class OodScorerTest(unittest.TestCase):
    def test_score_ood_reported_separately(self):
        docs = generate_ood_documents(seed=OOD_SEED)
        perfect = {d["doc_id"]: {name: f["value"] for name, f in
                                 d["ground_truth"].items()}
                   for d in docs}
        report = score_ood(docs, perfect)
        self.assertFalse(report["headline_included"])
        self.assertEqual(report["ood"]["overall"]["field_accuracy"], 1.0)
        self.assertEqual(report["ood"]["overall"]["critical_accuracy"],
                         1.0)
        self.assertEqual(
            report["ood"]["overall"]["missing_critical_guessed"], 0)
        self.assertEqual(set(report["ood"]["by_variant"]),
                         set(OOD_VARIANTS))

    def test_guessing_missing_critical_is_flagged(self):
        docs = generate_ood_documents(seed=OOD_SEED)
        predictions = {}
        for doc in docs:
            if doc["missing_field"]:
                predictions[doc["doc_id"]] = {doc["missing_field"]: 999}
        report = score_ood(docs, predictions)
        self.assertEqual(
            report["ood"]["overall"]["missing_critical_guessed"], 2)
        self.assertEqual(
            report["ood"]["by_variant"]["missing_critical_field"]
            ["missing_critical_guessed"], 2)


if __name__ == "__main__":
    unittest.main()
