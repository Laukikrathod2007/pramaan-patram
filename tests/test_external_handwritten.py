"""Offline tests for the external handwritten-holdout label builder."""
import unittest

from prepare_external_handwritten import build_label, parse_ground_truth

SAMPLE_SINGLE = ("<s_ocr> doctor_name: Dr. C. Rossi clinic_name: City Health Clinic "
                 "clinic_address: 45 Oak Ave. patient_name: Aisha Khan patient_age: 73 "
                 "date: 2024-12-16 medications: - Prednisone 25 mg - After meals "
                 "signature: Dr. C. Rossi </s>")
SAMPLE_MULTI = ("<s_ocr> doctor_name: Dr. M. Lee patient_name: Wei Li patient_age: 41 "
                "date: 2024-12-16 medications: - Metformin 250 mg - After meals "
                "- Amlodipine 5 mg - At bedtime signature: Dr. M. Lee </s>")


class ParseGroundTruthTest(unittest.TestCase):
    def test_single_row_fields_and_medication(self):
        parsed = parse_ground_truth(SAMPLE_SINGLE)
        self.assertEqual(parsed["fields"]["date"], "2024-12-16")
        self.assertEqual(parsed["fields"]["patient_age"], "73")
        self.assertEqual(len(parsed["medications"]), 1)
        row = parsed["medications"][0]
        self.assertEqual(row["medicine"], "Prednisone")
        self.assertEqual(row["dose_amount"], 25)
        self.assertEqual(row["dose_unit"], "mg")
        self.assertEqual(row["frequency"], "After meals")

    def test_multi_rows_parsed_in_order(self):
        parsed = parse_ground_truth(SAMPLE_MULTI)
        self.assertEqual([r["medicine"] for r in parsed["medications"]],
                         ["Metformin", "Amlodipine"])
        self.assertEqual(parsed["medications"][1]["dose_amount"], 5)
        self.assertEqual(parsed["medications"][1]["frequency"], "At bedtime")

    def test_decimal_dose_stays_numeric(self):
        parsed = parse_ground_truth("medications: - Metformin 2.5 mg - Once daily")
        self.assertEqual(parsed["medications"][0]["dose_amount"], 2.5)


class BuildLabelTest(unittest.TestCase):
    PROV = {"source_dataset": "unit-test", "source_revision": "deadbeef"}

    def _label(self, text):
        return build_label("00006", "test", parse_ground_truth(text), self.PROV)

    def test_absent_fields_encode_as_abstain(self):
        label = self._label(SAMPLE_SINGLE)
        truth = label["ground_truth"]
        self.assertEqual(truth["patient_code"]["value"], None)
        self.assertEqual(truth["patient_code"]["expected_action"], "abstain")
        self.assertEqual(truth["duration_days"]["value"], None)
        self.assertEqual(truth["duration_days"]["expected_action"], "abstain")
        self.assertEqual(truth["prescription_date"]["value"], "2024-12-16")

    def test_criticality_matches_internal_prescription_schema(self):
        truth = self._label(SAMPLE_SINGLE)["ground_truth"]
        self.assertTrue(truth["medicine"]["critical"])
        self.assertTrue(truth["dose_amount"]["critical"])
        self.assertTrue(truth["dose_unit"]["critical"])
        self.assertTrue(truth["frequency"]["critical"])
        self.assertFalse(truth["patient_code"]["critical"])
        self.assertFalse(truth["prescription_date"]["critical"])

    def test_extra_rows_use_suffixed_fields(self):
        truth = self._label(SAMPLE_MULTI)["ground_truth"]
        for key in ("medicine_2", "dose_amount_2", "dose_unit_2", "frequency_2"):
            self.assertIn(key, truth)
            self.assertTrue(truth[key]["critical"])
        self.assertEqual(truth["dose_amount_2"]["value"], 5)
        self.assertEqual(truth["medicine"]["value"], "Metformin")

    def test_provenance_and_variant_recorded(self):
        label = self._label(SAMPLE_SINGLE)
        self.assertEqual(label["variant"], "external_handwriting_synthetic")
        self.assertTrue(label["synthetic"])
        self.assertTrue(label["external"])
        self.assertEqual(label["provenance"]["source_revision"], "deadbeef")
        self.assertEqual(label["provenance"]["image_file"],
                         "test/images/prescription_00006.png")


if __name__ == "__main__":
    unittest.main()
