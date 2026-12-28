"""Tests for OCR dose verification (pramaan/ocr_check.py)."""
import unittest

from pramaan.ocr_check import (
    KNOWN_CASES,
    apply_ocr_check_to_field,
    compare_dose_values,
    dose_line_values,
    extract_dose_from_text,
    normalize_devanagari,
)


class DevanagariNormalizationTest(unittest.TestCase):
    def test_converts_devanagari_to_ascii(self):
        self.assertEqual(normalize_devanagari("५००"), "500")
        self.assertEqual(normalize_devanagari("४००"), "400")
        self.assertEqual(normalize_devanagari("१०"), "10")
    
    def test_leaves_ascii_unchanged(self):
        self.assertEqual(normalize_devanagari("500"), "500")
        self.assertEqual(normalize_devanagari("40 mg"), "40 mg")


class DoseExtractionTest(unittest.TestCase):
    def test_extracts_simple_dose(self):
        doses = extract_dose_from_text("Dose: 500 mg")
        self.assertEqual(doses, [500])
    
    def test_extracts_devanagari_dose(self):
        doses = extract_dose_from_text("खुराक: ५०० mg")
        self.assertEqual(doses, [500])
    
    def test_extracts_multiple_doses(self):
        doses = extract_dose_from_text("Medicine 1: 500 mg, Medicine 2: 250 mg")
        self.assertIn(500, doses)
        self.assertIn(250, doses)
    
    def test_decimal_dose(self):
        doses = extract_dose_from_text("Dose: 2.5 mg")
        self.assertEqual(doses, [2.5])
    
    def test_filters_implausible_values(self):
        # Should ignore year 2026, phone numbers, etc.
        doses = extract_dose_from_text("Date: 2026-12-20, Phone: 12345")
        # 2026 and 12345 are both outside plausible dose range
        self.assertEqual(len([d for d in doses if d < 10000]), len(doses))
    
    def test_empty_text_returns_empty(self):
        self.assertEqual(extract_dose_from_text(""), [])
        self.assertEqual(extract_dose_from_text(None), [])


class DoseComparisonTest(unittest.TestCase):
    def test_exact_match_agrees(self):
        result = compare_dose_values(
            patram_value=500,
            ocr_text="500 mg"
        )
        self.assertEqual(result["comparison_status"], "agree")
        self.assertEqual(result["ocr_value"], 500)
        self.assertTrue(result["comparison_available"])
    
    def test_disagreement_flagged(self):
        result = compare_dose_values(
            patram_value=400,
            ocr_text="५००"  # 500 in Devanagari
        )
        self.assertEqual(result["comparison_status"], "disagree")
        self.assertEqual(result["ocr_value"], 500)
        self.assertTrue(result["comparison_available"])
        self.assertIn("400", result["disagreement_reason"])
        self.assertIn("500", result["disagreement_reason"])
    
    def test_no_ocr_text_unavailable(self):
        result = compare_dose_values(
            patram_value=500,
            ocr_text=None
        )
        self.assertEqual(result["comparison_status"], "unavailable")
        self.assertFalse(result["comparison_available"])
    
    def test_no_patram_value_unavailable(self):
        result = compare_dose_values(
            patram_value=None,
            ocr_text="500 mg"
        )
        self.assertEqual(result["comparison_status"], "unavailable")
    
    def test_ocr_unreadable(self):
        result = compare_dose_values(
            patram_value=500,
            ocr_text="xyz abc"  # No numbers
        )
        self.assertEqual(result["comparison_status"], "unreadable")
        self.assertFalse(result["comparison_available"])
    
    def test_multi_row_ambiguous(self):
        result = compare_dose_values(
            patram_value=500,
            ocr_text="Medicine 1: 500 mg, Medicine 2: 250 mg",
            is_multi_row=True
        )
        self.assertEqual(result["comparison_status"], "ambiguous_row")
        self.assertIsInstance(result["ocr_value"], list)


class KnownCasesRegressionTest(unittest.TestCase):
    """Test against the 4 regression fixtures from the handoff."""
    
    def test_ood_01_disagreement(self):
        """ood-01: Patram 400 vs OCR 500 (Devanagari) should disagree."""
        case = KNOWN_CASES["ood-01"]
        result = compare_dose_values(
            patram_value=case["patram_value"],
            ocr_text=case["ocr_text"]
        )
        self.assertEqual(result["comparison_status"], case["expected_status"])
        self.assertEqual(result["ocr_value"], 500)
        self.assertTrue(result["comparison_available"])
    
    def test_prescription_02_disagreement(self):
        """prescription-02: Patram correct 10, OCR wrong 40."""
        case = KNOWN_CASES["prescription-02"]
        result = compare_dose_values(
            patram_value=case["patram_value"],
            ocr_text=case["ocr_text"]
        )
        self.assertEqual(result["comparison_status"], case["expected_status"])
        self.assertEqual(result["ocr_value"], 40)
    
    def test_prescription_14_disagreement(self):
        """prescription-14: Same as prescription-02."""
        case = KNOWN_CASES["prescription-14"]
        result = compare_dose_values(
            patram_value=case["patram_value"],
            ocr_text=case["ocr_text"]
        )
        self.assertEqual(result["comparison_status"], case["expected_status"])
    
    def test_prescription_17_disagreement(self):
        """prescription-17: Patram correct 10, OCR failed read 0."""
        case = KNOWN_CASES["prescription-17"]
        result = compare_dose_values(
            patram_value=case["patram_value"],
            ocr_text=case["ocr_text"]
        )
        self.assertEqual(result["comparison_status"], case["expected_status"])


class FieldIntegrationTest(unittest.TestCase):
    def test_applies_check_to_accepted_dose(self):
        field = {
            "value": 500,
            "status": "accept",
            "confidence": 0.99,
            "evidence_text": "Dose: 500 mg"
        }
        updated = apply_ocr_check_to_field(
            field_data=field,
            field_name="dose_amount",
            ocr_text="500 mg"
        )
        self.assertIn("ocr_check", updated)
        self.assertEqual(updated["ocr_check"]["comparison_status"], "agree")
        self.assertEqual(updated["status"], "accept")  # Still accepted
    
    def test_downgrades_on_disagreement(self):
        field = {
            "value": 400,
            "status": "accept",
            "confidence": 0.99,
            "evidence_text": "Dose: 400 mg"
        }
        updated = apply_ocr_check_to_field(
            field_data=field,
            field_name="dose_amount",
            ocr_text="५०० mg"  # 500 in Devanagari
        )
        self.assertEqual(updated["status"], "review")  # Downgraded!
        self.assertIn("ocr_disagreement", updated["issues"])
        self.assertEqual(updated["ocr_check"]["comparison_status"], "disagree")
    
    def test_skips_non_dose_fields(self):
        field = {
            "value": "Metformin",
            "status": "accept",
            "confidence": 0.99
        }
        updated = apply_ocr_check_to_field(
            field_data=field,
            field_name="medicine",
            ocr_text="Metformin 500 mg"
        )
        # Should return field unchanged (no OCR check for medicine field)
        self.assertEqual(updated, field)
    
    def test_skips_already_abstained_doses(self):
        field = {
            "value": None,
            "status": "abstain",
            "confidence": None
        }
        updated = apply_ocr_check_to_field(
            field_data=field,
            field_name="dose_amount",
            ocr_text="500 mg"
        )
        self.assertEqual(updated["status"], "abstain")  # Still abstain
        self.assertIn("ocr_check", updated)
        self.assertEqual(updated["ocr_check"]["comparison_status"], "not_applicable")


class OcrRowBindingTest(unittest.TestCase):
    """A dose from a different medicine row must stay inert."""

    def _field(self, value=500, status="accept"):
        return {"value": value, "status": status, "confidence": 0.99,
                "evidence_text": f"खुराक: {value} mg"}

    def test_multi_row_single_ocr_dose_is_ambiguous(self):
        updated = apply_ocr_check_to_field(
            field_data=self._field(), field_name="dose_amount",
            ocr_text="खुराक: ४०० mg", is_multi_row=True)
        self.assertEqual(updated["status"], "accept")
        self.assertEqual(updated["ocr_check"]["comparison_status"], "ambiguous_row")

    def test_single_row_disagreement_still_downgrades(self):
        updated = apply_ocr_check_to_field(
            field_data=self._field(value=400), field_name="dose_amount",
            ocr_text="खुराक: ५०० mg")
        self.assertEqual(updated["status"], "review")

    def test_dose_line_values_only_accept_explicit_label_lines(self):
        self.assertEqual(dose_line_values("खुराक: ५००\nमात्रा: 250"), ["500", "250"])
        self.assertEqual(dose_line_values("SYN-01\n2026-12-20\nखुराक 500 mg"), [])
        self.assertEqual(dose_line_values("खुराक: 500\nखुराक: 250"), ["500", "250"])


if __name__ == "__main__":
    unittest.main()
