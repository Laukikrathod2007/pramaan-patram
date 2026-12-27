"""Integration tests for OCR verification in the full pipeline."""
import unittest

from pramaan.verify import verify_extraction


class OCRIntegrationTest(unittest.TestCase):
    """Test OCR checks integrated into verify_extraction()."""
    
    def test_ocr_agreement_check_runs(self):
        """When Patram and OCR agree, check runs and agrees."""
        extraction = {
            "doc_id": "test-agree",
            "doc_type": "prescription",
            "fields": {
                "medicine": {"value": "Amlodipine", "status": "accept", "confidence": 0.99,
                           "evidence_text": "Medicine: Amlodipine"},
                "dose_amount": {"value": 5, "status": "accept", "confidence": 0.99,
                              "evidence_text": "Dose: 5 mg"},
                "dose_unit": {"value": "mg", "status": "accept", "confidence": 0.99,
                            "evidence_text": "Unit: mg"},
                "frequency": {"value": "1-0-0", "status": "accept", "confidence": 0.99,
                            "evidence_text": "Frequency: 1-0-0"},
            }
        }
        
        result = verify_extraction(
            extraction,
            critical_fields={"medicine", "dose_amount", "dose_unit", "frequency"},
            ocr_text="Amlodipine 5 mg once daily"
        )
        
        dose = result["fields"]["dose_amount"]
        self.assertIn("ocr_check", dose)
        self.assertEqual(dose["ocr_check"]["comparison_status"], "agree")
        self.assertEqual(dose["ocr_check"]["ocr_value"], 5)
    
    def test_ocr_disagreement_adds_to_issues(self):
        """When Patram and OCR disagree, ocr_disagreement added to issues."""
        extraction = {
            "doc_id": "test-disagree-ood-01",
            "doc_type": "prescription",
            "fields": {
                "medicine": {"value": "Amlodipine", "status": "accept", "confidence": 0.99,
                           "evidence_text": "Medicine: Amlodipine"},
                # Using 4 mg which is in formulary range (2.5-10 mg for Amlodipine)
                "dose_amount": {"value": 4, "status": "accept", "confidence": 0.99,
                              "evidence_text": "Dose: 4"},
                "dose_unit": {"value": "mg", "status": "accept", "confidence": 0.99,
                            "evidence_text": "Unit: mg"},
                "frequency": {"value": "1-0-0", "status": "accept", "confidence": 0.99,
                            "evidence_text": "Frequency: 1-0-0"},
            }
        }
        
        # OCR reads 5 but Patram read 4 - both in formulary range
        result = verify_extraction(
            extraction,
            critical_fields={"medicine", "dose_amount", "dose_unit", "frequency"},
            ocr_text="Amlodipine 5 mg"
        )
        
        dose = result["fields"]["dose_amount"]
        self.assertIn("ocr_disagreement", dose["issues"])
        self.assertEqual(dose["ocr_check"]["comparison_status"], "disagree")
        self.assertEqual(dose["ocr_check"]["ocr_value"], 5)
        # Status will be review due to OCR disagreement
        self.assertEqual(dose["status"], "review")
    
    def test_no_ocr_text_no_check(self):
        """Without OCR text, no comparison happens."""
        extraction = {
            "doc_id": "test-no-ocr",
            "doc_type": "prescription",
            "fields": {
                "medicine": {"value": "Amlodipine", "status": "accept", "confidence": 0.99,
                           "evidence_text": "Medicine: Amlodipine"},
                "dose_amount": {"value": 5, "status": "accept", "confidence": 0.99,
                              "evidence_text": "Dose: 5 mg"},
                "dose_unit": {"value": "mg", "status": "accept", "confidence": 0.99,
                            "evidence_text": "Unit: mg"},
                "frequency": {"value": "1-0-0", "status": "accept", "confidence": 0.99,
                            "evidence_text": "Frequency: 1-0-0"},
            }
        }
        
        result = verify_extraction(
            extraction,
            critical_fields={"medicine", "dose_amount", "dose_unit", "frequency"}
            # No ocr_text parameter
        )
        
        dose = result["fields"]["dose_amount"]
        self.assertNotIn("ocr_check", dose)  # No OCR check performed
    
    def test_abstained_dose_not_checked(self):
        """Abstained doses show OCR check as not_applicable."""
        extraction = {
            "doc_id": "test-abstain",
            "doc_type": "prescription",
            "fields": {
                "medicine": {"value": "Amlodipine", "status": "accept", "confidence": 0.99,
                           "evidence_text": "Medicine: Amlodipine"},
                "dose_amount": {"value": None, "status": "abstain", "confidence": None},
                "dose_unit": {"value": "mg", "status": "accept", "confidence": 0.99,
                            "evidence_text": "Unit: mg"},
                "frequency": {"value": "1-0-0", "status": "accept", "confidence": 0.99,
                            "evidence_text": "Frequency: 1-0-0"},
            }
        }
        
        result = verify_extraction(
            extraction,
            critical_fields={"medicine", "dose_amount", "dose_unit", "frequency"},
            ocr_text="Amlodipine 5 mg"
        )
        
        dose = result["fields"]["dose_amount"]
        self.assertEqual(dose["status"], "abstain")  # Still abstain
        # OCR check ran but marked not_applicable
        self.assertIn("ocr_check", dose)
        self.assertEqual(dose["ocr_check"]["comparison_status"], "not_applicable")


if __name__ == "__main__":
    unittest.main()
