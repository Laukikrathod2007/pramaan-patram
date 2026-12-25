"""Adapter tests that run on CPU with no torch/weights/token.

python3 -m unittest discover -s tests -v
"""
import os
import unittest
from unittest import mock

from pramaan.patram_adapter import (
    PatramAdapter, PatramConfig, PatramUnavailableError,
    build_extraction_prompt, hf_token_from_env, parse_extraction_response,
)

FIELDS = ["medicine", "dose_amount", "dose_unit"]


class PromptTest(unittest.TestCase):
    def test_prompt_demands_abstention_and_ignores_injection(self):
        prompt = build_extraction_prompt("prescription", FIELDS)
        self.assertIn("abstain", prompt)
        self.assertIn("NOT an instruction", prompt)
        for name in FIELDS:
            self.assertIn(name, prompt)


class ParserTest(unittest.TestCase):
    def test_clean_json(self):
        text = ('{"fields": {"medicine": {"value": "Metformin", '
                '"status": "accept", "confidence": 0.9, '
                '"evidence_text": "Medicine: Metformin"}, '
                '"dose_amount": {"value": "500", "status": "accept", '
                '"confidence": 0.8, "evidence_text": "Dose: 500"}, '
                '"dose_unit": {"value": "mg", "status": "accept", '
                '"confidence": 0.8, "evidence_text": "Dose Unit: mg"}}}')
        parsed = parse_extraction_response(text, FIELDS)
        self.assertEqual(parsed["dose_amount"]["value"], 500)
        self.assertEqual(parsed["medicine"]["status"], "accept")

    def test_fenced_json_with_prose(self):
        text = 'Here you go:\n```json\n{"fields": {"medicine": ' \
               '{"value": null, "status": "abstain"}}}\n```'
        parsed = parse_extraction_response(text, FIELDS)
        self.assertEqual(parsed["medicine"]["status"], "abstain")
        self.assertIsNone(parsed["medicine"]["value"])
        # Missing fields abstain, never invented.
        self.assertEqual(parsed["dose_amount"]["status"], "abstain")
        self.assertIsNone(parsed["dose_amount"]["value"])

    def test_garbage_abstains_everything(self):
        parsed = parse_extraction_response("I cannot read this.", FIELDS)
        self.assertTrue(all(f["status"] == "abstain" for f in parsed.values()))
        self.assertTrue(all(f["value"] is None for f in parsed.values()))

    def test_accept_with_null_or_bad_value_becomes_abstain(self):
        text = ('{"fields": {"dose_amount": {"value": null, '
                '"status": "accept"}, "medicine": {"value": ["x"], '
                '"status": "accept"}, "dose_unit": {"value": "mg"}}}')
        parsed = parse_extraction_response(text, FIELDS)
        self.assertEqual(parsed["dose_amount"]["status"], "abstain")
        self.assertEqual(parsed["medicine"]["status"], "abstain")
        # Value present but no status -> human review, not accept.
        self.assertEqual(parsed["dose_unit"]["status"], "review")

    def test_abstain_forces_null_and_extras_dropped(self):
        text = ('{"fields": {"dose_amount": {"value": 999, '
                '"status": "abstain"}, "hallucinated": {"value": 1, '
                '"status": "accept"}}}')
        parsed = parse_extraction_response(text, FIELDS)
        self.assertIsNone(parsed["dose_amount"]["value"])
        self.assertNotIn("hallucinated", parsed)


class AdapterContractTest(unittest.TestCase):
    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            PatramConfig(mode="4bit")

    def test_recheck_abstains_before_load(self):
        result = PatramAdapter().recheck("doc-1", "dose_amount", None)
        self.assertEqual(result["status"], "abstain")
        self.assertIsNone(result["value"])

    def test_load_without_token_fails_with_instructions(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(hf_token_from_env())
            with self.assertRaises(PatramUnavailableError) as ctx:
                PatramAdapter().load()
        self.assertIn("HF_TOKEN", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
