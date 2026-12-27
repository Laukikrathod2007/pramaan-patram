"""Exercise the independent-page path without downloading the gated weights."""
import copy
import unittest
from unittest.mock import Mock

from pramaan.cli import EXAMPLE_EXTRACTION
from read_page import read_page


class IndependentPageTests(unittest.TestCase):
    def test_two_reads_on_same_image_surface_disagreement(self):
        first = copy.deepcopy(EXAMPLE_EXTRACTION)
        first["model"] = {"name": "test adapter"}
        second = copy.deepcopy(first)
        second["fields"]["dose_amount"].update(value=400, evidence_text="dose 400 mg")
        adapter = Mock()
        adapter.extract_document.side_effect = [first, second]
        image = object()
        result = read_page(adapter, image, first["doc_id"], "prescription", "mr")
        primary, confirmation = adapter.extract_document.call_args_list
        self.assertIs(primary.kwargs["image"], image)
        self.assertIs(confirmation.kwargs["image"], image)
        self.assertEqual(confirmation.args[2], list(reversed(primary.args[2])))
        self.assertEqual(confirmation.kwargs["prompt_variant"], "second_read")
        self.assertEqual(result["second_read_generations"], 1)
        self.assertEqual(result["routing"], "amber")
        self.assertIn("second_read_disagreed", result["fields"]["dose_amount"]["issues"])
