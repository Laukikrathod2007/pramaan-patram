"""Pre-rendered image tests: python3 -m unittest discover -s tests -v

The images in data/images/ ship with the project (Kaggle upload), so
these tests must pass wherever the repo is copied, with no GPU, no
token, and no Devanagari font on the test machine.
"""
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import kaggle_smoke  # noqa: E402
import render_images  # noqa: E402

IMAGES = ROOT / "data" / "images"
DOCS = [json.loads(line) for line in
        (ROOT / "data" / "documents.jsonl").read_text(
            encoding="utf-8").splitlines() if line.strip()]


class ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(
            (IMAGES / "manifest.json").read_text(encoding="utf-8"))

    def test_manifest_covers_all_eightyfour_documents(self):
        self.assertEqual(self.manifest["count"], 84)
        entries = self.manifest["images"]
        self.assertEqual([e["doc_id"] for e in entries],
                         [d["doc_id"] for d in DOCS])
        for entry, doc in zip(entries, DOCS):
            self.assertEqual(entry["language"], doc["language"])
            self.assertEqual(entry["variant"], doc["variant"])
            self.assertEqual(entry["file"], f"{doc['doc_id']}.png")
            self.assertIn("devanagari=", entry["font"])

    def test_files_exist_are_real_pngs_and_match_manifest(self):
        for entry in self.manifest["images"]:
            path = IMAGES / entry["file"]
            self.assertTrue(path.is_file(), entry["file"])
            data = path.read_bytes()
            self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"),
                            entry["file"])
            self.assertGreater(len(data), 5000, entry["file"])
            self.assertEqual(len(data), entry["bytes"])
            self.assertEqual(hashlib.sha256(data).hexdigest(),
                             entry["sha256"])
            self.assertGreaterEqual(entry["width"], 1100)
            self.assertGreaterEqual(entry["height"], 300)

    def test_manifest_fields_are_deterministic(self):
        # No timestamps / machine paths: re-serialising the manifest
        # fields (minus hashes, which may differ across font versions)
        # must be stable, and the font label names fonts, not paths.
        again = json.loads(json.dumps(self.manifest))
        self.assertEqual(again, self.manifest)
        self.assertNotIn("/usr/", self.manifest["font"])
        self.assertNotIn("generated_at", self.manifest)


class RenderTest(unittest.TestCase):
    def test_script_runs_split_devanagari_from_latin(self):
        runs = render_images.script_runs(
            "कृत्रिम रिपोर्ट / SYNTHETIC REPORT 4.5")
        self.assertEqual("".join(t for t, _ in runs),
                         "कृत्रिम रिपोर्ट / SYNTHETIC REPORT 4.5")
        self.assertTrue(runs[0][1])          # Devanagari run first
        self.assertTrue(any(not deva and "SYNTHETIC" in t
                            for t, deva in runs))

    def test_render_is_byte_deterministic_on_this_machine(self):
        fonts = render_images.find_fonts()
        if fonts["devanagari"] is None:
            self.skipTest("no Devanagari font on this machine")
        doc = next(d for d in DOCS if d["language"] == "hi"
                   and d["variant"] == "clean")
        renderer = render_images.Renderer(fonts)
        blobs = []
        for _ in range(2):
            buf = io.BytesIO()
            renderer.render(doc).save(buf, format="PNG")
            blobs.append(buf.getvalue())
        self.assertEqual(blobs[0], blobs[1])
        # And it matches the shipped pre-rendered file.
        shipped = (IMAGES / f"{doc['doc_id']}.png").read_bytes()
        self.assertEqual(blobs[0], shipped)

    def test_variant_degradations_change_the_image(self):
        fonts = render_images.find_fonts()
        if fonts["devanagari"] is None:
            self.skipTest("no Devanagari font on this machine")
        renderer = render_images.Renderer(fonts)
        base = dict(next(d for d in DOCS if d["variant"] == "clean"))
        sizes = {}
        for variant in ("clean", "skew", "blur", "low_contrast",
                        "handwriting_style", "low_light", "stamp_overlap"):
            img = renderer.render({**base, "variant": variant})
            sizes[variant] = img.size
        self.assertGreater(sizes["skew"][0], sizes["clean"][0])
        self.assertGreater(sizes["handwriting_style"][0],
                           sizes["clean"][0])
        self.assertEqual(sizes["blur"], sizes["clean"])
        # In-page degradations keep page geometry.
        self.assertEqual(sizes["low_light"], sizes["clean"])
        self.assertEqual(sizes["stamp_overlap"], sizes["clean"])


class KaggleSmokePreferenceTest(unittest.TestCase):
    """Preference logic only -- no GPU, token, or model involved."""

    def test_prefers_prerendered_image_when_present(self):
        doc = DOCS[0]
        result = kaggle_smoke.prerendered_image(doc, IMAGES)
        self.assertIsNotNone(result)
        image, path = result
        self.assertEqual(path.name, f"{doc['doc_id']}.png")
        self.assertGreaterEqual(image.width, 1100)

    def test_missing_prerendered_image_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(
                kaggle_smoke.prerendered_image(DOCS[0], Path(tmp)))


if __name__ == "__main__":
    unittest.main()
