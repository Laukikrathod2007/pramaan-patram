"""Run the Track 3 verifier on one synthetic or permitted page image."""
import argparse
import json
import sys
from pathlib import Path
from kaggle_smoke import make_second_read, requested_fields
from pramaan.generator import FIELD_SPECS
from pramaan.patram_adapter import PatramAdapter, PatramConfig
from pramaan.verify import verify_extraction


def read_page(adapter, image, doc_id, doc_type, language, ocr_text=None):
    doc = {"doc_id": doc_id, "doc_type": doc_type}
    fields, critical = requested_fields(doc, extra_medicine_rows=2)
    extraction = adapter.extract_document(doc_id, doc_type, fields, image=image)
    state = {"generations": 0}
    reader = make_second_read(adapter, doc, fields, image=image, state=state)
    result = verify_extraction(
        extraction, critical_fields=critical, expected_fields=fields,
        optional_fields={field for field in fields if field.rsplit("_", 1)[-1].isdigit()},
        model_output_text=extraction["raw_response"], second_read=reader, language=language,
        ocr_text=ocr_text,
    )
    result["model"] = extraction["model"]
    result["second_read_generations"] = state["generations"]
    result["second_read_error"] = state.get("error")
    result["ocr_verification"] = (
        {"status": "ran", "source": "provided_text"} if ocr_text is not None
        else {"status": "not_run", "reason": "ocr_dependency_missing"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--type", choices=sorted(FIELD_SPECS), required=True)
    parser.add_argument("--lang", choices=("en", "hi", "mr"), default="en")
    parser.add_argument("--mode", choices=("bf16", "fp16_split"), default="fp16_split")
    parser.add_argument("--revision", help="Optional Hugging Face model commit SHA")
    parser.add_argument("--ocr-text", type=Path, default=None,
                        help="Optional file with the independent OCR reading of the page, "
                             "used for dose cross-checking when provided")
    args = parser.parse_args()
    ocr_text = args.ocr_text.read_text(encoding="utf-8") if args.ocr_text else None
    try:
        from PIL import Image, ImageOps
        with Image.open(args.image) as source:
            page = ImageOps.exif_transpose(source).convert("RGB")
        adapter = PatramAdapter(PatramConfig(mode=args.mode, revision=args.revision)).load()
        result = read_page(adapter, page, args.image.stem, args.type, args.lang, ocr_text=ocr_text)
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        print(f"Page read failed: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
