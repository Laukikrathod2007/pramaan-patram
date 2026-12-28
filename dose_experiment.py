"""Test a selective pixel-based dose disagreement rule on synthetic pages.
With --live, run fresh Patram primary and blind reads. The default replays
archived Patram decisions. Labels are consulted only after each decision.
"""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
from subprocess import CalledProcessError
from read_page import read_page
from pramaan.ocr_check import single_explicit_dose

ROOT = Path(__file__).resolve().parent


def visual_dose(path, tessdata):
    # Shared with the verifier path: one explicit dose-label line binds the
    # amount to a single medicine row; anything else is not comparable.
    return single_explicit_dose(path, tessdata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tessdata", type=Path)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--revision")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    adapter = None
    if args.live:
        from PIL import Image
        from pramaan.patram_adapter import PatramAdapter, PatramConfig
        adapter = PatramAdapter(PatramConfig(revision=args.revision)).load()
    rows = []
    counts = {}
    ocr_dependency = "tesseract_hin_available"
    for split, labels, images in [("ood", "ood_documents.jsonl", "ood_images"),
                                  ("main", "documents.jsonl", "images")]:
        totals = Counter()
        saved = {}
        if not args.live:
            records = (ROOT / "audit_artifacts" / f"{split}_decisions.jsonl").read_text(encoding="utf8")
            saved = {r["doc_id"]: r["verified"] for r in map(json.loads, records.splitlines())}
        for doc in map(json.loads, (ROOT / "data" / labels).read_text(encoding="utf8").splitlines()):
            if doc["doc_type"] not in ("prescription", "discharge_summary"):
                continue
            ident = doc["doc_id"]
            path = ROOT / "data" / images / f"{ident}.png"
            if args.live:
                with Image.open(path) as page:
                    fields = read_page(adapter, page.convert("RGB"), ident, doc["doc_type"], "en")["fields"]
            else:
                fields = saved[ident]
            multi = any(re.fullmatch(r"(?:medicine|dose_amount)_\d+", k) and f["value"] is not None
                        for k, f in fields.items())
            # Repeated rows can be model hallucinations. Independently check
            # the first field only when the page has one explicit OCR dose line.
            ocr_error = None
            try:
                observed = visual_dose(path, args.tessdata)
            except (OSError, RuntimeError, CalledProcessError) as exc:
                # Record the missing OCR dependency instead of silently
                # treating the page as confirmed.
                observed = None
                ocr_error = type(exc).__name__
                ocr_dependency = "tesseract_hin_missing"
            f = fields["dose_amount"]
            try:
                value = Decimal(str(f["value"]))
            except ArithmeticError:
                value = None
            accepted = f["status"] == "accept"
            flag = accepted and value is not None and observed is not None and value != observed
            truth = doc["ground_truth"]["dose_amount"]["value"]
            correct = value == Decimal(str(truth)) if truth is not None else False
            totals["pages"] += 1
            totals["accepted_before"] += accepted
            totals["accepted_after"] += accepted and not flag
            totals["ocr_comparable"] += accepted and observed is not None
            totals["ocr_unavailable"] += accepted and observed is None
            totals["correct_accepted_before"] += accepted and correct
            totals["correct_newly_reviewed"] += flag and correct
            totals["wrong_accepted_before"] += accepted and not correct
            totals["wrong_newly_reviewed"] += flag and not correct
            row = dict(split=split, doc_id=ident, original_status=f["status"], model_value=f["value"],
                       visual_value=str(observed) if observed is not None else None,
                       additional_review=flag, expected=truth, model_has_extra_row=multi,
                       ocr_error=ocr_error)
            rows.append(row)
            if ident == "ood-01":
                print(json.dumps(row), flush=True)
        counts[split] = dict(totals)
        print(split, dict(totals), flush=True)
    args.out.write_text(json.dumps(dict(mode="live" if args.live else "archived",
                                        revision=args.revision, ocr_dependency=ocr_dependency,
                                        counts=counts, rows=rows), indent=2),
                        encoding="utf8")


if __name__ == "__main__":
    main()
