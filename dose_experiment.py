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
import subprocess

from read_page import read_page

ROOT = Path(__file__).resolve().parent
DOSE_LINE = re.compile(r"^\s*(?:खुराक|मात्रा|डोस)\s*[:ः]\s*(\d+(?:\.\d+)?)\s*$")


def visual_dose(path, tessdata):
    command = ["tesseract", str(path), "stdout", "-l", "hin", "--psm", "6"]
    if tessdata:
        command.extend(["--tessdata-dir", str(tessdata)])
    output = subprocess.run(command, capture_output=True, check=True, encoding="utf-8")
    matches = [m[1] for line in output.stdout.splitlines() if (m := DOSE_LINE.fullmatch(line))]
    # Bind only a single explicit amount to a single medication row.
    return Decimal(matches[0]) if len(matches) == 1 else None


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
            observed = visual_dose(path, args.tessdata)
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
            totals["correct_accepted_before"] += accepted and correct
            totals["correct_newly_reviewed"] += flag and correct
            totals["wrong_accepted_before"] += accepted and not correct
            totals["wrong_newly_reviewed"] += flag and not correct
            row = dict(split=split, doc_id=ident, original_status=f["status"], model_value=f["value"],
                       visual_value=str(observed) if observed is not None else None,
                       additional_review=flag, expected=truth, model_has_extra_row=multi)
            rows.append(row)
            if ident == "ood-01":
                print(json.dumps(row), flush=True)
        counts[split] = dict(totals)
        print(split, dict(totals), flush=True)
    args.out.write_text(json.dumps(dict(mode="live" if args.live else "archived",
                                        revision=args.revision, counts=counts, rows=rows), indent=2),
                        encoding="utf8")


if __name__ == "__main__":
    main()
