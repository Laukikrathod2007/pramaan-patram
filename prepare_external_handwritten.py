"""Build the external handwritten-holdout labels from the public HF dataset.

Source: chinmays18/medical-prescription-dataset — synthetic handwritten
prescription pages with structured annotations. It is consumed in place and
cited; nothing from the dataset is redistributed in this repository (the
upstream dataset carries no licence tag, so only derived scoring labels are
produced locally and kept gitignored).

Outputs:
  data/external_handwritten_documents.jsonl   (local, gitignored)
  audit_artifacts/external_handwritten_manifest.json  (tracked provenance)
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_ID = "chinmays18/medical-prescription-dataset"
REPO_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
RAW_BASE = f"https://huggingface.co/datasets/{DATASET_ID}/raw/main"
API_BASE = f"https://huggingface.co/api/datasets/{DATASET_ID}"

MEDICATION_ROW = re.compile(r"^(?P<name>.+?)\s+(?P<dose>\d+(?:\.\d+)?)\s*(?P<unit>mg|mcg|ml)?\s*$")
FIELD_LINE = re.compile(r"^(?P<key>[a-z_]+):\s*(?P<value>.*)$")

PRESCRIPTION_FIELDS = (
    ("patient_code", False),
    ("medicine", True), ("dose_amount", True), ("dose_unit", True),
    ("frequency", True),
    ("duration_days", False), ("prescription_date", False),
)


def parse_ground_truth(text: str) -> dict:
    """Parse the '<s_ocr> key: value ... medications: - rows' annotation text."""
    body = text.strip()
    if body.startswith("<s_ocr>"):
        body = body[len("<s_ocr>"):]
    if body.endswith("</s>"):
        body = body[:-len("</s>")]
    fields: dict[str, str] = {}
    medications: list[dict] = []
    current_row: dict | None = None
    for token in body.strip().splitlines() or [body.strip()]:
        token = token.strip()
        if not token:
            continue
        # The annotation packs everything onto one line; split sections out.
        chunks = re.split(r"\s(?=(?:doctor_name|clinic_name|clinic_address|patient_name|patient_age|date|medications|signature):)",
                          token) if "\n" not in body else [token]
        for chunk in chunks:
            chunk = chunk.strip().rstrip(",")
            if not chunk:
                continue
            match = FIELD_LINE.match(chunk)
            if match and match.group("key") != "medications":
                fields[match.group("key")] = match.group("value").strip()
                continue
            payload = chunk[len("medications:"):] if chunk.startswith("medications:") else chunk
            for item in payload.split(" - "):
                item = item.strip().strip("-").strip()
                if not item or item.lower().startswith("signature"):
                    continue
                row = MEDICATION_ROW.match(item)
                if row:
                    if current_row is not None:
                        medications.append(current_row)
                    current_row = {
                        "medicine": row.group("name").strip(),
                        "dose_amount": float(row.group("dose"))
                        if "." in row.group("dose") else int(row.group("dose")),
                        "dose_unit": row.group("unit") or "mg",
                    }
                elif current_row is not None and "frequency" not in current_row:
                    current_row["frequency"] = item
    if current_row is not None:
        medications.append(current_row)
    return {"fields": fields, "medications": medications}


def build_label(doc_num: str, split: str, parsed: dict, provenance: dict) -> dict:
    rows = parsed["medications"]
    fields = parsed["fields"]
    truth: dict[str, dict] = {}
    for name, critical in PRESCRIPTION_FIELDS:
        entry = {"value": None, "critical": critical, "expected_action": "abstain"}
        if name == "patient_code":
            entry["expected_action"] = "abstain"  # the pages carry names, not codes
        elif name == "prescription_date" and fields.get("date"):
            entry.update(value=fields["date"], expected_action="accept")
        elif name == "duration_days":
            pass  # never printed on these pages: absent by construction
        truth[name] = entry
    for index, row in enumerate(rows):
        suffix = "" if index == 0 else f"_{index + 1}"
        for key in ("medicine", "dose_amount", "dose_unit", "frequency"):
            base = key
            truth[f"{base}{suffix}"] = {
                "value": row.get(key), "critical": True,
                "expected_action": "accept" if row.get(key) is not None else "abstain",
            }
    return {
        "doc_id": f"ext-hw-{doc_num}",
        "doc_type": "prescription",
        "language": "en",
        "variant": "external_handwriting_synthetic",
        "synthetic": True,
        "external": True,
        "split": split,
        "degradation_flags": ["handwritten_synthetic_external"],
        "missing_field": None,
        "ground_truth": truth,
        "provenance": dict(provenance, annotation_file=f"{split}/annotations/prescription_{doc_num}.json",
                           image_file=f"{split}/images/prescription_{doc_num}.png"),
    }


def _fetch_json(url: str):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def list_split_annotations(split: str) -> list[str]:
    listing = _fetch_json(f"{API_BASE}/tree/main/{split}/annotations")
    names = [item["path"].split("/")[-1] for item in listing
             if item["path"].endswith(".json")]
    return sorted(names)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=("train", "val", "validation", "test"))
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "external_handwritten_documents.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "audit_artifacts" / "external_handwritten_manifest.json")
    args = parser.parse_args()
    split = {"val": "validation"}.get(args.split, args.split)

    info = _fetch_json(API_BASE)
    provenance = {
        "source_dataset": DATASET_ID,
        "source_url": REPO_URL,
        "source_revision": info.get("sha"),
        "source_last_modified": info.get("lastModified"),
        "source_licence": info.get("cardData", {}).get("license") if isinstance(info.get("cardData"), dict) else None,
        "licence_note": "no upstream licence tag at fetch time; consume-and-cite only, dataset content is never redistributed here",
        "generated_by": "prepare_external_handwritten.py",
    }

    annotations = list_split_annotations(split)
    labels, skipped = [], []
    for filename in annotations:
        if len(labels) >= args.count:
            break
        doc_num = filename[len("prescription_"):-len(".json")]
        annotation = _fetch_json(f"{RAW_BASE}/{split}/annotations/{filename}")
        parsed = parse_ground_truth(annotation.get("ground_truth", ""))
        if not parsed["medications"] or not parsed["medications"][0].get("dose_amount"):
            skipped.append({"doc_id": doc_num, "reason": "no parseable medication row"})
            continue
        labels.append(build_label(doc_num, split, parsed, provenance))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in labels), encoding="utf-8")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(provenance, split=split, requested=args.count,
                    selected=[row["doc_id"] for row in labels],
                    selected_count=len(labels), skipped=skipped,
                    medicine_rows_total=sum(
                        1 for row in labels
                        for key in row["ground_truth"] if key.startswith("medicine")),
                    scoring_rule=("score with ledger_check.audit rows built from saved "
                                  "read_page.py decisions; report separately from the "
                                  "84-document headline"))
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"selected {len(labels)} documents into {args.out}")
    print(f"manifest written to {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
