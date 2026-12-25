#!/usr/bin/env python3
"""Generate the synthetic dataset to disk:  python3 generate_dataset.py [--seed 42] [--out data]

Writes data/documents.jsonl (structured records + ground truth + rendered
text), data/rendered/<doc_id>.html (image-ready templates) and
data/manifest.json. All data is synthetic; see README.md.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from pramaan.generator import generate_documents


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    docs = generate_documents(seed=args.seed)
    out = Path(args.out)
    (out / "rendered").mkdir(parents=True, exist_ok=True)

    with (out / "documents.jsonl").open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")
            (out / "rendered" / f"{doc['doc_id']}.html").write_text(
                doc["rendered_html"], encoding="utf-8")

    manifest = {
        "synthetic": True,
        "seed": args.seed,
        "documents": len(docs),
        "by_type": dict(Counter(d["doc_type"] for d in docs)),
        "by_language": dict(Counter(d["language"] for d in docs)),
        "by_variant": dict(Counter(d["variant"] for d in docs)),
        "note": "Fabricated data only. No real persons or medical records.",
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Wrote {out}/documents.jsonl, {out}/rendered/*.html, {out}/manifest.json")


if __name__ == "__main__":
    main()
