"""Generate the held-out OOD probe set: data/ood_documents.jsonl.

Usage:  python3 generate_ood.py [--seed 43] [--output PATH]

16 deterministic synthetic docs (see pramaan/ood.py for the variant
list and the leakage guard: rendered_text is a rendering source only,
never verification input). OOD results are reported separately from
headline main-set metrics; do not tune on this set.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from pramaan.ood import OOD_SEED, generate_ood_documents

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=OOD_SEED)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data" / "ood_documents.jsonl")
    args = parser.parse_args()

    docs = generate_ood_documents(seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print(f"wrote {len(docs)} OOD docs (seed {args.seed}) to {args.output}")
    for variant, count in sorted(
            Counter(d["ood_variant"] for d in docs).items()):
        print(f"  {variant}: {count}")
    print("NOTE: held-out probe -- report OOD separately from headline; "
          "rendered_text is for image rendering only, not verification "
          "input.")


if __name__ == "__main__":
    main()
