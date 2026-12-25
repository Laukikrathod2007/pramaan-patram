#!/usr/bin/env python3
"""Public benchmark triangulation runner for Pramaan (CORD v2 numeric totals).

Measures accept/review/abstain coverage vs. silent-error rate on a public,
non-PHI benchmark (``naver-clova-ix/cord-v2``) where ground-truth numeric
totals (``total.total_price``) are exact and unambiguous.

This script is ready for a single free Kaggle T4x2 run; no CORD v2 result
is claimed anywhere in this repo until real outputs are produced and
audited.

Usage:
  python3 benchmark_public.py --self-check          # CPU-only logic check
  python3 benchmark_public.py --n 50 --revision SHA # GPU run on Kaggle T4x2
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from pramaan.patram_adapter import (
    LOAD_MODES,
    PatramAdapter,
    PatramConfig,
    PatramUnavailableError,
    build_extraction_prompt,
    parse_extraction_response,
)

NUM_RE = re.compile(r"\d[\d.,]*")


def normalize_amount(raw) -> float | None:
    """Parse a printed receipt total into a float, or None if unparseable."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip()
    if not text:
        return None
    m = NUM_RE.search(text)
    if not m:
        return None
    tok = m.group(0)
    # Handle common thousands separators (e.g. "25,000" or "25.000")
    if "," in tok and "." in tok:
        if tok.rfind(",") > tok.rfind("."):
            tok = tok.replace(".", "").replace(",", ".")
        else:
            tok = tok.replace(",", "")
    elif "," in tok:
        parts = tok.split(",")
        if all(len(p) == 3 for p in parts[1:]):
            tok = "".join(parts)
        else:
            tok = tok.replace(",", ".")
    elif "." in tok:
        parts = tok.split(".")
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) >= 1):
            tok = "".join(parts)
    try:
        return float(tok)
    except ValueError:
        return None


def score_cord_rows(rows: list[dict]) -> dict:
    """Compute coverage vs. silent-error rate over CORD v2 total_price rows.

    Silent-error denominator is ALL scored rows (abstention-proof).
    """
    scored = accept = review = abstain = correct_accepted = silent = 0
    for row in rows:
        truth = normalize_amount(row.get("truth_total"))
        if truth is None:
            continue
        scored += 1
        status = row.get("status", "abstain")
        pred = normalize_amount(row.get("pred_total"))
        if status == "accept" and pred is not None:
            accept += 1
            if abs(pred - truth) < 1e-6:
                correct_accepted += 1
            else:
                silent += 1
        elif status == "review":
            review += 1
        else:
            abstain += 1
    pct = lambda n, d: round(100.0 * n / d, 1) if d else 0.0  # noqa: E731
    return {
        "scored": scored,
        "accept": accept,
        "review": review,
        "abstain": abstain,
        "correct_accepted": correct_accepted,
        "silent_errors": silent,
        "coverage_pct": pct(accept, scored),
        "accepted_accuracy_pct": pct(correct_accepted, accept),
        "silent_error_rate_pct": pct(silent, scored),
    }


def extract_cord_truth(ground_truth_json: str) -> float | None:
    """Extract ``gt_parse.total.total_price`` from a CORD v2 annotation string."""
    try:
        obj = json.loads(ground_truth_json)
    except (json.JSONDecodeError, TypeError):
        return None
    gt_parse = obj.get("gt_parse") or {}
    total = gt_parse.get("total")
    if isinstance(total, dict):
        return normalize_amount(total.get("total_price"))
    return None


def run_self_check() -> int:
    sample = [
        {"truth_total": "25,000", "pred_total": 25000, "status": "accept"},
        {"truth_total": "12.500", "pred_total": 12500, "status": "accept"},
        {"truth_total": "50,000", "pred_total": 5000, "status": "review"},
        {"truth_total": "90,000", "pred_total": None, "status": "abstain"},
        {"truth_total": "10,000", "pred_total": 1000, "status": "accept"},
    ]
    metrics = score_cord_rows(sample)
    assert metrics["scored"] == 5
    assert metrics["accept"] == 3
    assert metrics["correct_accepted"] == 2
    assert metrics["silent_errors"] == 1
    assert metrics["coverage_pct"] == 60.0
    print(json.dumps({"self_check": "PASS", "metrics": metrics}, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="naver-clova-ix/cord-v2")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--mode", choices=LOAD_MODES, default="fp16_split")
    ap.add_argument("--revision", default=None,
                    help="Hugging Face model commit SHA to pin")
    ap.add_argument("--out", type=Path,
                    default=Path("results/cord_v2_benchmark.json"))
    ap.add_argument("--self-check", action="store_true",
                    help="Run CPU-only scoring self-check and exit")
    args = ap.parse_args()

    if args.self_check:
        return run_self_check()

    try:
        from datasets import load_dataset
    except ImportError:
        print("Missing 'datasets' package. Install with: pip install datasets")
        return 2

    adapter = PatramAdapter(PatramConfig(mode=args.mode, revision=args.revision))
    try:
        adapter.load()
    except PatramUnavailableError as exc:
        print(f"Cannot load Patram: {exc}")
        return 2

    ds = load_dataset(args.dataset, split=args.split)
    prompt = build_extraction_prompt("receipt", ["total_price"])
    rows = []
    for idx in range(min(args.n, len(ds))):
        item = ds[idx]
        truth = extract_cord_truth(item.get("ground_truth", ""))
        if truth is None:
            continue
        raw = adapter._generate(item["image"], prompt)
        parsed = parse_extraction_response(raw, ["total_price"])
        field = (parsed.get("fields") or {}).get("total_price") or {}
        pred = normalize_amount(field.get("value"))
        status = field.get("status", "abstain")
        evidence = field.get("evidence_text") or ""
        # Require non-empty evidence visibly matching the parsed amount
        ev_amount = normalize_amount(evidence)
        if status == "accept" and (pred is None or ev_amount is None or abs(ev_amount - pred) > 1e-6):
            status = "review"
        rows.append({
            "index": idx,
            "truth_total": truth,
            "pred_total": pred,
            "status": status,
            "evidence_text": evidence,
        })

    summary = {
        "benchmark": args.dataset,
        "split": args.split,
        "model_id": adapter.config.model_id,
        "model_revision": adapter.config.revision,
        "mode": args.mode,
        "metrics": score_cord_rows(rows),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
