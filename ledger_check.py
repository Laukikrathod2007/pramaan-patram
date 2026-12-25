#!/usr/bin/env python3
"""Integer-ledger / fail-closed accounting audit for a results JSON.

Red-team consensus (22 Dec 2026): every quoted percentage must trace
to integer counts, and every field must be accounted for exactly
once -- nothing may vanish from a denominator, and nothing outside
a denominator may be invisible.

Usage:
  python3 ledger_check.py results/patram_full84_results.json [...]
Exit 0 = ledger balances; exit 1 = a mismatch (fail closed: do not
quote the numbers until it is explained).

Checks per file, recomputed from rows (never trusting `metrics`):
  scored = accept + review + abstain        (status accounting)
  coverage_pct      = round(100*accept/scored, 1)
  field_accuracy_pct = round(100*correct_accepted/accept, 1)
                       (NOT over scored fields -- see DEVLOG v7)
  silent_error_rate_pct = round(100*silent/critical_scored, 1)
  absent / absent_accepted, extra (no-ground-truth) fields and
  extra_accepted are counted and printed, never hidden.
  Silent scope, named buckets (loop-2 reconciliation): the headline
  silent rate counts ONLY bucket A. Buckets B-D are wrong/hallucinated
  accepts outside that scope and are named, never folded in or hidden:
    A critical_silent            scored critical, accepted, wrong
    B noncritical_wrong_accepted scored non-critical, accepted, wrong
                                 (hits field accuracy, not silent rate)
    C absent_accepted            ground truth absent, accepted anyway
    D extra_accepted             no ground-truth field, accepted value
  Loop-3 union headline: bucket B gets its own denominator
  (noncritical_scored) and A union B is reported per set as
  union_wrong_accepted / scored_fields (abstention-proof, same
  denominator family as the A headline) plus per accepted field.
  This is the sensitivity bound if every B field were reclassified
  critical -- the criticality map is author-defined, not
  clinician-governed (see CRITICALITY.md). Sets are never merged:
  main and OOD unions are reported separately, always.
  `row_to_critical_mapping` derives doc_type -> field -> critical
  from the rows themselves; an inconsistent critical flag for the
  same (doc_type, field), or a verified_field whose critical flag
  disagrees with ground truth, is a ledger error (fail closed).
  Saved `metrics`, when present, must equal the recomputed integers.
  Routing is reported, with red docs whose scored fields contain no
  abstain and no injection flagged (the optional-empty-row shape
  that reddened 10/16 OOD docs in the 22 Dec run).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def _equal(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) < 1e-9
    return str(a) == str(b)


def audit(data: dict) -> dict:
    rows = data.get("rows") or []
    c = Counter()
    routing = Counter()
    red_without_abstain = []
    buckets = {"critical_silent": [], "noncritical_wrong_accepted": [],
               "absent_accepted": [], "extra_accepted": []}
    mapping: dict = {}
    mapping_errors = []
    for row in rows:
        routing[row.get("routing")] += 1
        gt_all = row.get("ground_truth") or {}
        fields = row.get("verified_fields") or {}
        scored_statuses = []
        for name, field in fields.items():
            if name not in gt_all:
                c["extra_fields"] += 1
                if field.get("status") == "accept" \
                        and field.get("value") is not None:
                    c["extra_accepted"] += 1
                    buckets["extra_accepted"].append(
                        {"doc_id": row.get("doc_id"), "field": name,
                         "got": field.get("value")})
        for name, gt in gt_all.items():
            field = fields.get(name) or {"status": "abstain",
                                         "value": None}
            accepted = field.get("status") == "accept"
            crit = bool(gt.get("critical"))
            slot = mapping.setdefault(row.get("doc_type"), {}) \
                .setdefault(name, {"critical": crit, "scored": 0,
                                   "absent": 0})
            if slot["critical"] != crit:
                mapping_errors.append(
                    f"critical flag inconsistent for "
                    f"{row.get('doc_type')}.{name}")
            if "critical" in field and bool(field["critical"]) != crit:
                mapping_errors.append(
                    f"verified critical flag != ground truth for "
                    f"{row.get('doc_id')}.{name}")
            if gt.get("value") is None:
                c["absent"] += 1
                slot["absent"] += 1
                c["absent_accepted"] += accepted
                if accepted:
                    buckets["absent_accepted"].append(
                        {"doc_id": row.get("doc_id"), "field": name,
                         "got": field.get("value")})
                continue
            slot["scored"] += 1
            c["scored"] += 1
            c[f"status_{field.get('status', 'abstain')}"] += 1
            scored_statuses.append(field.get("status"))
            correct = accepted and _equal(field.get("value"),
                                          gt["value"])
            c["accepted"] += accepted
            c["correct_accepted"] += correct
            kind = "critical" if crit else "noncritical"
            c[f"{kind}_scored"] += 1
            c[f"{kind}_{field.get('status', 'abstain')}"] += 1
            if accepted and not correct:
                buckets[f"{kind}_silent" if crit else
                        "noncritical_wrong_accepted"].append(
                    {"doc_id": row.get("doc_id"), "field": name,
                     "expected": gt["value"],
                     "got": field.get("value")})
            if crit:
                c["critical"] += 1
                c["silent"] += accepted and not correct
        # Absent-critical abstains legitimately route red too.
        scored_statuses += [
            (fields.get(n) or {}).get("status", "abstain")
            for n, g in gt_all.items() if g.get("value") is None]
        if row.get("routing") == "red" \
                and "abstain" not in scored_statuses \
                and not row.get("injection_detected"):
            red_without_abstain.append(row.get("doc_id"))
    pct = lambda n, d: round(100 * n / d, 1) if d else 0.0  # noqa: E731
    out = {
        "documents": len(rows),
        "scored_fields": c["scored"],
        "accept": c["status_accept"], "review": c["status_review"],
        "abstain": c["status_abstain"],
        "coverage_pct": pct(c["accepted"], c["scored"]),
        "accepted": c["accepted"],
        "correct_accepted": c["correct_accepted"],
        "field_accuracy_pct": pct(c["correct_accepted"],
                                  c["accepted"]),
        "critical_fields": c["critical"],
        "silent_errors": c["silent"],
        "silent_error_rate_pct": pct(c["silent"], c["critical"]),
        "absent_fields": c["absent"],
        "absent_accepted": c["absent_accepted"],
        "extra_fields": c["extra_fields"],
        "extra_accepted": c["extra_accepted"],
        "buckets": buckets,
        "critical_accept": c["critical_accept"],
        "critical_review": c["critical_review"],
        "critical_abstain": c["critical_abstain"],
        "noncritical_scored": c["noncritical_scored"],
        "noncritical_accept": c["noncritical_accept"],
        "noncritical_review": c["noncritical_review"],
        "noncritical_abstain": c["noncritical_abstain"],
        "noncritical_wrong_accepted":
            len(buckets["noncritical_wrong_accepted"]),
        "noncritical_wrong_rate_pct": pct(
            len(buckets["noncritical_wrong_accepted"]),
            c["noncritical_scored"]),
        "union_wrong_accepted": c["silent"] + len(
            buckets["noncritical_wrong_accepted"]),
        "union_denominator": c["scored"],
        "union_wrong_rate_pct": pct(
            c["silent"] + len(buckets["noncritical_wrong_accepted"]),
            c["scored"]),
        "union_wrong_per_accepted_pct": pct(
            c["silent"] + len(buckets["noncritical_wrong_accepted"]),
            c["accepted"]),
        "row_to_critical_mapping": mapping,
        "routing": dict(routing),
        "red_without_scored_abstain": red_without_abstain,
    }
    errors = list(dict.fromkeys(mapping_errors))
    if len(buckets["critical_silent"]) != c["silent"]:
        errors.append("bucket A count != silent_errors")
    if out["union_wrong_accepted"] != (
            len(buckets["critical_silent"])
            + len(buckets["noncritical_wrong_accepted"])):
        errors.append("union A+B != bucket counts")
    if c["critical"] + c["noncritical_scored"] != c["scored"]:
        errors.append("critical + noncritical denominators != scored")
    if out["accept"] + out["review"] + out["abstain"] != c["scored"]:
        errors.append("status accounting does not sum to scored")
    saved = data.get("metrics") or {}
    for key in ("scored_fields", "coverage_pct", "field_accuracy_pct",
                "silent_error_rate_pct", "silent_errors",
                "critical_fields", "absent_fields", "absent_accepted"):
        if key in saved and saved[key] != out[key]:
            errors.append(
                f"saved metrics[{key}]={saved[key]} != recomputed "
                f"{out[key]}")
    out["errors"] = errors
    return out


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    failed = False
    for path in argv:
        result = audit(json.loads(Path(path).read_text(
            encoding="utf-8")))
        print(path, json.dumps(result, ensure_ascii=False))
        if result["errors"]:
            failed = True
            print("  LEDGER MISMATCH:", "; ".join(result["errors"]))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
