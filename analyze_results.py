#!/usr/bin/env python3
"""Analysis tail for a Kaggle Patram results JSON.

Usage:
  python3 analyze_results.py results/patram_full84_results.json
  python3 analyze_results.py results/patram_full84_results.json --json
  python3 analyze_results.py results/patram_full84_results.json \
      --compare eval_baselines.json      # eval.py --json output, or
                                         # another kaggle results file
  python3 analyze_results.py results/patram_ood16_results.json \
      --no-reverify                      # score the file exactly as saved

Input schema (kaggle_smoke.py write_results, the real producer):
  {"smoke_test_only": bool, "complete": bool, "model": ..., "mode": ...,
   "dataset": ..., "extra_medicine_rows": int, "documents": int,
   "metrics": {...},                     # as scored on the GPU machine
   "rows": [{"doc_id", "doc_type", "language", "variant", "input_mode",
             "routing", "injection_detected",
             "ground_truth": {field: {"value": ..., "critical": bool}},
             "verified_fields": {field: {"value", "status",
                 "model_status" (newer runs), "confidence", "critical",
                 "evidence_text", "issues", "recheck"}},
             "raw_response": str (TRUNCATED to 4000 chars by the runner)}]}
Tolerant variants: a bare list of rows; rows under "documents"/"results";
fields under "fields"/"verified" instead of "verified_fields";
per-row or top-level "baselines"; and eval.py --json output
({"results": [{"baseline": name, "coverage_pct": ..., ...}]}) which has
baseline metrics but no per-document rows.

What it reports: coverage, field accuracy, silent-error rate with
Wilson 95% CI (same definitions as kaggle_smoke.score / eval.py:
coverage = accepted/scored, silent = wrong accepted critical /
scored critical), per-language / per-doc-type / per-variant
breakdowns, per-status and routing counts, absent-field
hallucinations, the silent-error list, and baseline comparison when
baseline fields exist in the file or via --compare.

Re-verification (default): each row's saved extraction (value,
confidence, evidence_text, model_status when present, else the
model's per-field status recovered by parsing raw_response) is run
through the CURRENT pramaan.verify.verify_extraction, so fixes
landed after the GPU run (never-upgrade, formulary holes) are
reflected without re-running the model. Original vs re-verified
metrics are both printed; the delta is the fixes' effect on that run.

Re-verification must never resurrect a downgrade the run itself
earned: saved second-read outcomes (per-field ``second_read`` dict,
saved ``second_read_*`` issues, ``second_read_raw_response``, and the
row's second-read injection/error flags) and saved recheck outcomes
are replayed on top of the re-verified fields, and a saved
``injection_detected`` row stays red even if the truncated
raw_response no longer shows the injection text. A field the blind
second read disagreed with / could not confirm therefore stays at
review -- before this, re-verifying without the second read turned
it back into an accept (green, and a silent error when wrong).
Missing/invalid model confidence likewise never re-verifies green:
saved model rows always carry the ``model_status`` key into
verify_extraction, whose invalid-confidence rule then fires.

Provenance is derived, not just claimed: the report carries the
file's claimed model/mode/dataset/second-read mode next to counts
derived from the rows themselves (input modes incl. TEXT fallback,
second-read evidence, duplicates, requested-vs-present documents),
with warnings where they disagree or where numbers could be quoted
without their conditions (second read off/absent, 8bit, partial).
Baselines are labelled by provenance: per-row baseline fields and
the model-raw ablation are recomputed from the rows in the file;
embedded/eval.py baseline numbers are NOT recomputed and are
flagged unverified (and checked for internal consistency) instead
of being presented as if derived from this run.

Limits, stated plainly:
  * raw_response is truncated to 4000 chars by kaggle_smoke.py. Where
    it no longer parses AND verified_fields carry no model_status
    (pre-fix runs), the model's own review/abstain is unrecoverable
    for that row: re-verified coverage is then an UPPER bound and
    silent errors a LOWER bound. Such rows are counted and warned.
  * The runner's recheck adapter is not re-run offline, but its
    saved per-field outcome is replayed (agree/disagree/abstain), so
    re-verified fields do not drift from the run on that account.
    Where only a saved ``recheck_*`` issue survives, the downgrade
    is preserved as a cap.
  * Injection detection re-runs on the (possibly truncated)
    raw_response + evidence, same basis as the runner.
  * Numbers are only as real as the input file. Synthetic/smoke
    inputs produce synthetic/smoke numbers; smoke_test_only and
    complete=false files are flagged, never silently upgraded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

try:
    from eval import proportion_ci  # noqa: E402  (Wilson CI, shared)
except ImportError:  # Kaggle package ships analyze_results without eval.py
    def proportion_ci(k: int, n: int) -> dict:  # identical to eval.py
        if n < 0 or k < 0 or k > n:
            raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
        if n == 0:
            lo = hi = None
        else:
            z = 1.959964; pr = k / n; denom = 1 + z * z / n
            centre = (pr + z * z / (2 * n)) / denom
            half = z * math.sqrt(pr * (1 - pr) / n + z * z / (4 * n * n)) / denom
            lo, hi = max(0.0, centre - half), min(1.0, centre + half)
        pct2 = lambda x: round(100 * x, 2) if x is not None else None
        return {"k": k, "n": n,
                "rate_pct": round(100 * k / n, 2) if n else None,
                "wilson_95_lo_pct": pct2(lo), "wilson_95_hi_pct": pct2(hi),
                "rule_of_three_upper_pct": round(300 / n, 2) if k == 0 and n else None}
from pramaan.patram_adapter import parse_extraction_response  # noqa: E402
from pramaan.verify import (  # noqa: E402
    apply_second_read, detect_injection, evidence_supports_value,
    verify_extraction)


# --------------------------------------------------------------------------
# Loading / schema tolerance
# --------------------------------------------------------------------------

def load_results(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"rows": data}
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: expected a JSON object or list of rows")
    return data


def extract_rows(data: dict) -> list[dict]:
    for key in ("rows", "documents", "results"):
        value = data.get(key)
        if isinstance(value, list) and value and \
                isinstance(value[0], dict) and \
                ("ground_truth" in value[0] or "verified_fields" in value[0]
                 or "fields" in value[0]):
            return value
    return []


def row_fields(row: dict) -> dict:
    """Verified fields dict for a row, tolerant of key variants."""
    for key in ("verified_fields", "fields"):
        if isinstance(row.get(key), dict):
            return row[key]
    verified = row.get("verified")
    if isinstance(verified, dict) and isinstance(verified.get("fields"), dict):
        return verified["fields"]
    return {}


def _equal(a, b) -> bool:
    """Same equality as kaggle_smoke.score: numeric tolerance, else exact."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(float(a) - float(b)) < 1e-9
    return str(a) == str(b)


# --------------------------------------------------------------------------
# Scoring (definitions mirror kaggle_smoke.score / eval.py)
# --------------------------------------------------------------------------

def _new_counter() -> dict:
    return {"documents": 0, "scored": 0, "accepted": 0, "correct": 0,
            "crit_scored": 0, "crit_silent": 0,
            "absent": 0, "absent_accepted": 0,
            "absent_critical": 0, "absent_critical_accepted": 0,
            "extra_fields": 0, "extra_accepted": 0,
            "status_counts": Counter(), "routing_counts": Counter()}


def _score_into(counter: dict, row: dict, fields: dict,
                silent_list: list | None = None) -> None:
    counter["documents"] += 1
    if row.get("routing"):
        counter["routing_counts"][row["routing"]] += 1
    gt_all = row.get("ground_truth") or {}
    for name, field in (fields or {}).items():
        if name not in gt_all:
            # Accepted field with no ground truth (e.g. hallucinated
            # medicine_2 row): outside every denominator, so count it
            # explicitly -- it must never be invisible.
            counter["extra_fields"] += 1
            if isinstance(field, dict) and field.get("status") == "accept" \
                    and field.get("value") is not None:
                counter["extra_accepted"] += 1
    for name, gt in gt_all.items():
        if not isinstance(gt, dict):
            gt = {"value": gt, "critical": False}
        field = fields.get(name) or {"status": "abstain", "value": None}
        accepted = field.get("status") == "accept"
        if gt.get("value") is None:
            counter["absent"] += 1
            counter["absent_accepted"] += accepted
            if gt.get("critical"):
                counter["absent_critical"] += 1
                counter["absent_critical_accepted"] += accepted
            continue
        counter["scored"] += 1
        counter["status_counts"][field.get("status", "abstain")] += 1
        counter["accepted"] += accepted
        correct = accepted and _equal(field.get("value"), gt["value"])
        counter["correct"] += correct
        if gt.get("critical"):
            counter["crit_scored"] += 1
            if accepted and not correct:
                counter["crit_silent"] += 1
                if silent_list is not None:
                    silent_list.append({
                        "doc_id": row.get("doc_id"), "field": name,
                        "ground_truth": gt["value"],
                        "accepted_value": field.get("value"),
                        "language": row.get("language"),
                        "variant": row.get("variant"),
                    })


def _metrics(counter: dict) -> dict:
    pct = lambda n, d: round(100 * n / d, 1) if d else 0.0  # noqa: E731
    return {
        "documents": counter["documents"],
        "scored_fields": counter["scored"],
        "coverage_pct": pct(counter["accepted"], counter["scored"]),
        "accepted": counter["accepted"],
        "field_accuracy_pct": pct(counter["correct"], counter["accepted"]),
        "critical_fields": counter["crit_scored"],
        "silent_errors": counter["crit_silent"],
        "silent_error_rate_pct": pct(counter["crit_silent"],
                                     counter["crit_scored"]),
        "silent_error_ci": proportion_ci(counter["crit_silent"],
                                         counter["crit_scored"]),
        "absent_fields": counter["absent"],
        "absent_accepted": counter["absent_accepted"],
        # Rate naming/null-when-empty mirrors eval.py; critical_* keys
        # mirror kaggle_smoke.score, absent_critical_* kept for compat.
        "hallucination_rate_pct": (
            round(100 * counter["absent_accepted"] / counter["absent"], 1)
            if counter["absent"] else None),
        "critical_absent_fields": counter["absent_critical"],
        "critical_absent_accepted": counter["absent_critical_accepted"],
        "absent_critical_fields": counter["absent_critical"],
        "absent_critical_accepted": counter["absent_critical_accepted"],
        "extra_fields_no_ground_truth": counter["extra_fields"],
        "extra_accepted_no_ground_truth": counter["extra_accepted"],
        "status_counts": dict(counter["status_counts"]),
        "routing_counts": dict(counter["routing_counts"]),
    }


def score_rows(rows: list[dict], fields_for_row) -> tuple[dict, dict, list]:
    """(overall metrics, {breakdown: {group: metrics}}, silent list)."""
    overall = _new_counter()
    groups: dict[str, dict[str, dict]] = {
        key: defaultdict(_new_counter)
        for key in ("language", "doc_type", "variant")
    }
    silent: list = []
    for row in rows:
        fields, routing = fields_for_row(row)
        scored_row = {**row, "routing": routing or row.get("routing")}
        _score_into(overall, scored_row, fields, silent)
        for key, by_group in groups.items():
            _score_into(by_group[str(row.get(key) or "unknown")],
                        scored_row, fields)
    breakdowns = {
        key: {group: _metrics(c) for group, c in sorted(by_group.items())}
        for key, by_group in groups.items()
    }
    return _metrics(overall), breakdowns, silent


# --------------------------------------------------------------------------
# Re-verification with current verify.py
# --------------------------------------------------------------------------

_EVIDENCE_CHECKED_BASE = {
    "medicine", "dose_amount", "dose_unit", "frequency", "test_name",
    "result_value", "result_unit", "admission_date", "discharge_date"}


def _confidence_usable(confidence) -> bool:
    """A confirming model read needs a real confidence in [0.6, 1]."""
    return isinstance(confidence, (int, float)) \
        and not isinstance(confidence, bool) \
        and math.isfinite(float(confidence)) \
        and 0.6 <= float(confidence) <= 1.0


def _normalise_saved_read(name: str, entry) -> dict:
    """Saved second-read/recheck dict -> reader dict, confidence-gated.

    An accepting saved read with missing/invalid/low confidence, or
    (for evidence-checked fields) empty/unsupported evidence, is
    inconclusive (review), never confirmation -- the same gate
    kaggle_smoke.make_second_read applies live.
    """
    if not isinstance(entry, dict) or entry.get("value") is None:
        return {"field": name, "value": None, "status": "abstain",
                "confidence": None, "evidence_text": "",
                "reason": "saved read absent/abstained"}
    status = entry.get("model_status", entry.get("status", "review"))
    if status not in ("accept", "review", "abstain"):
        status = "review"
    evidence = entry.get("evidence_text") or ""
    if status == "accept" and not _confidence_usable(
            entry.get("confidence")):
        status = "review"
    base = re.sub(r"_\d+$", "", name)
    if status == "accept" and base in _EVIDENCE_CHECKED_BASE and \
            not evidence_supports_value(name, entry["value"], evidence):
        status = "review"
    return {"field": name, "value": entry["value"], "status": status,
            "confidence": entry.get("confidence"),
            "evidence_text": evidence,
            "reason": entry.get("reason", "saved read replayed offline")}


def _cap_field(field: dict, cap: str, issues: list[str]) -> bool:
    """Demote accept -> cap (review/abstain); True if changed."""
    if field.get("status") != "accept":
        return False
    field["status"] = cap
    for issue in issues:
        if issue not in field.setdefault("issues", []):
            field["issues"].append(issue)
    return True


def reverify_row(row: dict, second_read_expected: bool | None = None
                 ) -> tuple[dict, str, list[str]]:
    """Re-run current verify_extraction on a saved row, replaying the
    run's own second-read/recheck/injection outcomes on top.

    Returns (verified_fields, routing, warnings). model_status comes
    from the saved field when present (post-fix runs), else is
    recovered by parsing raw_response; if neither works the row is
    warned as model_status_unrecoverable (see module docstring).
    The model_status key is always passed (even when None) so a
    saved model field with missing confidence flags
    invalid_confidence in verify.py instead of re-verifying green
    as if it were a parser read.
    """
    saved = {k: v for k, v in row_fields(row).items()
             if isinstance(v, dict)}
    warnings: list[str] = []
    raw = row.get("raw_response") or ""
    recovered: dict[str, str] = {}
    if raw and any(f.get("model_status") is None for f in saved.values()):
        parsed = parse_extraction_response(raw, list(saved))
        if any("unparseable_model_output" in (f.get("issues") or [])
               for f in parsed.values()):
            warnings.append("model_status_unrecoverable")
        else:
            recovered = {name: f["status"] for name, f in parsed.items()}
    elif any(f.get("model_status") is None and f.get("status") == "accept"
             for f in saved.values()):
        # No raw response to recover from: an accepted field might
        # have been a model review the old verify upgraded.
        warnings.append("model_status_unrecoverable")

    fields = {}
    for name, field in saved.items():
        fields[name] = {
            "value": field.get("value"),
            "confidence": field.get("confidence"),
            "evidence_text": field.get("evidence_text", ""),
            "model_status": field.get("model_status",
                                      recovered.get(name)),
        }
    critical = {name for name, f in saved.items() if f.get("critical")}
    ground_truth = row.get("ground_truth") or {}
    critical |= {name for name, gt in ground_truth.items()
                 if isinstance(gt, dict) and gt.get("critical")}
    expected = list(dict.fromkeys([*saved, *ground_truth]))

    # Replay saved crop-recheck outcomes through verify's own recheck
    # semantics (agree clears soft issues only; disagree/abstain ->
    # abstain; inconclusive/hard issue -> review).
    saved_rechecks = {name: f["recheck"] for name, f in saved.items()
                      if isinstance(f.get("recheck"), dict)}
    recheck_reader = None
    if saved_rechecks:
        def recheck_reader(doc_id, field_name, current_value):
            return _normalise_saved_read(
                field_name, saved_rechecks.get(field_name))

    verified = verify_extraction(
        {"doc_id": row.get("doc_id"), "doc_type": row.get("doc_type"),
         "language": row.get("language"), "fields": fields},
        model_output_text=raw, critical_fields=critical,
        recheck=recheck_reader, expected_fields=expected,
        # Extra medicine rows (_2/_3) are optional schema, mirroring
        # kaggle_smoke: wholly-empty groups do not force red on
        # re-verification either; partial groups still count.
        optional_fields={n for n in expected
                         if n.rsplit("_", 1)[-1].isdigit()})
    out_fields = verified["fields"]

    # Saved recheck/second-read issue caps: even if the saved read
    # dict is missing or now looks agreeing, a demotion the run
    # recorded must not be resurrected by re-verification.
    for name, saved_field in saved.items():
        out = out_fields.get(name)
        if out is None:
            continue
        issues = [i for i in (saved_field.get("issues") or [])
                  if isinstance(i, str)]
        if any(i in ("recheck_disagreed", "recheck_abstained")
               for i in issues):
            if _cap_field(out, "abstain",
                          [i for i in issues if i.startswith("recheck_")]):
                warnings.append("recheck_demotion_preserved")
        elif any(i in ("recheck_inconclusive",
                       "recheck_agreed_but_hard_issue") for i in issues):
            if _cap_field(out, "review",
                          [i for i in issues if i.startswith("recheck_")]):
                warnings.append("recheck_demotion_preserved")
        demoted = [i for i in issues if i.startswith("second_read_")]
        if demoted and _cap_field(out, "review", demoted):
            if saved_field.get("second_read") is not None:
                out["second_read"] = saved_field["second_read"]
            warnings.append("second_read_demotion_preserved")

    # Replay the blind second read itself where its evidence survives:
    # per-field saved dict first, else the saved second raw response.
    # Row-level injection/error flags abstain every confirmation, as
    # they did live. If the run claims a second read but no evidence
    # survives for an accepted critical field, that field is
    # unconfirmable offline -> review, not a silent resurrect.
    second_raw = row.get("second_read_raw_response") or ""
    parsed_second: dict = {}
    if second_raw:
        parsed_second = parse_extraction_response(second_raw, list(saved))
        if any("unparseable_model_output" in (f.get("issues") or [])
               for f in parsed_second.values()):
            parsed_second = {}
    second_injection = bool(row.get("second_read_injection_detected")) or \
        bool(second_raw and detect_injection(second_raw))
    has_second_evidence = bool(
        second_raw or second_injection or row.get("second_read_error")
        or any(isinstance(f.get("second_read"), dict)
               for f in saved.values())
        or any(isinstance(i, str) and i.startswith("second_read_")
               for f in saved.values() for i in (f.get("issues") or [])))
    if second_read_expected is None:
        second_read_expected = has_second_evidence or \
            row.get("second_read_generations") == 1
    if has_second_evidence or second_read_expected:
        def second_reader(doc_id, field_name, current_value):
            if row.get("second_read_error") or second_injection:
                return {"field": field_name, "value": None,
                        "status": "abstain", "confidence": None,
                        "evidence_text": "",
                        "reason": "second-read error/injection in saved run"}
            entry = saved.get(field_name, {}).get("second_read")
            if not isinstance(entry, dict):
                entry = parsed_second.get(field_name)
            if not isinstance(entry, dict):
                warnings.append("second_read_unrecoverable")
                return {"field": field_name, "value": None,
                        "status": "abstain", "confidence": None,
                        "evidence_text": "",
                        "reason": "no saved second-read evidence for field"}
            return _normalise_saved_read(field_name, entry)

        verified = apply_second_read(verified, second_reader, critical)
        out_fields = verified["fields"]

    # A saved injection flag stays red even when the truncated raw
    # response no longer contains the injection text.
    injection = bool(verified.get("injection_detected")) or \
        bool(row.get("injection_detected"))
    if row.get("injection_detected") and \
            not verified.get("injection_detected"):
        warnings.append("saved_injection_preserved")
        for name, out in out_fields.items():
            if name in critical:
                _cap_field(out, "review",
                           ["prompt_injection_in_document"])
    if injection or any(f.get("status") == "abstain" and f.get("critical")
                        for f in out_fields.values()):
        routing = "red"
    elif any(f.get("status") != "accept" for f in out_fields.values()):
        routing = "amber"
    else:
        routing = "green"
    return out_fields, routing, warnings


# --------------------------------------------------------------------------
# Baseline comparison (only when the fields actually exist)
# --------------------------------------------------------------------------

def _baseline_problems(entry: dict) -> list[str]:
    """Internal-consistency problems in a claimed baseline entry."""
    problems = []
    for key in ("coverage_pct", "silent_error_rate_pct",
                "field_accuracy_pct"):
        value = entry.get(key)
        if value is not None and (not isinstance(value, (int, float))
                                  or isinstance(value, bool)
                                  or not math.isfinite(float(value))
                                  or not 0.0 <= float(value) <= 100.0):
            problems.append(f"{key}={value!r} outside [0, 100]")
    silent, critical = entry.get("silent_errors"), \
        entry.get("critical_fields")
    if isinstance(silent, (int, float)) and \
            isinstance(critical, (int, float)):
        if silent < 0 or critical < 0 or silent > critical:
            problems.append(
                f"silent_errors={silent} > critical_fields={critical}")
        rate = entry.get("silent_error_rate_pct")
        if critical and isinstance(rate, (int, float)) and \
                abs(float(rate) - 100.0 * silent / critical) > 0.15:
            problems.append(
                f"silent_error_rate_pct={rate} != "
                f"{round(100.0 * silent / critical, 1)} from counts")
    return problems


def baseline_metrics(data: dict, rows: list[dict]) -> dict[str, dict]:
    """{baseline_name: metrics + provenance} -- derived where possible.

    Per-row baseline fields saved in the file (kaggle_smoke.py saves
    raw_model and verification_no_second_read per row) are recomputed
    here from those rows: ``derived=True``. Embedded top-level /
    eval.py-shape numbers cannot be recomputed from this file, so
    they are carried only as ``derived=False`` with provenance and
    internal-consistency problems flagged -- never presented as if
    derived from this run. When no per-row raw baseline exists but
    every scored field carries a saved model_status, the
    model-raw-no-verification ablation is derived from the rows.
    """
    out: dict[str, dict] = {}
    results = data.get("results")
    if isinstance(results, list):
        for entry in results:
            if isinstance(entry, dict) and entry.get("baseline") and \
                    "coverage_pct" in entry:
                metrics = {
                    "coverage_pct": entry["coverage_pct"],
                    "silent_error_rate_pct":
                        entry.get("silent_error_rate_pct"),
                    "silent_errors": entry.get("silent_errors"),
                    "critical_fields": entry.get("critical_fields"),
                    "field_accuracy_pct": entry.get("field_accuracy_pct"),
                    "derived": False,
                    "provenance": (
                        "embedded eval.py-shape results in file "
                        f"(smoke_test_only={data.get('smoke_test_only')}, "
                        f"seed={data.get('seed')}); synthetic parser "
                        "smoke numbers, NOT recomputed from rows"),
                }
                metrics["problems"] = _baseline_problems(metrics)
                out[entry["baseline"]] = metrics
    embedded = data.get("baselines")
    if isinstance(embedded, dict):
        for name, entry in embedded.items():
            if isinstance(entry, dict) and "coverage_pct" in entry:
                metrics = dict(entry)
                metrics["derived"] = False
                metrics["provenance"] = (
                    "embedded baselines dict in file; "
                    "NOT recomputed from rows")
                metrics["problems"] = _baseline_problems(metrics)
                out[name] = metrics
    # Per-row baselines: {"baselines": {name: {"fields": {...}}}} per row.
    per_row: dict[str, list] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            continue
        for name, entry in (row.get("baselines") or {}).items():
            if isinstance(entry, dict):
                fields = entry.get("verified_fields") or entry.get("fields")
                if isinstance(fields, dict):
                    per_row[name].append((row, fields))
    for name, pairs in per_row.items():
        counter = _new_counter()
        for row, fields in pairs:
            _score_into(counter, row, fields)
        metrics = _metrics(counter)
        metrics["derived"] = True
        metrics["provenance"] = (
            "recomputed by analyze_results from per-row baseline "
            "fields saved in this file (same rows/ground truth)")
        metrics["rows_in_file"] = len(rows)
        metrics["partial"] = len(pairs) < len(rows)
        metrics["problems"] = []
        out[name] = metrics
    # Derived ablation when the runner did not save per-row baselines:
    # accept exactly what the model itself accepted, no verification.
    if rows and "raw_model" not in out and \
            "model_raw_no_verification_derived" not in out:
        complete = all(
            isinstance(row, dict) and all(
                isinstance(row_fields(row).get(name), dict) and
                row_fields(row)[name].get("model_status") in
                ("accept", "review", "abstain")
                for name, gt in (row.get("ground_truth") or {}).items()
                if not (isinstance(gt, dict) and gt.get("value") is None))
            for row in rows)
        if complete:
            counter = _new_counter()
            for row in rows:
                raw_fields = {
                    name: {"value": f.get("value"),
                           "status": f.get("model_status")
                           if f.get("value") is not None else "abstain"}
                    for name, f in row_fields(row).items()
                    if isinstance(f, dict)}
                _score_into(counter, row, raw_fields)
            metrics = _metrics(counter)
            metrics["derived"] = True
            metrics["provenance"] = (
                "derived by analyze_results from saved model_status "
                "on the same rows (model accept, no verification, "
                "no second read)")
            metrics["rows_in_file"] = len(rows)
            metrics["partial"] = False
            metrics["problems"] = []
            out["model_raw_no_verification_derived"] = metrics
    return out


def _second_read_claimed(data: dict) -> bool | None:
    """True/False/None(unknown) from claimed provenance."""
    claimed = data.get("second_read")
    if claimed == "off":
        return False
    if claimed:
        return True
    prov = data.get("provenance")
    if isinstance(prov, dict) and isinstance(prov.get("second_read"), bool):
        return prov["second_read"]
    return None


def derive_provenance(data: dict, rows: list[dict]) -> tuple[dict, list[str]]:
    """Claimed provenance next to counts derived from the rows.

    Warnings fire where quoting the numbers without their conditions
    would mislead: second read off/unknown, TEXT-fallback or
    on-the-fly inputs, dead 8bit mode, missing model/mode/dataset,
    claimed-vs-derived second-read/code/dataset mismatches.
    """
    warnings: list[str] = []
    prov = data.get("provenance") if isinstance(
        data.get("provenance"), dict) else {}
    claimed = {key: data.get(key) for key in (
        "model", "mode", "dataset", "images_dir", "extra_medicine_rows",
        "second_read", "crop_recheck", "smoke_test_only", "complete",
        "documents", "documents_requested") if data.get(key) is not None}
    if prov:
        claimed["run_provenance"] = prov

    def classify_input(mode) -> str:
        text = str(mode or "")
        if text.startswith("pre-rendered image"):
            return "pre_rendered_image"
        if text.startswith("TEXT fallback"):
            return "text_fallback_not_vision"
        if text.startswith("on-the-fly image"):
            return "on_the_fly_image"
        return "unknown" if not text else text

    dict_rows = [r for r in rows if isinstance(r, dict)]
    input_counts = Counter(classify_input(r.get("input_mode"))
                           for r in dict_rows)
    accepted_missing_conf = 0
    accepted_critical = 0
    accepted_critical_second = 0
    for row in dict_rows:
        for field in row_fields(row).values():
            if not isinstance(field, dict) \
                    or field.get("status") != "accept":
                continue
            if not _confidence_usable(field.get("confidence")):
                accepted_missing_conf += 1
            if field.get("critical"):
                accepted_critical += 1
                if isinstance(field.get("second_read"), dict):
                    accepted_critical_second += 1
    derived = {
        "rows": len(rows),
        "unique_doc_ids": len({r.get("doc_id") for r in dict_rows
                                if r.get("doc_id") is not None}),
        "input_mode_counts": dict(input_counts),
        "routing_counts_saved": dict(Counter(
            str(r.get("routing") or "unknown") for r in dict_rows)),
        "doc_type_counts": dict(Counter(
            str(r.get("doc_type") or "unknown") for r in dict_rows)),
        "language_counts": dict(Counter(
            str(r.get("language") or "unknown") for r in dict_rows)),
        "injection_rows": sum(bool(r.get("injection_detected"))
                               for r in dict_rows),
        "second_read_rows_with_raw": sum(
            bool(r.get("second_read_raw_response")) for r in dict_rows),
        "second_read_error_rows": sum(
            bool(r.get("second_read_error")) for r in dict_rows),
        "extraction_error_rows": sum(
            bool(r.get("extraction_error")) for r in dict_rows),
        "second_read_injection_rows": sum(
            bool(r.get("second_read_injection_detected"))
            for r in dict_rows),
        "second_read_generations_total": sum(
            r["second_read_generations"] for r in dict_rows
            if isinstance(r.get("second_read_generations"), int)
            and not isinstance(r.get("second_read_generations"), bool)),
        "accepted_fields_missing_or_invalid_confidence":
            accepted_missing_conf,
        "accepted_critical_fields": accepted_critical,
        "accepted_critical_with_saved_second_read":
            accepted_critical_second,
    }
    if rows:
        for key in ("model", "mode", "dataset"):
            if not data.get(key):
                warnings.append(
                    f"provenance missing {key}: numbers cannot be "
                    "attributed to a model/mode/dataset")
        if data.get("mode") == "8bit":
            warnings.append(
                "mode=8bit is DEAD (vision LayerNorm failure); "
                "never report these numbers")
        second_claimed = _second_read_claimed(data)
        if second_claimed is False:
            warnings.append(
                "second_read=off: accepted critical fields were NOT "
                "blind-second-read confirmed; quote numbers as such")
        elif second_claimed is None:
            warnings.append(
                "second_read provenance absent: cannot claim "
                "second-read confirmation for these numbers")
        if input_counts.get("text_fallback_not_vision"):
            warnings.append(
                f"{input_counts['text_fallback_not_vision']} row(s) "
                "used TEXT fallback input -- not vision results")
        if input_counts.get("on_the_fly_image"):
            warnings.append(
                f"{input_counts['on_the_fly_image']} row(s) used "
                "on-the-fly rendered images (Devanagari may be boxes)")
        if derived["extraction_error_rows"]:
            warnings.append(
                f"{derived['extraction_error_rows']} row(s) recorded an "
                "extraction_error (generation failed; all-abstain row) "
                "-- coverage includes them in the denominator; name "
                "them in failure analysis, do not drop them")
        if accepted_missing_conf:
            warnings.append(
                f"{accepted_missing_conf} accepted field(s) saved "
                "with missing/invalid/low confidence -- re-verified "
                "metrics demote them; as-saved coverage is inflated")
        # Claimed run provenance vs the code/dataset on disk now:
        # a mismatch is exactly when re-verified != as-saved matters.
        code_hashes = prov.get("code_sha256")
        if isinstance(code_hashes, dict):
            differing = []
            for name, digest in code_hashes.items():
                path = ROOT / str(name)
                if path.is_file() and hashlib.sha256(
                        path.read_bytes()).hexdigest() != digest:
                    differing.append(str(name))
            derived["code_files_differing_from_run"] = differing
            if differing:
                warnings.append(
                    "code changed since the run ("
                    + ", ".join(differing)
                    + "); re-verified metrics use current code, "
                    "as-saved metrics use run code")
        dataset_digest = prov.get("dataset_sha256")
        dataset_path = Path(str(data.get("dataset") or ""))
        if dataset_digest and dataset_path.is_file():
            matches = hashlib.sha256(
                dataset_path.read_bytes()).hexdigest() == dataset_digest
            derived["dataset_sha256_matches_file"] = matches
            if not matches:
                warnings.append(
                    "dataset file on disk does not match the run's "
                    "dataset_sha256 provenance")
    return {"claimed": claimed, "derived_from_rows": derived}, warnings


# --------------------------------------------------------------------------
# Top-level analysis
# --------------------------------------------------------------------------

def analyze(data: dict, reverify: bool = True) -> dict:
    rows = extract_rows(data)
    report: dict = {
        "smoke_test_only": data.get("smoke_test_only"),
        "complete": data.get("complete"),
        "model": data.get("model"), "mode": data.get("mode"),
        "dataset": data.get("dataset"),
        "documents_in_file": len(rows),
        "embedded_metrics": data.get("metrics"),
        "baselines": baseline_metrics(data, rows),
        "warnings": [],
    }
    provenance, provenance_warnings = derive_provenance(data, rows)
    report["provenance"] = provenance
    report["warnings"].extend(provenance_warnings)
    for name, metrics in report["baselines"].items():
        if not metrics.get("derived"):
            report["warnings"].append(
                f"baseline {name!r} is embedded, not recomputed from "
                "rows in this file -- unverified provenance, do not "
                "quote as derived from this run")
        if metrics.get("problems"):
            report["warnings"].append(
                f"baseline {name!r} internally inconsistent: "
                + "; ".join(metrics["problems"]))
        if metrics.get("partial"):
            report["warnings"].append(
                f"baseline {name!r} present on only "
                f"{metrics.get('documents')}/{len(rows)} row(s); "
                "its denominators differ from the headline")
    if data.get("smoke_test_only"):
        report["warnings"].append(
            "smoke_test_only=true: subset run, numbers are NOT results")
    if data.get("complete") is False:
        report["warnings"].append(
            "complete=false: partial run (crash/timeout mid-way?)")
    # Integrity: a 1-row file claiming documents:84, duplicate
    # doc_ids, or impossible second-read generation counts must warn,
    # never silently produce a headline.
    for key in ("documents", "documents_requested"):
        claimed = data.get(key)
        if isinstance(claimed, int) and rows and claimed != len(rows) \
                and not (key == "documents_requested"
                         and data.get("complete") is False):
            report["warnings"].append(
                f"{key}={claimed} but {len(rows)} row(s) in file")
    ids = [r.get("doc_id") for r in rows if isinstance(r, dict)]
    dupes = sorted({i for i in ids if i is not None and ids.count(i) > 1})
    if dupes:
        report["warnings"].append(f"duplicate doc_id rows: {dupes}")
    if any(not isinstance(r, dict) for r in rows):
        report["warnings"].append("non-object row(s) in results file")
    gens = [r.get("second_read_generations") for r in rows
            if isinstance(r, dict) and "second_read_generations" in r]
    if gens and any(not isinstance(g, int) or isinstance(g, bool)
                    or g not in (0, 1) for g in gens):
        report["warnings"].append(
            f"second_read_generations outside {{0,1}} per doc: {gens}")
    report["second_read_generations_total"] = (
        sum(g for g in gens if isinstance(g, int)) if gens else None)
    if data.get("second_read") not in (None, "off") and rows and not gens:
        report["warnings"].append(
            "second_read claimed on but no per-row generation counts")
    if not rows:
        report["warnings"].append(
            "no per-document rows found; only embedded/baseline "
            "metrics can be reported")
        return report

    original, breakdowns, silent = score_rows(
        rows, lambda row: (row_fields(row), row.get("routing")))
    report["original"] = original
    report["original_breakdowns"] = breakdowns
    report["original_silent_errors"] = silent

    embedded = data.get("metrics") or {}
    for key in ("coverage_pct", "silent_error_rate_pct", "silent_errors",
                "absent_fields", "absent_accepted",
                "critical_absent_fields", "critical_absent_accepted"):
        if key in embedded and embedded[key] != original.get(key):
            report["warnings"].append(
                f"embedded metrics disagree with recomputed original: "
                f"{key} file={embedded[key]} recomputed={original.get(key)}")

    if reverify:
        warning_counts: Counter = Counter()
        cache: dict[int, tuple] = {}

        second_expected = _second_read_claimed(data)

        def fields_for_row(row):
            key = id(row)
            if key not in cache:
                fields, routing, warnings = reverify_row(
                    row, second_read_expected=second_expected)
                warning_counts.update(warnings)
                cache[key] = (fields, routing)
            return cache[key]

        reverified, rv_breakdowns, rv_silent = score_rows(rows, fields_for_row)
        report["reverified"] = reverified
        report["reverified_breakdowns"] = rv_breakdowns
        report["reverified_silent_errors"] = rv_silent
        report["reverify_warning_counts"] = dict(warning_counts)
        if warning_counts.get("model_status_unrecoverable"):
            report["warnings"].append(
                f"{warning_counts['model_status_unrecoverable']} row(s): "
                "model_status unrecoverable (raw_response truncated/"
                "missing and no saved model_status) -- re-verified "
                "coverage is an upper bound, silent errors a lower bound")
        for code, text in (
                ("second_read_unrecoverable",
                 "accepted critical field(s) with no saved second-read "
                 "evidence in a second-read run -- demoted to review "
                 "in re-verified metrics, not resurrected"),
                ("second_read_demotion_preserved",
                 "saved second-read demotion(s) preserved in "
                 "re-verified metrics"),
                ("recheck_demotion_preserved",
                 "saved recheck demotion(s) preserved in "
                 "re-verified metrics"),
                ("saved_injection_preserved",
                 "row(s) kept red from saved injection_detected "
                 "although truncated raw_response no longer shows it")):
            if warning_counts.get(code):
                report["warnings"].append(
                    f"{warning_counts[code]} {text}")
    # Dedupe, preserving order.
    report["warnings"] = list(dict.fromkeys(report["warnings"]))
    return report


def _fmt_metrics(label: str, m: dict) -> list[str]:
    ci = m["silent_error_ci"]
    lines = [
        f"{label}: coverage {m['coverage_pct']}% "
        f"({m['accepted']}/{m['scored_fields']} fields), "
        f"field_acc {m['field_accuracy_pct']}%, "
        f"silent {m['silent_error_rate_pct']}% "
        f"({m['silent_errors']}/{m['critical_fields']} critical, "
        f"Wilson 95% CI [{ci['wilson_95_lo_pct']}%, "
        f"{ci['wilson_95_hi_pct']}%])",
        f"  statuses (scored fields): {m['status_counts']}  "
        f"routing: {m['routing_counts']}  "
        f"absent-field accepted: {m['absent_accepted']}/{m['absent_fields']} "
        f"(critical absent accepted: "
        f"{m.get('absent_critical_accepted', 0)}/"
        f"{m.get('absent_critical_fields', 0)}; extra accepted with no "
        f"ground truth: {m.get('extra_accepted_no_ground_truth', 0)}/"
        f"{m.get('extra_fields_no_ground_truth', 0)})",
    ]
    return lines


def format_report(report: dict, compare: dict | None = None) -> str:
    lines = []
    meta = {k: report.get(k) for k in
            ("model", "mode", "dataset", "smoke_test_only", "complete")
            if report.get(k) is not None}
    lines.append(f"Documents in file: {report['documents_in_file']}  {meta}")
    provenance = report.get("provenance") or {}
    if provenance:
        claimed = {k: v for k, v in (provenance.get("claimed") or {}).items()
                   if k != "run_provenance"}
        lines.append(f"Provenance claimed: {claimed}")
        lines.append("Provenance derived from rows: "
                     f"{provenance.get('derived_from_rows')}")
    for warning in report["warnings"]:
        lines.append(f"WARNING: {warning}")
    if compare:
        mismatched = [key for key in ("model", "mode", "dataset")
                      if compare.get(key) and report.get(key)
                      and compare.get(key) != report.get(key)]
        if mismatched:
            lines.append(
                "WARNING: compare file differs on "
                + ", ".join(mismatched)
                + " -- baseline comparison is across different "
                "runs/conditions, not a same-run ablation")
        for warning in compare.get("warnings") or []:
            lines.append(f"WARNING (compare file): {warning}")
    headline = None
    if "original" in report:
        lines += _fmt_metrics("As saved (original verify)", report["original"])
        headline = report["original"]
    if "reverified" in report:
        lines += _fmt_metrics("Re-verified (current verify.py)",
                              report["reverified"])
        headline = report["reverified"]
        orig = report["original"]
        lines.append(
            f"  delta from current fixes: coverage "
            f"{round(headline['coverage_pct'] - orig['coverage_pct'], 1):+}pp, "
            f"silent {headline['silent_errors'] - orig['silent_errors']:+d} "
            f"errors")
    breakdowns = report.get("reverified_breakdowns") or \
        report.get("original_breakdowns") or {}
    for key in ("language", "doc_type", "variant"):
        groups = breakdowns.get(key) or {}
        if len(groups) > 1:
            lines.append(f"Per-{key} ({'re-verified' if 'reverified' in report else 'as saved'}):")
            for group, m in groups.items():
                ci = m["silent_error_ci"]
                lines.append(
                    f"  {group:<22} docs {m['documents']:<3} coverage "
                    f"{m['coverage_pct']}%  silent "
                    f"{m['silent_error_rate_pct']}% "
                    f"({m['silent_errors']}/{m['critical_fields']}, "
                    f"Wilson hi {ci['wilson_95_hi_pct']}%)  "
                    f"statuses {m['status_counts']}")
    silent = report.get("reverified_silent_errors",
                         report.get("original_silent_errors", []))
    if silent:
        lines.append(f"Silent errors ({len(silent)}):")
        for entry in silent[:50]:
            lines.append(f"  {entry['doc_id']} {entry['field']}: "
                         f"gt={entry['ground_truth']!r} "
                         f"accepted={entry['accepted_value']!r} "
                         f"[{entry['language']}/{entry['variant']}]")
        if len(silent) > 50:
            lines.append(f"  ... and {len(silent) - 50} more (use --json)")
    baselines = dict(report.get("baselines") or {})
    if compare:
        for name, m in (compare.get("baselines") or {}).items():
            baselines.setdefault(name, m)
        if "reverified" in compare or "original" in compare:
            compare_metrics = dict(compare.get(
                "reverified", compare.get("original")))
            compare_metrics["derived"] = True
            compare_metrics["provenance"] = (
                "recomputed from compare file rows; check "
                "model/mode/dataset match before comparing")
            baselines["compare_file"] = compare_metrics
    if baselines:
        lines.append("Baseline comparison:")
        if headline:
            lines.append(f"  {'this run':<24} coverage "
                         f"{headline['coverage_pct']}%  silent "
                         f"{headline['silent_error_rate_pct']}% "
                         f"({headline['silent_errors']}/"
                         f"{headline['critical_fields']})")
        for name, m in baselines.items():
            label = ("derived from rows" if m.get("derived")
                     else "embedded, unverified")
            if m.get("problems"):
                label += "; INCONSISTENT -- do not quote"
            if m.get("partial"):
                label += f"; partial {m.get('documents')}/" \
                         f"{m.get('rows_in_file')} rows"
            lines.append(f"  {name:<24} coverage {m.get('coverage_pct')}%  "
                         f"silent {m.get('silent_error_rate_pct')}% "
                         f"({m.get('silent_errors')}/"
                         f"{m.get('critical_fields')})  [{label}]")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Coverage / silent-error / Wilson CI / per-language "
                    "analysis of a kaggle_smoke.py results JSON, "
                    "re-verified with current verify.py by default.")
    ap.add_argument("results", type=Path,
                    help="results JSON from kaggle_smoke.py "
                         "(or eval.py --json for baseline-only input)")
    ap.add_argument("--compare", type=Path, default=None,
                    help="second file for baseline comparison: "
                         "eval.py --json output or another results JSON")
    ap.add_argument("--no-reverify", action="store_true",
                    help="score fields exactly as saved; do not re-apply "
                         "current verify.py logic")
    ap.add_argument("--json", action="store_true",
                    help="emit the full report as JSON instead of text")
    args = ap.parse_args()

    report = analyze(load_results(args.results),
                     reverify=not args.no_reverify)
    compare = None
    if args.compare:
        compare = analyze(load_results(args.compare),
                          reverify=not args.no_reverify)
    if args.json:
        print(json.dumps({"report": report, "compare": compare},
                         indent=2, ensure_ascii=False, default=str))
    else:
        print(format_report(report, compare))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
