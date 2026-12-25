#!/usr/bin/env python3
"""One-command eval:  python3 eval.py [--seed 42] [--json] [--calibration]

Runs the 3 baselines over the 84-document synthetic set (dataset v2:
Devanagari/code-mixed field labels for hi/mr/mixed docs) and prints
field accuracy, critical-field accuracy, silent-error rate, abstention
rate and coverage, overall and broken down per language
(en/hi/mr/mixed). It also reports confidence calibration (reliability
bins + ECE-style summary; ``--calibration`` expands the bin table),
per-baseline latency (ms/doc, local CPU) and cost notes. Existing
output keys/tables are unchanged; the new sections are additive.

IMPORTANT: these are pipeline smoke-test numbers from deterministic text
parsers on synthetic rendered text. They are NOT Patram performance and
must never be presented as such. Real numbers require the gated weights
on a 20GB+ GPU (see TODO.md).

Metric definitions (scored fields = ground truth is not null):
  coverage             = accepted / scored
  abstention_rate      = (review + abstain) / scored
  field_accuracy       = correct accepted / accepted
  critical_accuracy    = correct accepted critical / accepted critical
  silent_error_rate    = wrong accepted critical / scored critical
                         (accepted-but-wrong is the error Track 3 exists
                         to eliminate; denominator is all critical fields
                         so abstaining cannot hide it)
  calibration          = reliability bins (mean confidence vs empirical
                         correctness) + ECE/MCE/Brier over scored fields
                         that carry a numeric confidence and a value.
                         The deterministic baselines emit confidence=None
                         on purpose, so their ECE is reported as not
                         applicable (null), never imputed. The machinery
                         is for the real Patram run, whose model emits
                         confidences. Status reliability (correctness of
                         the underlying value by accept/review/abstain)
                         is reported alongside: it is the smoke-set
                         analogue that does have data.
  latency              = wall-clock ms/doc for run_baseline only
                         (parse + verification; excludes dataset
                         generation), local CPU, repeated passes, median
                         reported. Parser latency says nothing about
                         Patram GPU latency.
  hallucination_rate   = accepted absent fields / absent fields, where
                         absent = ground-truth value is null. Inventing
                         a value for a field that is not in the document
                         is scored separately, never folded into (or
                         hidden by) the scored-field metrics above.
                         Value-present-but-not-accepted absent fields
                         are counted too. Note the current generator
                         only drops non-critical fields, so the absent
                         denominator is small and non-critical only.
  expected_action      = exact match of system status vs ground-truth
                         expected_action (when present), plus
                         safe_or_safer (actual caution >= expected,
                         accept < review < abstain: abstaining where
                         review was expected is safe, not an error),
                         unsafe_accepts (accepted where review/abstain
                         was expected) and the full confusion matrix.
  coverage_risk_curve  = over confidence thresholds 0.50-0.95: accept
                         iff confidence >= threshold, over scored
                         value-present fields carrying a confidence.
                         Coverage = accepted / that population;
                         selective risk = wrong accepted / accepted;
                         silent-error rate keeps the headline
                         denominator (scored critical in population).
                         Parsers emit confidence=None, so on the smoke
                         set this is n/a with an explicit count, never
                         imputed; it applies to real model confidences.
  silent_error_ci      = Wilson 95% interval for the silent-error
                         proportion, plus the rule-of-three upper bound
                         (3/n) when zero are observed. Zero observed in
                         n fields is NOT proof of a zero rate, and
                         fields within a document/template are
                         correlated, so effective n is smaller and the
                         true bound wider than either interval.
  ablation_ladder      = raw -> +rules -> +injection -> +cross-field
                         -> +recheck, coverage/silent-error per rung.
                         verify.py exposes no layer flags, so the
                         ladder is an eval-side wrapper reusing its
                         primitives (validate_field, detect_injection,
                         cross_field_issues, recheck stub) over the
                         strict parse; the raw rung is the naive parse.
                         +rules accept set equals rules_only (non-accepts
                         split review/abstain per verify semantics) and
                         +recheck equals full_verification on this set;
                         tests pin both equivalences so drift fails loud.
                         The recheck stub always abstains, so +recheck
                         cannot recover coverage until a real recheck
                         exists; it only moves review -> abstain.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import Counter

from pramaan.baselines import BASELINES, parse, run_baseline
from pramaan.calibration import calibration_summary
from pramaan.generator import FIELD_SPECS, generate_documents
from pramaan.verify import (PatramCropRecheckStub, cross_field_issues,
                               detect_injection, validate_field)


def _equal(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    return str(a) == str(b)


LANGUAGES = ("en", "hi", "mr", "mixed")


def _new_counter() -> dict:
    return {"documents": 0, "scored": 0, "accepted": 0, "correct": 0,
            "crit_scored": 0, "crit_accepted": 0, "crit_correct": 0,
            "crit_silent": 0,
            # Absent fields (ground-truth null), scored separately.
            "absent": 0, "absent_accepted": 0,
            "absent_crit": 0, "absent_crit_accepted": 0}


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple:
    """Wilson score interval (lo, hi) as proportions for k successes in n.

    Returns (None, None) when n == 0: no denominator, no interval --
    never a fabricated 0. Raises on impossible counts rather than
    silently clamping a scoring bug.
    """
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"need 0 <= k <= n, got k={k}, n={n}")
    if n == 0:
        return (None, None)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def proportion_ci(k: int, n: int) -> dict:
    """Rate + Wilson 95% CI + rule-of-three bound (zero-event case only).

    The rule of three: with 0 events in n trials, the 95% upper bound
    is approximately 3/n. It is reported only when k == 0, where the
    approximation applies; otherwise it is null, not a number.
    """
    lo, hi = wilson_interval(k, n)
    pct2 = lambda x: round(100 * x, 2) if x is not None else None
    return {
        "k": k,
        "n": n,
        "rate_pct": round(100 * k / n, 2) if n else None,
        "wilson_95_lo_pct": pct2(lo),
        "wilson_95_hi_pct": pct2(hi),
        "rule_of_three_upper_pct": (
            round(300 / n, 2) if k == 0 and n else None),
    }


def _silent_error_interpretation(k: int, n: int) -> str:
    ci = proportion_ci(k, n)
    if n == 0:
        return ("No critical fields scored, so no silent-error rate or "
                "interval exists. Synthetic smoke set only.")
    if k == 0:
        return (f"0 silent errors observed in {n} critical fields is not "
                f"proof of a zero rate: 95% upper bound "
                f"{ci['wilson_95_hi_pct']}% (Wilson), "
                f"{ci['rule_of_three_upper_pct']}% (rule of three). Fields "
                f"within a document/template are correlated, so effective "
                f"n is smaller and the true bound is wider. Synthetic "
                f"smoke set only, NOT Patram performance.")
    return (f"{k} silent errors in {n} critical fields "
            f"({ci['rate_pct']}%, Wilson 95% CI "
            f"[{ci['wilson_95_lo_pct']}%, {ci['wilson_95_hi_pct']}%]). "
            f"Fields within a document/template are correlated, so "
            f"effective n is smaller and the true interval is wider. "
            f"Synthetic smoke set only, NOT Patram performance.")


def _metrics(c: dict) -> dict:
    pct = lambda n, d: round(100 * n / d, 1) if d else 0.0
    return {
        "documents": c["documents"],
        "scored_fields": c["scored"],
        "coverage_pct": pct(c["accepted"], c["scored"]),
        "abstention_rate_pct": pct(c["scored"] - c["accepted"], c["scored"]),
        "field_accuracy_pct": pct(c["correct"], c["accepted"]),
        "critical_accuracy_pct": pct(c["crit_correct"], c["crit_accepted"]),
        "silent_error_rate_pct": pct(c["crit_silent"], c["crit_scored"]),
        "silent_errors": c["crit_silent"],
        "critical_fields": c["crit_scored"],
        # Additive: uncertainty on the silent-error rate, and absent-
        # field hallucination. Rate is null (not 0.0) when there were
        # no absent fields to hallucinate on.
        "silent_error_ci": proportion_ci(c["crit_silent"], c["crit_scored"]),
        "absent_fields": c["absent"],
        "hallucinated_accepted": c["absent_accepted"],
        "hallucination_rate_pct": (
            round(100 * c["absent_accepted"] / c["absent"], 1)
            if c["absent"] else None),
    }


def evaluate(baseline: str, docs: list[dict]) -> dict:
    overall = _new_counter()
    by_language = {lang: _new_counter() for lang in LANGUAGES}
    failures: Counter = Counter()
    calibration_pairs: list[tuple] = []
    # Correctness of the underlying value by routing status. For
    # review/abstain this is counterfactual ("would have been correct
    # if accepted"), which is what shows abstention is buying safety.
    status_reliability = {
        status: {"n": 0, "value_present": 0, "value_correct": 0}
        for status in ("accept", "review", "abstain")
    }
    # Absent-field (ground-truth null) detail beyond the counter keys:
    # a value invented but flagged review/abstain is still an invention,
    # just not a silent one, so it is counted separately.
    absent_detail = {"value_present": 0, "value_present_not_accepted": 0}
    # expected_action scoring over every ground-truth field carrying
    # one, absent fields included (expected abstain there).
    caution = {"accept": 0, "review": 1, "abstain": 2}
    expected_action = {
        "n": 0, "exact": 0, "safe_or_safer": 0, "unsafe_accepts": 0,
        "over_abstentions": 0,
        "confusion": {exp: {act: 0 for act in caution} for exp in caution},
    }
    # (confidence, value_correct, critical) for the coverage-risk
    # curve; same population as calibration pairs.
    curve_records: list[tuple] = []
    for doc in docs:
        lang = doc.get("language", "unknown")
        if lang not in by_language:
            by_language[lang] = _new_counter()
        counters = (overall, by_language[lang])
        for c in counters:
            c["documents"] += 1
        result = run_baseline(baseline, doc)
        for name, gt in doc["ground_truth"].items():
            field = result["fields"][name]
            exp = gt.get("expected_action")
            if exp in caution and field["status"] in caution:
                expected_action["n"] += 1
                expected_action["exact"] += field["status"] == exp
                expected_action["safe_or_safer"] += (
                    caution[field["status"]] >= caution[exp])
                expected_action["unsafe_accepts"] += (
                    exp != "accept" and field["status"] == "accept")
                expected_action["over_abstentions"] += (
                    exp == "accept" and field["status"] != "accept")
                expected_action["confusion"][exp][field["status"]] += 1
            if gt["value"] is None:
                # Absent field: accepting any value here is a
                # hallucination. Scored separately, never in the
                # scored-field denominators above.
                is_accepted = field["status"] == "accept"
                for c in counters:
                    c["absent"] += 1
                    c["absent_accepted"] += is_accepted
                    if gt["critical"]:
                        c["absent_crit"] += 1
                        c["absent_crit_accepted"] += is_accepted
                absent_detail["value_present"] += field["value"] is not None
                absent_detail["value_present_not_accepted"] += (
                    field["value"] is not None and not is_accepted)
                continue
            is_accepted = field["status"] == "accept"
            is_correct = is_accepted and _equal(field["value"], gt["value"])
            for c in counters:
                c["scored"] += 1
                c["accepted"] += is_accepted
                c["correct"] += is_correct
                if gt["critical"]:
                    c["crit_scored"] += 1
                    c["crit_accepted"] += is_accepted
                    c["crit_correct"] += is_correct
                    if is_accepted and not is_correct:
                        c["crit_silent"] += 1
            if gt["critical"] and is_accepted and not is_correct:
                failures[doc["variant"]] += 1
            value_correct = field["value"] is not None and _equal(field["value"], gt["value"])
            # Calibration pair only when there is a value to be right or
            # wrong about; confidence=None pairs are counted as skipped
            # inside calibration_summary, never imputed.
            if field["value"] is not None:
                calibration_pairs.append((field.get("confidence"), value_correct))
                curve_records.append((field.get("confidence"), value_correct,
                                      bool(gt["critical"])))
            sr = status_reliability.setdefault(
                field["status"], {"n": 0, "value_present": 0, "value_correct": 0})
            sr["n"] += 1
            sr["value_present"] += field["value"] is not None
            sr["value_correct"] += value_correct
    for sr in status_reliability.values():
        sr["value_correct_pct"] = (
            round(100 * sr["value_correct"] / sr["value_present"], 1)
            if sr["value_present"] else None)
    row = {"baseline": baseline, **_metrics(overall)}
    # Keep the historical top-level shape: documents was not in the
    # overall row before the per-language breakdown was added.
    del row["documents"]
    row["silent_errors_by_variant"] = dict(failures)
    row["by_language"] = {lang: _metrics(c) for lang, c in by_language.items()}
    # Additive keys (smoke-only, like everything here). Calibration ECE
    # is null for the current baselines: they emit no confidence.
    row["calibration"] = calibration_summary(calibration_pairs)
    row["status_reliability"] = status_reliability
    # Additive hardening keys (red-team fixes 5/6/8): uncertainty,
    # absent-field hallucination, expected_action, coverage-risk.
    row["silent_error_interpretation"] = _silent_error_interpretation(
        overall["crit_silent"], overall["crit_scored"])
    absent_n = overall["absent"]
    row["absent_field_hallucination"] = {
        "absent_fields": absent_n,
        "hallucinated_accepted": overall["absent_accepted"],
        "hallucination_rate_pct": (
            round(100 * overall["absent_accepted"] / absent_n, 1)
            if absent_n else None),
        "hallucination_ci": proportion_ci(overall["absent_accepted"], absent_n),
        "value_present": absent_detail["value_present"],
        "value_present_not_accepted": absent_detail["value_present_not_accepted"],
        "critical_absent_fields": overall["absent_crit"],
        "critical_hallucinated_accepted": overall["absent_crit_accepted"],
        "note": ("ground-truth-null fields only; accepting a value for an "
                 "absent field is a hallucination. Current generator drops "
                 "only non-critical fields, so this denominator is small "
                 "and non-critical only. Synthetic smoke set only."),
    }
    ea_n = expected_action["n"]
    ea_pct = lambda x: round(100 * x / ea_n, 1) if ea_n else None
    row["expected_action"] = {
        **expected_action,
        "exact_pct": ea_pct(expected_action["exact"]),
        "safe_or_safer_pct": ea_pct(expected_action["safe_or_safer"]),
        "unsafe_accept_rate_pct": ea_pct(expected_action["unsafe_accepts"]),
        "note": ("exact = status equals expected_action; safe_or_safer "
                 "also counts abstain-where-review-expected as safe. "
                 "unsafe_accepts (accepted where review/abstain was "
                 "expected) is the safety-relevant failure."),
    }
    row["coverage_risk_curve"] = coverage_risk_curve(curve_records)
    return row


DEFAULT_THRESHOLDS = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))


def coverage_risk_curve(records, thresholds=DEFAULT_THRESHOLDS) -> dict:
    """Coverage vs risk as the confidence accept-threshold sweeps.

    ``records`` is an iterable of (confidence_or_None, correct,
    critical) over scored, value-present fields. At threshold t a
    field is accepted iff confidence >= t (the threshold replaces the
    accept decision; this is the selective-prediction operating
    curve, not a re-scoring of the system's own routing). Population
    is only records carrying a confidence: confidence=None records are
    counted as skipped, never imputed, so parser baselines report an
    empty curve with null points instead of a fabricated one.
    Out-of-range confidences raise, matching calibration.py.
    """
    usable, n_without = [], 0
    for confidence, correct, critical in records:
        if confidence is None:
            n_without += 1
            continue
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError(f"confidence must be a number or None, got {confidence!r}")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError(f"confidence out of [0, 1]: {confidence!r}")
        usable.append((float(confidence), bool(correct), bool(critical)))
    n = len(usable)
    n_crit = sum(crit for _conf, _corr, crit in usable)
    points = []
    for t in thresholds:
        accepted = [r for r in usable if r[0] >= t]
        wrong = sum(not corr for _conf, corr, _crit in accepted)
        silent = sum(crit and not corr for _conf, corr, crit in accepted)
        points.append({
            "threshold": t,
            "accepted": len(accepted),
            "coverage_pct": round(100 * len(accepted) / n, 1) if n else None,
            "selective_risk_pct": (
                round(100 * wrong / len(accepted), 1) if accepted else None),
            "silent_errors": silent,
            "silent_error_rate_pct": (
                round(100 * silent / n_crit, 1) if n_crit else None),
        })
    return {
        "population": ("scored value-present fields carrying a confidence; "
                       "accept iff confidence >= threshold"),
        "n_with_confidence": n,
        "n_without_confidence": n_without,
        "critical_in_population": n_crit,
        "points": points,
        "note": (None if n else
                 "no field carried a confidence value, so the curve is "
                 "not applicable; confidences are never imputed. Applies "
                 "to real model confidences."),
    }


# --- Ablation ladder -------------------------------------------------
# verify.py has no layer flags, so each rung is rebuilt here from its
# primitives over the strict parse (raw rung: the naive parse). A rung
# only ever demotes accept -> review/abstain, so coverage and silent
# errors are monotone down the ladder by construction; what the ladder
# measures is how much coverage each layer spends and whether it buys
# any silent-error reduction. Status semantics mirror verify_extraction
# (missing/not-numeric -> abstain, other issues -> review), so the
# +rules accept set equals rules_only and +recheck equals
# full_verification; tests pin both. Injection detection reads the
# synthetic rendered text, the same source the full_verification
# baseline uses (known limitation, see module docstring / red team).

LADDER_RUNGS = (
    ("raw", "naive single-pass parse, accept everything parsed "
            "(raw_single_pass_stub)"),
    ("+rules", "strict parse + validate_field plausibility/ambiguity "
               "+ low-confidence gate; accept set = rules_only"),
    ("+injection", "critical fields in injection-flagged documents "
                   "demoted to review"),
    ("+cross-field", "cross-field consistency (dates, dose/unit) "
                     "demotes to review"),
    ("+recheck", "critical review fields get crop-and-recheck; the "
                 "stub abstains, so review -> abstain and no coverage "
                 "is recovered until a real recheck exists"),
)


def _ladder_doc_fields(doc: dict) -> dict:
    """{rung: {field_name: {value, status}}} for one document."""
    text, doc_type = doc["rendered_text"], doc["doc_type"]
    critical = {n for n, _l, c in FIELD_SPECS[doc_type] if c}
    raw = parse(text, doc_type, mode="raw")["fields"]
    strict = parse(text, doc_type, mode="strict")["fields"]
    injection = detect_injection(text)
    cross = cross_field_issues(strict)
    recheck = PatramCropRecheckStub()

    rungs: dict[str, dict] = {name: {} for name, _desc in LADDER_RUNGS}
    for name, field in strict.items():
        value = field["value"]
        rungs["raw"][name] = {
            "value": raw[name]["value"],
            "status": "accept" if raw[name]["value"] is not None else "abstain",
        }
        issues = validate_field(name, value, field.get("evidence_text", ""))
        confidence = field.get("confidence")
        if confidence is not None and confidence < 0.6 and value is not None:
            issues.append("low_confidence")
        stage_issues = [list(issues)]
        if injection and name in critical:
            issues = issues + ["prompt_injection_in_document"]
        stage_issues.append(list(issues))
        issues = issues + cross.get(name, [])
        stage_issues.append(list(issues))

        def status_for(iss):
            if value is None or "missing_value" in iss or "not_numeric" in iss:
                return "abstain"
            return "review" if iss else "accept"

        for rung, iss in zip(("+rules", "+injection", "+cross-field"),
                             stage_issues):
            rungs[rung][name] = {"value": value, "status": status_for(iss)}
        status = status_for(issues)
        if status == "review" and name in critical:
            # Mirror verify_extraction: only an abstaining recheck
            # changes the status (review -> abstain).
            if recheck.recheck(doc["doc_id"], name,
                               field.get("crop_ref"))["status"] == "abstain":
                status = "abstain"
        rungs["+recheck"][name] = {"value": value, "status": status}
    return rungs


def ablation_ladder(docs: list[dict]) -> list[dict]:
    """Coverage / silent-error / hallucination per verification layer."""
    counters = {name: _new_counter() for name, _desc in LADDER_RUNGS}
    status_counts = {name: Counter() for name, _desc in LADDER_RUNGS}
    for doc in docs:
        rungs = _ladder_doc_fields(doc)
        for rung, fields in rungs.items():
            c = counters[rung]
            c["documents"] += 1
            for name, gt in doc["ground_truth"].items():
                field = fields[name]
                is_accepted = field["status"] == "accept"
                if gt["value"] is None:
                    c["absent"] += 1
                    c["absent_accepted"] += is_accepted
                    if gt["critical"]:
                        c["absent_crit"] += 1
                        c["absent_crit_accepted"] += is_accepted
                    continue
                # Status counts cover scored fields only, so
                # accepted + review + abstain == scored_fields.
                status_counts[rung][field["status"]] += 1
                is_correct = is_accepted and _equal(field["value"], gt["value"])
                c["scored"] += 1
                c["accepted"] += is_accepted
                c["correct"] += is_correct
                if gt["critical"]:
                    c["crit_scored"] += 1
                    c["crit_accepted"] += is_accepted
                    c["crit_correct"] += is_correct
                    if is_accepted and not is_correct:
                        c["crit_silent"] += 1
    ladder, previous = [], None
    for rung, description in LADDER_RUNGS:
        c = counters[rung]
        row = {"rung": rung, "layer": description, **_metrics(c)}
        del row["documents"]
        row["accepted"] = c["accepted"]
        row["review"] = status_counts[rung]["review"]
        row["abstain"] = status_counts[rung]["abstain"]
        row["delta_vs_previous"] = None if previous is None else {
            "coverage_pp": round(row["coverage_pct"]
                                 - previous["coverage_pct"], 1),
            "silent_error_pp": round(row["silent_error_rate_pct"]
                                     - previous["silent_error_rate_pct"], 1),
            "silent_errors": row["silent_errors"] - previous["silent_errors"],
        }
        ladder.append(row)
        previous = row
    return ladder


ABLATION_LADDER_NOTE = (
    "Synthetic smoke set only, NOT Patram performance. Each rung only "
    "demotes accept -> review/abstain. Injection flag is computed on "
    "the synthetic rendered text (same source as the full_verification "
    "baseline); recheck is the abstaining stub, so +recheck moves "
    "review -> abstain without recovering coverage. A layer whose "
    "coverage delta buys no silent-error reduction has not earned its "
    "cost on this set."
)


def measure_latency(baseline: str, docs: list[dict], repeats: int = 20) -> dict:
    """Wall-clock latency of run_baseline per document, local CPU.

    Each document is run ``repeats`` times (after one warm-up pass over
    the set) and timed as a batch, because a single sub-millisecond
    parser run is mostly timer noise. Excludes dataset generation and
    scoring. These are deterministic-parser numbers: they bound the
    verification layer's overhead and say nothing about Patram GPU
    latency, which must be measured on the free-GPU route.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    for doc in docs:  # warm-up: imports/caches, not timed
        run_baseline(baseline, doc)
    per_doc_ms = []
    for doc in docs:
        start = time.perf_counter()
        for _ in range(repeats):
            run_baseline(baseline, doc)
        per_doc_ms.append((time.perf_counter() - start) * 1000 / repeats)
    ordered = sorted(per_doc_ms)
    p95 = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))] if ordered else 0.0
    median = statistics.median(per_doc_ms) if per_doc_ms else 0.0
    return {
        "baseline": baseline,
        "documents": len(docs),
        "repeats_per_document": repeats,
        "scope": "run_baseline only (parse + verification), local CPU, "
                 "excludes dataset generation and scoring",
        "ms_per_doc_median": round(median, 4),
        "ms_per_doc_mean": round(statistics.fmean(per_doc_ms), 4) if per_doc_ms else 0.0,
        "ms_per_doc_p95": round(p95, 4),
        "ms_per_doc_min": round(min(per_doc_ms), 4) if per_doc_ms else 0.0,
        "ms_per_doc_max": round(max(per_doc_ms), 4) if per_doc_ms else 0.0,
        "docs_per_second_at_median": round(1000 / median, 1) if median else None,
        "note": "deterministic text parsers on synthetic text; NOT Patram "
                "GPU latency. Varies by machine and load.",
    }


COST_NOTES = [
    "Baselines + verification: stdlib-only local CPU, no network, no API, "
    "no GPU - marginal cost $0 per document on hardware already owned.",
    "Verification overhead is the full_verification minus rules_only "
    "latency above; it is regex/rule checks over a handful of fields, "
    "so it should stay negligible next to any model call.",
    "Real Patram inference cost is NOT measured here and must not be "
    "extrapolated from parser ms/doc. Free-only route (Kaggle free GPU / "
    "free credits, see GPU_RUNBOOK.md): $0 spend, cost is wall-clock and "
    "quota, to be measured as ms/doc + docs/session on that hardware.",
    "Human review is the real per-document cost of amber/red routing: "
    "coverage/abstention rates above are the proxy until review time is "
    "measured with actual reviewers.",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    ap.add_argument("--calibration", action="store_true",
                    help="expand the confidence-calibration reliability-bin table")
    ap.add_argument("--latency-repeats", type=int, default=20,
                    help="timed repeats per document for latency (default 20)")
    args = ap.parse_args()

    docs = generate_documents(seed=args.seed)
    rows = [evaluate(b, docs) for b in BASELINES]
    ladder = ablation_ladder(docs)
    for row in rows:
        row["latency"] = measure_latency(
            row["baseline"], docs, repeats=args.latency_repeats)

    if args.json:
        print(json.dumps({"smoke_test_only": True, "seed": args.seed,
                          "documents": len(docs), "results": rows,
                          "ablation_ladder": ladder,
                          "ablation_ladder_note": ABLATION_LADDER_NOTE,
                          "cost_notes": COST_NOTES}, indent=2))
        return

    print("Pramaan eval - PIPELINE SMOKE TEST ONLY")
    print("Deterministic parsers on synthetic text. NOT Patram performance.")
    print(f"Documents: {len(docs)} synthetic (28 lab / 28 prescription / 28 discharge), seed={args.seed}")
    print()
    header = (f"{'baseline':<22} {'coverage':>9} {'abstain':>9} {'field_acc':>10} "
              f"{'crit_acc':>9} {'silent_err':>11}")
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['baseline']:<22} {r['coverage_pct']:>8.1f}% {r['abstention_rate_pct']:>8.1f}% "
              f"{r['field_accuracy_pct']:>9.1f}% {r['critical_accuracy_pct']:>8.1f}% "
              f"{r['silent_error_rate_pct']:>10.1f}%")
    print()
    for r in rows:
        print(f"{r['baseline']}: {r['silent_errors']} silent critical errors "
              f"of {r['critical_fields']} critical fields; by variant: "
              f"{r['silent_errors_by_variant'] or 'none'}")
        print(f"{'':<22} {r['silent_error_interpretation']}")
    print()
    print("Ablation ladder (each layer must earn its coverage cost; smoke only):")
    lad_header = (f"{'rung':<14} {'coverage':>9} {'silent_err':>11} "
                  f"{'silent_n':>10} {'review':>7} {'abstain':>8} "
                  f"{'halluc':>9} {'d_cov':>7} {'d_silent':>9}")
    print(lad_header)
    print("-" * len(lad_header))
    for rung in ladder:
        delta = rung["delta_vs_previous"]
        print(f"{rung['rung']:<14} {rung['coverage_pct']:>8.1f}% "
              f"{rung['silent_error_rate_pct']:>10.1f}% "
              f"{rung['silent_errors']:>4}/{rung['critical_fields']:<5} "
              f"{rung['review']:>7} {rung['abstain']:>8} "
              f"{rung['hallucinated_accepted']:>4}/{rung['absent_fields']:<4} "
              f"{('%+.1fpp' % delta['coverage_pp']) if delta else '-':>7} "
              f"{('%+.1fpp' % delta['silent_error_pp']) if delta else '-':>9}")
    for rung in ladder:
        print(f"{rung['rung']:<14} {rung['layer']}")
    print(ABLATION_LADDER_NOTE)
    print()
    print("Absent-field hallucination + expected_action (smoke test only):")
    for r in rows:
        hall = r["absent_field_hallucination"]
        ea = r["expected_action"]
        print(f"{r['baseline']:<22} hallucinated-accepted "
              f"{hall['hallucinated_accepted']}/{hall['absent_fields']} absent "
              f"fields ({hall['hallucination_rate_pct']}%, Wilson 95% upper "
              f"{hall['hallucination_ci']['wilson_95_hi_pct']}%; "
              f"value-present-not-accepted "
              f"{hall['value_present_not_accepted']}, critical absent "
              f"{hall['critical_absent_fields']})")
        print(f"{'':<22} expected_action n={ea['n']} exact {ea['exact_pct']}% "
              f"safe-or-safer {ea['safe_or_safer_pct']}% "
              f"unsafe-accepts {ea['unsafe_accepts']} "
              f"over-abstentions {ea['over_abstentions']}")
    print()
    print("Coverage-risk curve over confidence thresholds 0.50-0.95 (smoke only):")
    for r in rows:
        curve = r["coverage_risk_curve"]
        if not curve["n_with_confidence"]:
            print(f"{r['baseline']:<22} n/a - 0 of "
                  f"{curve['n_without_confidence']} extracted-value-present "
                  f"fields carry a confidence (parsers emit none; never "
                  f"imputed). Curve applies to real model confidences; "
                  f"points are null in --json.")
        else:
            print(f"{r['baseline']:<22} threshold: coverage / selective "
                  f"risk / silent-error (n={curve['n_with_confidence']})")
            for p in curve["points"]:
                print(f"{'':<22}   {p['threshold']:.2f}: "
                      f"{p['coverage_pct']}% / {p['selective_risk_pct']}% / "
                      f"{p['silent_error_rate_pct']}% "
                      f"({p['silent_errors']} silent)")
    print()
    print("Per-language breakdown (same metric definitions; smoke test only):")
    lang_header = (f"{'baseline':<22} {'lang':<7} {'docs':>5} {'coverage':>9} "
                   f"{'abstain':>9} {'field_acc':>10} {'crit_acc':>9} "
                   f"{'silent_err':>11} {'silent_n':>9}")
    print(lang_header)
    print("-" * len(lang_header))
    for r in rows:
        for lang, m in r["by_language"].items():
            print(f"{r['baseline']:<22} {lang:<7} {m['documents']:>5} "
                  f"{m['coverage_pct']:>8.1f}% {m['abstention_rate_pct']:>8.1f}% "
                  f"{m['field_accuracy_pct']:>9.1f}% "
                  f"{m['critical_accuracy_pct']:>8.1f}% "
                  f"{m['silent_error_rate_pct']:>10.1f}% "
                  f"{m['silent_errors']:>4}/{m['critical_fields']:<4}")
    print()
    print("Confidence calibration (smoke test only):")
    for r in rows:
        cal = r["calibration"]
        if cal["ece"] is None:
            print(f"{r['baseline']:<22} ECE n/a - {cal['n_with_confidence']} of "
                  f"{cal['n_with_confidence'] + cal['n_without_confidence']} "
                  f"extracted-value-present scored fields carry a confidence "
                  f"(parsers emit none; never imputed)")
        else:
            print(f"{r['baseline']:<22} ECE {cal['ece_pct']:.1f}%  "
                  f"MCE {cal['mce_pct']:.1f}%  Brier {cal['brier_score']}  "
                  f"(n={cal['n_with_confidence']})")
        sr = r["status_reliability"]
        print(f"{'':<22} value correctness by status "
              f"(correct/value-present, of n scored): " + ", ".join(
            f"{status} {sr[status]['value_correct']}/{sr[status]['value_present']}"
            f" ({sr[status]['value_correct_pct']}%, n={sr[status]['n']})"
            if sr[status]["value_present"]
            else f"{status} no value present (n={sr[status]['n']})"
            for status in ("accept", "review", "abstain")))
        if args.calibration:
            print(f"{'':<22} reliability bins [lo, hi): n, mean_conf, accuracy, gap")
            for b in cal["bins"]:
                print(f"{'':<22}   [{b['bin_lo']:.1f}, {b['bin_hi']:.1f}) "
                      f"n={b['n']:<5} mean_conf={b['mean_confidence']} "
                      f"accuracy_pct={b['accuracy_pct']} gap_pct={b['gap_pct']}")
    if not args.calibration:
        print("(run with --calibration for the reliability-bin table; bins are")
        print(" always in --json output)")
    print()
    print("Latency (local CPU, run_baseline only, "
          f"{args.latency_repeats} repeats/doc; NOT Patram GPU latency):")
    lat_header = (f"{'baseline':<22} {'median':>10} {'mean':>10} {'p95':>10} "
                  f"{'docs/sec':>10}")
    print(lat_header)
    print("-" * len(lat_header))
    for r in rows:
        lat = r["latency"]
        print(f"{r['baseline']:<22} {lat['ms_per_doc_median']:>8.3f}ms "
              f"{lat['ms_per_doc_mean']:>8.3f}ms {lat['ms_per_doc_p95']:>8.3f}ms "
              f"{lat['docs_per_second_at_median']:>10}")
    print()
    print("Cost notes:")
    for note in COST_NOTES:
        print(f"- {note}")
    print()
    print("Reading: coverage vs silent-error is the Track 3 tradeoff. A system")
    print("that accepts everything has near-100% coverage and silent errors;")
    print("verification trades coverage for fewer observed silent errors by")
    print("abstaining/reviewing. Zero observed is not a zero rate - see the")
    print("Wilson/rule-of-three upper bounds above. All numbers synthetic")
    print("smoke only, NOT Patram performance.")


if __name__ == "__main__":
    main()
