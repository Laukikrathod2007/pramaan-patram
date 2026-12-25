"""Confidence calibration analysis (reliability bins + ECE-style summary).

Reusable for the real Patram run, where the model emits a per-field
confidence. The current deterministic baselines emit ``confidence=None``
on purpose (see baselines.py: parsers have no calibrated confidence and
must not fake one), so on the smoke set this reports ``ece=None`` with
an explicit no-confidence count instead of inventing a number.

Definitions, over (confidence, correct) pairs with a numeric confidence
in [0, 1]:
  reliability bin - one of ``n_bins`` equal-width bins over [0, 1]
                    (last bin inclusive of 1.0); per bin: n, mean
                    confidence, empirical accuracy, |gap|.
  ECE             - expected calibration error:
                    sum_b (n_b / N) * |accuracy_b - mean_confidence_b|
  MCE             - max bin gap over non-empty bins.
  Brier score     - mean((confidence - correct)^2); lower is better,
                    mixes calibration and sharpness.
Pairs with confidence=None are counted as skipped, never imputed.
Out-of-range confidences raise: silently clamping would hide a bug in
whatever produced them (patram_adapter already clamps model output).
"""
from __future__ import annotations


def calibration_summary(pairs, n_bins: int = 10) -> dict:
    """Summarise calibration of (confidence, correct) pairs.

    ``pairs`` is an iterable of (confidence_or_None, correct_bool).
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    bins = [{"bin_lo": round(i / n_bins, 4), "bin_hi": round((i + 1) / n_bins, 4),
             "n": 0, "_conf_sum": 0.0, "_correct": 0} for i in range(n_bins)]
    n_scored = n_skipped = 0
    brier_sum = 0.0
    for confidence, correct in pairs:
        if confidence is None:
            n_skipped += 1
            continue
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError(f"confidence must be a number or None, got {confidence!r}")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError(f"confidence out of [0, 1]: {confidence!r}")
        conf = float(confidence)
        idx = min(int(conf * n_bins), n_bins - 1)  # conf == 1.0 -> last bin
        bins[idx]["n"] += 1
        bins[idx]["_conf_sum"] += conf
        bins[idx]["_correct"] += bool(correct)
        brier_sum += (conf - (1.0 if correct else 0.0)) ** 2
        n_scored += 1

    out_bins = []
    ece = 0.0
    mce = 0.0
    for b in bins:
        if b["n"]:
            mean_conf = b["_conf_sum"] / b["n"]
            accuracy = b["_correct"] / b["n"]
            gap = abs(accuracy - mean_conf)
            ece += (b["n"] / n_scored) * gap
            mce = max(mce, gap)
            out_bins.append({
                "bin_lo": b["bin_lo"], "bin_hi": b["bin_hi"], "n": b["n"],
                "mean_confidence": round(mean_conf, 4),
                "accuracy_pct": round(100 * accuracy, 1),
                "gap_pct": round(100 * gap, 1),
            })
        else:
            out_bins.append({
                "bin_lo": b["bin_lo"], "bin_hi": b["bin_hi"], "n": 0,
                "mean_confidence": None, "accuracy_pct": None, "gap_pct": None,
            })

    has_data = n_scored > 0
    return {
        "n_with_confidence": n_scored,
        "n_without_confidence": n_skipped,
        "n_bins": n_bins,
        "bins": out_bins,
        # None (not 0.0) when nothing carried a confidence: ECE is
        # undefined there, and 0.0 would falsely claim perfect calibration.
        "ece": round(ece, 4) if has_data else None,
        "ece_pct": round(100 * ece, 1) if has_data else None,
        "mce_pct": round(100 * mce, 1) if has_data else None,
        "brier_score": round(brier_sum / n_scored, 4) if has_data else None,
        "note": (None if has_data else
                 "no field carried a confidence value, so ECE is not "
                 "applicable; confidences are never imputed"),
    }
