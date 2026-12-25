"""Three baselines for the eval harness. NONE of these is Patram.

They are deterministic text parsers over the synthetic rendered text, built
to smoke-test the evaluation pipeline (metrics, abstention, silent-error
accounting) before real weights exist:

1. raw_single_pass_stub - naive single pass: takes the LAST match for a
   field (so an injected "Dose: 999" note wins), grabs the leading numeric
   prefix of a degraded token ("5O" -> 5), accepts everything it parses.
   This simulates the failure modes Track 3 cares about; it is not a model.
2. rules_only - first match in the labelled section, strict token parsing,
   basic plausibility validation, abstains on anything invalid.
3. full_verification - rules_only parsing + verify.verify_extraction
   (cross-field checks, injection detection, crop-and-recheck stub).

Multilingual label parsing (dataset v2): all three baselines share the
same label lexicon (generator.all_labels: en/hi/mr/mixed label for each
field), because a single-pass model reading a Hindi document would see
the Devanagari labels -- making the raw stub blind to them would fake a
per-language coverage collapse and hide silent errors behind
abstention. What still differs is value handling: the raw stub copies
tokens naively (last match, leading numeric prefix, no script
normalisation, so a bilingual "पैरासिटामोल (Paracetamol)" medicine token
is accepted verbatim and is wrong against the canonical ground truth),
while strict parsing (rules_only / full_verification) requires clean
numeric tokens and normalises a known Devanagari medicine/test
transliteration to its canonical Latin name. That normalisation is
realistic multilingual parsing, documented here so the rules numbers
are not mistaken for model ability.

Any numbers these produce are pipeline smoke-test numbers on synthetic
text. They say nothing about Patram's performance.
"""
from __future__ import annotations

import re

from .generator import (FIELD_SPECS, MEDICINE_DEVANAGARI, TEST_DEVANAGARI,
                        all_labels)
from .verify import PatramCropRecheckStub, validate_field, verify_extraction

NUMERIC_FIELDS = {"dose_amount", "result_value", "age_years", "duration_days"}

# Devanagari transliteration -> canonical Latin name (strict parsing only).
_DEVANAGARI_TO_CANONICAL = {
    deva: latin
    for latin, deva in {**MEDICINE_DEVANAGARI, **TEST_DEVANAGARI}.items()
}


def _matches(text: str, field_name: str) -> list[tuple[str, str]]:
    """(label, token) for every line labelled for this field, in text order.

    Matches any language's label (en/hi/mr/mixed), longest label first
    in the alternation so a code-mixed label wins over a shorter label
    that prefixes it. Text order is preserved, which is what makes
    first-match (strict) vs last-match (raw, injection wins) meaningful
    on Devanagari documents too.
    """
    labels = sorted(all_labels(field_name), key=len, reverse=True)
    pattern = r"^(" + "|".join(re.escape(l) for l in labels) + r"): (.+)$"
    return re.findall(pattern, text, flags=re.MULTILINE)


def _coerce_raw(name: str, token: str):
    """Naive coercion: leading numeric prefix wins, rest is ignored."""
    if name in NUMERIC_FIELDS:
        m = re.match(r"\s*(\d+(?:\.\d+)?)", token)
        if not m:
            return None
        num = float(m.group(1))
        return int(num) if num == int(num) and "." not in m.group(1) else num
    return token.strip()


def _coerce_strict(name: str, token: str):
    """Strict coercion: the whole token must be a clean value.

    Medicine/test names additionally normalise script: a known
    Devanagari transliteration, alone or as "देवनागरी (Latin)", maps to
    the canonical Latin name. Unknown Devanagari tokens are returned
    verbatim (and will simply not match ground truth), never guessed.
    """
    token = token.strip()
    if name in NUMERIC_FIELDS:
        if not re.fullmatch(r"\d+(?:\.\d+)?", token):
            return None
        num = float(token)
        return int(num) if num == int(num) and "." not in token else num
    if name in ("medicine", "test_name"):
        m = re.fullmatch(r"(.+?) \((.+)\)", token)
        if m and _DEVANAGARI_TO_CANONICAL.get(m.group(1).strip()) == m.group(2).strip():
            return m.group(2).strip()
        return _DEVANAGARI_TO_CANONICAL.get(token, token)
    return token


def parse(text: str, doc_type: str, mode: str) -> dict:
    fields: dict[str, dict] = {}
    for name, _label, _critical in FIELD_SPECS[doc_type]:
        found = _matches(text, name)
        if not found:
            fields[name] = {"value": None, "confidence": None, "evidence_text": ""}
            continue
        label, token = found[-1] if mode == "raw" else found[0]
        value = _coerce_raw(name, token) if mode == "raw" else _coerce_strict(name, token)
        fields[name] = {
            "value": value,
            "confidence": None,  # parsers have no calibrated confidence; don't fake one
            "evidence_text": f"{label}: {token}",
        }
    return {"doc_id": None, "doc_type": doc_type, "fields": fields}


def run_baseline(name: str, doc: dict) -> dict:
    """Return a verified-shaped extraction: fields with value + status."""
    text, doc_type = doc["rendered_text"], doc["doc_type"]
    critical = {n for n, _l, c in FIELD_SPECS[doc_type] if c}

    if name == "raw_single_pass_stub":
        ext = parse(text, doc_type, mode="raw")
        ext["doc_id"] = doc["doc_id"]
        for field in ext["fields"].values():
            field["status"] = "accept" if field["value"] is not None else "abstain"
            field["issues"] = []
        ext["routing"] = "green"  # naive: never routes to a human
        return ext

    if name == "rules_only":
        ext = parse(text, doc_type, mode="strict")
        ext["doc_id"] = doc["doc_id"]
        for fname, field in ext["fields"].items():
            issues = validate_field(fname, field["value"], field["evidence_text"])
            field["issues"] = issues
            field["status"] = "accept" if not issues else "abstain"
        ext["routing"] = (
            "green" if all(f["status"] == "accept" for f in ext["fields"].values())
            else "amber"
        )
        return ext

    if name == "full_verification":
        ext = parse(text, doc_type, mode="strict")
        ext["doc_id"] = doc["doc_id"]
        # So verify_extraction can attach the user-facing routing message
        # in the document's language (mixed/unknown fall back to English).
        ext["language"] = doc.get("language")
        return verify_extraction(
            ext, source_text=text, critical_fields=critical,
            recheck=PatramCropRecheckStub(),
        )

    raise ValueError(f"unknown baseline: {name}")


BASELINES = ["raw_single_pass_stub", "rules_only", "full_verification"]
