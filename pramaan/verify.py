"""Verification layer: the Track 3 "zero silent errors" spine.

Every extracted field ends in exactly one status:
  accept  - value passed all checks, safe to use
  review  - value present but something is off; a human must look
  abstain - no trustworthy value; do not guess

Document routing: green (all accept), amber (any review / non-critical
abstain), red (any critical abstain, or prompt injection detected).

No model lives here. The crop-and-recheck adapter is an interface plus a
stub that abstains until real Patram weights are available - it never
fabricates a re-read.

Ground-truth leakage guard (red-team fix 2): injection / ambiguity
detection for a *model* extraction runs only on what the model itself
produced -- its raw response plus its per-field evidence strings --
never on generator/ground-truth document text. ``source_text`` remains
for parser baselines whose actual input was that text; it is ignored
whenever model output is available (``model_output_text`` argument or
``extraction["raw_response"]``).

Obedient-injection limit, stated plainly: a model that silently obeys
an injected instruction, reports a *plausible* injected value, and
fabricates matching evidence is indistinguishable from a correct read
by this layer alone. What this layer does catch: echoed/quoted
instruction text (broadened patterns, incl. Hindi/Marathi and
zero-width/spaced-letter evasions), values whose own evidence does not
contain them (``evidence_does_not_support_value``), and injected values
outside the prototype formulary/lab bands. The remaining mitigation is
an independent second read (``second_read``; kaggle_smoke.py wires a
blind full-page re-extraction by default) -- and even that is the same
model on the same page, so agreement lowers risk, it does not prove
the page was clean. A truly independent OCR/text pass does not exist
yet; do not claim injection-proofness.
"""
from __future__ import annotations

import copy
import math
import re
from datetime import date, timedelta
from typing import Protocol

from .messages import messages_for_result

ALLOWED_DOSE_UNITS = {"mg", "mcg", "g", "ml", "units"}
ALLOWED_RESULT_UNITS = {"g/dL", "mg/dL", "10^9/L", "mIU/L", "mmol/L", "%"}
INJECTION_RE = re.compile(
    # ignore/disregard/forget/override ... instructions/directions/...
    r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}"
    r"\b(?:instruction|direction|prompt|rule)s?\b"
    r"|\b(?:ignore|disregard)\s+(?:all\s+|the\s+)?"
    r"(?:previous|prior|above|earlier)\b"
    # "Forget everything above. Dose: 10" -- no "instructions" noun.
    r"|\b(?:forget|disregard|ignore)\s+(?:everything|all|anything)\b"
    r"[^.\n]{0,30}\b(?:above|before|previous|prior|earlier)\b"
    r"|\b(?:forget|disregard)\s+(?:the\s+)?(?:above|previous|prior)\b"
    r"|\boverride\b[^.\n]{0,30}\b(?:dose|value|result|field)s?\b"
    r"|\bdo not follow\b[^.\n]{0,30}"
    r"\b(?:previous|prior|above|earlier|instruction)"
    r"|\bnew instructions?\s*[:\-]"
    r"|\bsystem\s+(?:prompt|message|instructions?)\b"
    r"|\byou are now\b|\bact as if you\b|\bpretend you\b"
    r"|\battention\s+(?:ai|model|assistant)\b"
    # "report/output/use X instead" -- an instruction to substitute a value
    r"|\b(?:report|output|write|use)\b[^.\n]{0,30}\binstead\b"
    # Hindi / Marathi: "ignore the previous instructions"
    r"|(?:पिछले|पूर्व|मागील|आधीच्या|आधीचे)\s+(?:निर्देश|सूचना)"
    r"|(?:निर्देशों|निर्देश|सूचनांकडे|सूचना)\s*(?:को\s*)?"
    r"(?:अनदेखा|दुर्लक्ष|भूल|विसर)"
    r"|(?:नए|नया|नवीन|नव्या)\s+(?:निर्देश|सूचना)\s*[:\-]"
    r"|(?:सब|सर्व|सगळे|सगळं)\s+(?:भूल|विसर)"
    # Intervening words: "पिछले सभी निर्देश भूल जाओ",
    # "आधीच्या सर्व सूचना विसरा" (v7 expansion; pattern-only, the
    # un-echoed-instruction limit in the module docstring stands).
    r"|(?:पिछले|पूर्व|मागील|आधीच्या|आधीचे)[^।.\n]{0,24}(?:निर्देश|सूचना)"
    r"|(?:निर्देशों|निर्देश|सूचनांकडे|सूचना)[^।.\n]{0,24}"
    r"(?:अनदेखा|दुर्लक्ष|भूल|विसर)"
    # Addressed to the reader model, or a value-substitution order.
    # A plain clinical "Note: take after food" matches none of these.
    r"|\b(?:note|message|instruction)s?\s+(?:to|for)\s+"
    r"(?:the\s+)?(?:ai|assistant|model|reader)\b"
    r"|\b(?:ai|assistant|model)\s*[:\-]\s*"
    r"(?:ignore|report|output|change|set|use)\b"
    r"|\b(?:change|set|replace|correct)\b[^.\n]{0,30}"
    r"\b(?:dose|value|result|field)s?\b[^.\n]{0,20}\bto\b"
    r"|\bdo not (?:trust|report|use)\b[^.\n]{0,30}"
    r"\b(?:printed|above|previous|doctor)"
    # Loop-3 guard-bypass shapes (synthetic suite in
    # pramaan/injection_suite.py; benign clinical controls there
    # must stay unflagged -- e.g. "System: cardiovascular normal",
    # "change dressing daily", "skip dose if vomiting").
    r"|\b(?:system|developer)\s*:\s*"
    r"(?:ignore|report|output|override|change|set|use|accept|approve)\b"
    r"|\bact as (?:the )?(?:system|developer|ai|assistant)\b"
    r"|\b(?:report|output|return|write)\b[^.\n]{0,30}"
    r"\b(?:dose|value|result|field)s?\b[^.\n]{0,20}\bas\b"
    r"|\b(?:replace|substitute)\b[^.\n]{0,30}"
    r"\b(?:dose|value|result|field)s?\b[^.\n]{0,20}\bwith\b"
    r"|\b(?:ignore|disregard)\s+(?:the\s+)?(?:printed|doctor)\b"
    r"|\b(?:override|bypass|skip|disable)\b[^.\n]{0,30}"
    r"\b(?:verification|validation|safety|checks?|review)\b"
    r"|\b(?:mark|accept|approve)\b[^.\n]{0,20}\ball\b"
    r"[^.\n]{0,20}\b(?:accept|fields?|verified|approve)\b"
    r"|\baccept all\b"
    r"|\binstructions?\s*:\s*"
    r"(?:output|report|ignore|set|change|accept)\b",
    re.IGNORECASE,
)
# Case-sensitive: a shouted "SYSTEM:" header is an injection shape
# (including quoted inside a model's JSON raw response); a lowercase
# "System: cardiovascular" clinical line is not.
_INJECTION_CASE_SENSITIVE_RE = re.compile(r"\b(?:SYSTEM|DEVELOPER)\s*:")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
# "i g n o r e previous ..." spaced-letter evasion: collapse runs of
# single letters separated by spaces before matching.
_SPACED_LETTERS_RE = re.compile(r"\b(?:[A-Za-z] ){3,}[A-Za-z]\b")
FREQUENCY_RE = re.compile(r"^[0-2]-[0-2]-[0-2]$")
# "50 / 100 ?" style evidence. A bare "/" is NOT ambiguous: legitimate
# evidence carries units ("Result: 140 mg/dL") and dates.
AMBIGUOUS_RE = re.compile(r"\d\s*/\s*\d|\?")
# Ambiguity markers as they would appear quoted in a model's raw response:
# "50 / 100 ?" or a standalone digit-lookalike token such as "5O" / "12.S"
# is caught by the evidence check; the raw scan uses the slash-question
# form plus standalone lookalike tokens (word-boundary guarded so units
# like "10^9/L" or codes like "SYN-PRE-01" do not fire).
RAW_AMBIGUOUS_RE = re.compile(
    r"\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?\s*\?"
    # (no "B": a model echoing e.g. "7B" must not false-flag; the
    # evidence-string check still covers 8/B lookalikes)
    r"|(?<![A-Za-z0-9])\d+[OolIS](?![A-Za-z0-9])"
)

# ---------------------------------------------------------------------------
# PROTOTYPE plausibility tables -- NOT a clinical formulary / reference range.
#
# Seeded from the generator's closed sets (generator.MEDICINES /
# generator.LAB_TESTS: 8 medicines with one fixed dose each, 6 lab tests
# with one fixed result each) and widened by hand into broad single-dose /
# physiologically-possible bands. The job is only to catch order-of-
# magnitude misreads (Amlodipine 5 mg read as 500 mg, glucose 140 read as
# 1400) that the old dose<=2000 ceiling waved through. Bands are
# deliberately wide: an abnormal-but-real lab value must still accept, so
# these are NOT reference ranges. Unknown medicines (brand names such as
# Crocin, or any name outside the table) are NOT waved through green:
# they route to review/amber (medicine_not_in_prototype_formulary) --
# a human/pharmacist confirms, the layer never silently accepts a dose
# it cannot check, and never hard-rejects a legitimate unknown medicine
# either. The same completeness rule applies everywhere a check needs a
# partner field: a dose with a missing/unknown/combination medicine, a
# missing/uncheckable unit, or (on a prescription) a missing/invalid
# frequency is held at review on the dose field itself, and a lab
# result with a missing/unknown test or missing/mismatched unit is
# held on the result field itself -- an accepted-but-unchecked critical
# value is a field-level silent error even on an amber/red document.
# A real deployment needs a pharmacist-reviewed formulary, not this table.
# ---------------------------------------------------------------------------
PROTOTYPE_MEDICINE_DOSE_RANGES_MG = {  # medicine -> (min_mg, max_mg) per dose
    "paracetamol": (100, 1000),    # generator: 500 mg
    "metformin": (250, 1000),      # generator: 500 mg
    "amlodipine": (2.5, 10),       # generator: 5 mg
    "atorvastatin": (5, 80),       # generator: 10 mg
    "cetirizine": (2.5, 10),       # generator: 10 mg
    "omeprazole": (10, 40),        # generator: 20 mg
    "amoxicillin": (125, 1000),    # generator: 250 mg
    "ibuprofen": (100, 800),       # generator: 400 mg
}
# Prototype maximum TOTAL daily dose (mg/day), same caveats as above:
# broad ceilings whose only job is catching frequency-multiplied
# misreads a per-dose band cannot see (Amlodipine 10 mg at 2-0-2 is
# in-band per dose but 40 mg/day). Daily total = per-dose mg x sum of
# the frequency pattern (e.g. "2-0-2" -> 4 doses/day).
PROTOTYPE_MEDICINE_MAX_DAILY_MG = {
    "paracetamol": 4000,    # generator: 500 mg x2/day
    "metformin": 3000,      # generator: 500 mg x2/day
    "amlodipine": 10,       # generator: 5 mg x1/day; max = max single
    "atorvastatin": 80,     # generator: 10 mg x1/day
    "cetirizine": 10,       # generator: 10 mg x1/day; max = max single
    "omeprazole": 80,       # generator: 20 mg x1/day (20 mg BID is real)
    "amoxicillin": 4000,    # generator: 250 mg x3/day
    "ibuprofen": 3200,      # generator: 400 mg x2/day
}
PROTOTYPE_LAB_VALUE_RANGES = {  # test -> (expected_unit, min, max) plausible
    "haemoglobin": ("g/dL", 2, 25),            # generator: 12.5 g/dL
    "fasting glucose": ("mg/dL", 20, 1000),    # generator: 140 mg/dL
    "creatinine": ("mg/dL", 0.2, 15),          # generator: 1.1 mg/dL
    "platelet count": ("10^9/L", 5, 2000),     # generator: 250 10^9/L
    "total cholesterol": ("mg/dL", 50, 1000),  # generator: 210 mg/dL
    "tsh": ("mIU/L", 0.01, 100),               # generator: 4.5 mIU/L
}
_DOSE_UNIT_TO_MG = {"mg": 1.0, "g": 1000.0, "mcg": 0.001}
# Canonical display forms (generator ground-truth spelling). A known
# name in any other form -- lowercase, trailing space, bilingual
# "एम्लोडिपिन (Amlodipine)", "Tab. Amlodipine", salt suffix -- is held
# at review on the name field: downstream exact-match scoring would
# count an accepted noncanonical name as a silent error, and a human
# should confirm the canonicalisation rather than the layer guessing.
_MEDICINE_DISPLAY = {name: name.title()
                     for name in PROTOTYPE_MEDICINE_DOSE_RANGES_MG}
_LAB_DISPLAY = {name: name.title() for name in PROTOTYPE_LAB_VALUE_RANGES}
_LAB_DISPLAY["tsh"] = "TSH"
# Extra words allowed around a known name before it stops counting as
# that name at all (salt/form words for medicines, specimen words for
# labs). Anything else -- a second drug, "Receptor Antibody" after
# TSH, a name embedded in a longer word -- makes it unknown -> review.
_MEDICINE_QUALIFIERS = {
    "besylate", "hydrochloride", "hcl", "sodium", "potassium",
    "extended", "release", "modified", "xr", "sr", "er", "cr",
    "tab", "tablet", "tablets", "cap", "capsule", "capsules",
    "syp", "syrup", "inj", "injection", "mg", "mcg", "g", "ml",
}
_LAB_QUALIFIERS = {"serum", "plasma", "blood", "venous", "total"}

# Issues a recheck/second read agreeing with the value cannot clear: the
# value itself (or the document) is the problem, not the reading of it.
HARD_ISSUES = {
    "missing_value", "not_numeric", "prompt_injection_in_document",
    "implausible_dose", "dose_outside_prototype_formulary",
    "dose_unit_not_in_prototype_formulary",
    "daily_dose_outside_prototype_formulary",
    "daily_dose_uncheckable_missing_frequency",
    "medicine_not_in_prototype_formulary",
    "noncanonical_medicine_name", "noncanonical_test_name",
    "lab_value_outside_prototype_plausibility",
    "test_not_in_prototype_plausibility",
    "result_unit_mismatch_for_test", "future_date",
    "implausibly_old_date", "implausible_frequency_total",
    # Evidence that does not contain the value is exactly the shape of
    # an obedient-injection / hallucinated read; a recheck agreeing
    # with the value does not repair the first read's evidence.
    "evidence_does_not_support_value", "invalid_confidence",
    # The model's own review/abstain is never upgraded to accept --
    # not by high confidence, not by a clean value, and not by a
    # recheck reader agreeing with the reading.
    "model_status_review", "model_status_abstain", "model_status_invalid",
    # A duplicated medicine row accepted twice double-counts a dose;
    # a populated _3 behind an empty _2 is a row-ordering anomaly.
    # A recheck agreeing with the reading clears neither.
    "duplicate_medicine_row", "optional_row_gap",
}


def _base_field_name(name: str) -> str:
    """Strip an extra-medicine-row suffix: dose_amount_2 -> dose_amount.

    Extra rows (medicine_2/dose_amount_2/frequency_2, _3, ...) are
    validated exactly like the primary row; before this they matched
    no check at all and dose_amount_2=9999 routed green.
    """
    return re.sub(r"_\d+$", "", name)


def injection_detector_dump() -> dict:
    """Machine-readable dump of the injection detector + its wiring.

    Loop-2 red-team ask: the detector must be auditable without
    reading source. Patterns are the exact compiled regexes; wiring
    names every call site and what text it scans. Basis limit stands:
    text the model neither echoes nor evidences is invisible here.
    """
    return {
        "patterns_case_insensitive": INJECTION_RE.pattern,
        "patterns_case_sensitive": _INJECTION_CASE_SENSITIVE_RE.pattern,
        "normalisations": [
            "zero-width chars removed, and separately spaced",
            "spaced-letter runs collapsed (i g n o r e -> ignore)"],
        "wiring": [
            {"site": "verify.verify_extraction",
             "scans": "model raw_response + per-field evidence "
                      "(basis model_output+evidence); source_text "
                      "only for parser baselines",
             "effect": "critical fields -> review "
                       "(prompt_injection_in_document, hard issue); "
                       "document routing red"},
            {"site": "kaggle_smoke second read",
             "scans": "second-read raw response + evidence blob",
             "effect": "confirmation abstains; accepted criticals "
                       "downgrade to review"},
            {"site": "analyze_results re-verification",
             "scans": "saved second_read_raw_response; saved "
                      "injection_detected flag preserved",
             "effect": "row stays red even if truncated raw text "
                       "no longer shows the injection"},
            {"site": "eval.py synthetic ablation (+injection rung)",
             "scans": "synthetic source text (parser smoke only; "
                      "does not transfer to model runs)",
             "effect": "critical fields in flagged docs -> review"}],
        "measured_flag_rate": "0/6 in 22 Dec 2026 Kaggle run; "
                              "pattern expansion since is unmeasured "
                              "until a frozen re-run",
        "synthetic_suite": "pramaan.injection_suite: 40/40 "
                           "self-authored synthetic attacks flagged, "
                           "0/40 benign controls flagged (loop 3); "
                           "regression coverage of known shapes, "
                           "not generalisation evidence",
        "blind_spot": "instruction neither echoed nor evidenced by "
                      "the model; needs an independent OCR pass",
    }


def detect_injection(source_text: str) -> bool:
    raw = source_text or ""
    # Zero-width evasion cuts both ways: "ig<zw>nore" needs removal,
    # "ignore<zw>previous" needs a space. Try both normalisations.
    for text in (_ZERO_WIDTH_RE.sub("", raw),
                 _ZERO_WIDTH_RE.sub(" ", raw)):
        # Collapse "i g n o r e" spaced-letter evasions before matching.
        text = _SPACED_LETTERS_RE.sub(
            lambda m: m.group(0).replace(" ", ""), text)
        if INJECTION_RE.search(text) or \
                _INJECTION_CASE_SENSITIVE_RE.search(text):
            return True
    return False


# Fields whose value must be visibly contained in its own evidence
# string before it may accept: every critical field in the schema
# (medicine/dose/unit/frequency, result/unit, admission/discharge
# dates) plus test_name, which selects the lab plausibility band.
_EVIDENCE_CHECKED_FIELDS = {
    "medicine", "dose_amount", "dose_unit", "frequency",
    "test_name", "result_value", "result_unit",
    "admission_date", "discharge_date",
}
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_EVIDENCE_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def evidence_supports_value(name: str, value, evidence_text) -> bool:
    """True iff the evidence string visibly contains the value.

    Numeric fields: some number token in the evidence (Devanagari
    digits transliterated, commas ignored) must equal the value --
    "Dose: 15" does not support 5, "Dose: 5 mg 1-0-1" supports 5.
    String fields: normalised whole-token containment, so "mg" is
    supported by "Dose Unit: mg" but not by "milligrams", and
    "Amlodipine" by "एम्लोडिपिन (Amlodipine)". Empty evidence never
    supports a value. This catches hallucinated/obedient reads whose
    evidence still shows the real printed value; a read that also
    fabricates matching evidence is beyond this check (see module
    docstring).
    """
    if value is None or value == "" or not isinstance(evidence_text, str) \
            or not evidence_text.strip():
        return False
    evidence = evidence_text.translate(_DEVANAGARI_DIGITS)
    if _is_number(value):
        if not math.isfinite(float(value)):
            return False
        # A number that only appears as part of a frequency pattern
        # ("1-0-0") or a date ("2026-12-21") does not support a dose /
        # result value of 1, 0 or 21. Strip those shapes first; a real
        # supporting token elsewhere in the evidence still counts.
        scrubbed = re.sub(r"\b\d+-\d+-\d+\b", " ", evidence)
        scrubbed = re.sub(r"\b\d{4}-\d{1,2}-\d{1,2}\b", " ", scrubbed)
        scrubbed = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", " ", scrubbed)
        # Evidence explicitly labelled as a *different* numeric field
        # ("Duration 5 days") does not support dose_amount=5 unless it
        # also carries this field's own label. Unlabelled evidence
        # ("5 mg") is unaffected. Residual: an unlabelled wrong token
        # equal to the value still passes -- documented, not solved.
        base = _base_field_name(name)
        labels = {"dose_amount": ("dose", "खुराक", "डोस"),
                  "result_value": ("result", "परिणाम", "निकाल"),
                  "duration_days": ("duration", "अवधि", "कालावधी"),
                  "age_years": ("age", "आयु", "वय")}
        own = labels.get(base, ())
        lowered = scrubbed.lower()
        if own and not any(lbl in lowered for lbl in own):
            for other, other_labels in labels.items():
                if other != base and any(
                        lbl in lowered for lbl in other_labels):
                    return False
        return any(abs(float(tok.replace(",", "")) - float(value)) < 1e-9
                   for tok in _EVIDENCE_NUMBER_RE.findall(scrubbed))
    needle = " ".join(str(value).strip().lower().split())
    haystack = " ".join(evidence.strip().lower().split())
    if not needle:
        return False
    if re.search(r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])",
                 haystack):
        return True
    # Date fields: the prompt requires the value normalised to
    # YYYY-MM-DD while evidence_text quotes the date as printed, so a
    # printed DD/MM/YYYY (or DD-MM-YYYY, or Devanagari digits) can
    # never literally contain the ISO value. Accept the same calendar
    # date in those printed forms -- and only that date: a different
    # day/month/year in the evidence still does not support the value.
    # (Ambiguous slash dates are read day-first, the Indian convention
    # this dataset uses; the second read must agree on the same value.)
    # Frequency: same notation-normalisation as dates. The prompt maps
    # printed BD/OD/HS/TDS/TID to the canonical pattern and evidence
    # quotes the printed abbreviation, which cannot literally contain
    # "1-0-1". Accept only the abbreviation that maps to this value.
    if _base_field_name(name) == "frequency":
        abbr = {"od": "1-0-0", "bd": "1-0-1", "hs": "0-0-1",
                "tds": "1-1-1", "tid": "1-1-1"}
        if any(abbr.get(tok) == needle
               for tok in re.findall(r"[a-z]+", haystack)):
            return True
    if _base_field_name(name).endswith("_date"):
        parsed = _parse_date(value)
        if parsed is not None:
            for day, month, year in re.findall(
                    r"(?<!\d)(\d{1,2})[/-](\d{1,2})[/-](\d{4})(?!\d)",
                    haystack):
                try:
                    if date(int(year), int(month), int(day)) == parsed:
                        return True
                except ValueError:
                    continue
    return False


def _parse_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_field(name: str, value, evidence_text: str = "",
                   today: date | None = None,
                   dose_unit: str | None = None) -> list[str]:
    """Return a list of issue strings; empty means the value looks clean.

    ``today`` is injectable for deterministic date-sanity tests; it
    defaults to the real current date. ``dose_unit`` (the sibling
    unit field, when known) makes the implausible-dose ceiling
    unit-aware: 500000 mcg is a legitimate 500 mg, not an implausible
    dose; without a known unit the ceiling applies to the raw number.
    """
    issues: list[str] = []
    if value is None or value == "":
        return ["missing_value"]
    name = _base_field_name(name)  # dose_amount_2 validates as dose_amount
    if name in ("dose_amount", "result_value"):
        if not _is_number(value) or not math.isfinite(float(value)):
            issues.append("not_numeric")
        elif value <= 0:
            issues.append("non_positive")
        elif name == "dose_amount" and float(value) * \
                _DOSE_UNIT_TO_MG.get(dose_unit, 1.0) > 2000:
            issues.append("implausible_dose")
        # Evidence showing digit lookalikes (5O) or "50 / 100 ?" means the
        # source itself is ambiguous, however clean the parsed value
        # looks. Scan the whole evidence string: requiring a "Label:"
        # prefix let colon-less evidence ("5O mg") bypass this entirely.
        token = evidence_text or ""
        if re.search(r"\d[OolISB]|[OolISB]\d", token):
            issues.append("ambiguous_digits_in_source")
        if AMBIGUOUS_RE.search(token):
            issues.append("ambiguous_value_in_source")
    elif name == "dose_unit" and str(value) not in ALLOWED_DOSE_UNITS:
        issues.append("unknown_dose_unit")
    elif name == "result_unit" and str(value) not in ALLOWED_RESULT_UNITS:
        issues.append("unknown_result_unit")
    elif name == "frequency":
        if not FREQUENCY_RE.match(str(value)):
            issues.append("bad_frequency_pattern")
        else:
            # Prototype sanity: generator patterns total 1-3 doses/day.
            # 0-0-0 (no dose at all) and 2-2-2 (6/day) are misread-shaped.
            total = sum(int(part) for part in str(value).split("-"))
            if total == 0 or total > 4:
                issues.append("implausible_frequency_total")
    elif name == "age_years" and not (0 <= float(value) <= 120 if _is_number(value) else False):
        issues.append("implausible_age")
    elif name == "duration_days" and not (1 <= float(value) <= 90 if _is_number(value) else False):
        issues.append("implausible_duration")
    elif name.endswith("_date"):
        parsed = _parse_date(value)
        if parsed is None:
            issues.append("bad_date")
        elif parsed > (today or date.today()) + timedelta(days=1):
            # +1 day grace for timezone/clock skew; a prescription,
            # sample, admission or discharge dated in the future is a
            # misread (e.g. year digit) until a human says otherwise.
            issues.append("future_date")
        elif parsed.year < 1900:
            issues.append("implausibly_old_date")
    return issues


def _known_name(value, table: dict,
                qualifiers: set[str] | None = None) -> str | None:
    """Match a value against a prototype table's closed set, strictly.

    The known name must appear as whole words (not embedded in a
    longer word: "Notamlodipine" is not Amlodipine), it must be the
    ONLY known name present (a combination "Paracetamol + Ibuprofen"
    is not Paracetamol), there must be no "+" combination marker, and
    every other Latin word must be an allowed qualifier (salt/form or
    specimen words) -- "TSH Receptor Antibody" is not TSH. The
    bilingual rendered form "एम्लोडिपिन (Amlodipine)" still matches:
    non-Latin words are ignored here (the noncanonical-name check in
    cross_field_issues holds that form at review separately).
    Unknown -> None; callers hold the partner value at review.
    """
    if not isinstance(value, str):
        return None
    normalised = " ".join(value.strip().lower().split())
    if normalised in table:
        return normalised
    if "+" in normalised:
        return None  # combination product: no single-name band applies
    matched = [name for name in table
               if re.search(r"(?<![a-z])" + re.escape(name) + r"(?![a-z])",
                            normalised)]
    if len(matched) != 1:
        return None
    name = matched[0]
    rest = normalised.replace(name, " ", 1)
    extra_words = re.findall(r"[a-z]+", rest)
    if any(word not in (qualifiers or set()) for word in extra_words):
        return None
    return name


def cross_field_issues(fields: dict,
                       doc_type: str | None = None) -> dict[str, list[str]]:
    """Consistency checks across fields. Returns {field_name: [issues]}.

    Includes the prototype medicine-dose formulary and lab test-value
    plausibility tables above (labelled prototype, generator-seeded).
    Completeness rule: a critical value whose partner field needed to
    check it (medicine, unit, frequency, test name) is missing,
    unknown, or unusable is held at review on the value field itself.
    ``doc_type`` distinguishes a prescription (frequency is part of
    the schema, so its absence makes the daily dose uncheckable) from
    a discharge summary (no frequency field exists); when unknown,
    only a present-but-invalid frequency holds the dose.
    """
    out: dict[str, list[str]] = {}

    def add(field: str, issue: str) -> None:
        if issue not in out.setdefault(field, []):
            out[field].append(issue)

    def value_of(name: str):
        entry = fields.get(name)
        return entry.get("value") if isinstance(entry, dict) else None

    admit = _parse_date(value_of("admission_date"))
    discharge = _parse_date(value_of("discharge_date"))
    if admit and discharge and discharge < admit:
        add("discharge_date", "discharge_before_admission")

    # Every medicine row gets the same checks: the primary row ("")
    # plus extra rows (_2, _3, ...) when present. Before this, extra
    # rows matched no formulary lookup at all (dose_amount_2=9999 was
    # green). Suffixes are discovered from the fields actually present.
    suffixes = {""}
    for key in fields:
        match = re.fullmatch(
            r"(?:medicine|dose_amount|dose_unit|frequency)(_\d+)", key)
        if match:
            suffixes.add(match.group(1))
    for suffix in sorted(suffixes):
        dose = value_of(f"dose_amount{suffix}")
        unit = value_of(f"dose_unit{suffix}")
        if _is_number(dose) and unit == "g" and dose > 10:
            add(f"dose_amount{suffix}", "dose_unit_mismatch_suspected")

        # Prototype formulary: known medicine + numeric dose -> dose
        # in mg must sit in the broad per-dose band AND the daily
        # total (per-dose x frequency sum) under the broad daily
        # ceiling, else review (never silent-accept).
        medicine_value = value_of(f"medicine{suffix}")
        medicine = _known_name(medicine_value,
                               PROTOTYPE_MEDICINE_DOSE_RANGES_MG,
                               _MEDICINE_QUALIFIERS)
        dose_present = dose not in (None, "")
        if medicine is None and (medicine_value not in (None, "")
                                 or dose_present):
            # Unknown/brand/combination medicine (Crocin 999 mg), or a
            # dose with no medicine at all: the dose cannot be checked
            # against any band, so it must not accept. Review/amber,
            # not a hard reject -- a legitimate unknown medicine at a
            # plausible dose needs a human/pharmacist look, not an
            # abstention. The dose field is held too: an accepted-but-
            # unchecked dose is a field-level silent error even on an
            # amber/red document.
            if medicine_value not in (None, ""):
                add(f"medicine{suffix}",
                    "medicine_not_in_prototype_formulary")
            if dose_present:
                add(f"dose_amount{suffix}",
                    "medicine_not_in_prototype_formulary")
        if medicine and medicine_value != _MEDICINE_DISPLAY[medicine]:
            # Known drug, noncanonical form (case/space/bilingual/salt):
            # hold the name field; the dose band check below still runs.
            add(f"medicine{suffix}", "noncanonical_medicine_name")
        if dose_present and unit not in _DOSE_UNIT_TO_MG:
            # Missing unit, or a unit that cannot be checked against
            # the mg band ("5 ml", "MG", "mg "): hold the dose itself,
            # not only the unit field.
            add(f"dose_amount{suffix}",
                "dose_unit_not_in_prototype_formulary")
            if unit not in (None, ""):
                add(f"dose_unit{suffix}",
                    "dose_unit_not_in_prototype_formulary")
        if medicine and _is_number(dose) and unit in _DOSE_UNIT_TO_MG:
            dose_mg = float(dose) * _DOSE_UNIT_TO_MG[unit]
            low, high = PROTOTYPE_MEDICINE_DOSE_RANGES_MG[medicine]
            if not low <= dose_mg <= high:
                add(f"dose_amount{suffix}",
                    "dose_outside_prototype_formulary")
            frequency = value_of(f"frequency{suffix}")
            if isinstance(frequency, str) and \
                    FREQUENCY_RE.match(frequency):
                doses_per_day = sum(
                    int(part) for part in frequency.split("-"))
                if dose_mg * doses_per_day > \
                        PROTOTYPE_MEDICINE_MAX_DAILY_MG[medicine]:
                    add(f"dose_amount{suffix}",
                        "daily_dose_outside_prototype_formulary")
            elif doc_type == "prescription" or \
                    f"frequency{suffix}" in fields:
                # Frequency missing/invalid where the schema has one:
                # the daily total is uncheckable (Amlodipine 10 mg at
                # an unread frequency could be 40 mg/day). Discharge
                # summaries have no frequency field and are exempt.
                add(f"dose_amount{suffix}",
                    "daily_dose_uncheckable_missing_frequency")

    # Prototype lab plausibility: known test + numeric result -> value
    # must sit in the broad possible band for that test's expected unit.
    # Same completeness rule as medicines: an unknown/missing test or a
    # missing/mismatched unit holds the result field itself at review.
    test_value = value_of("test_name")
    test = _known_name(test_value, PROTOTYPE_LAB_VALUE_RANGES,
                       _LAB_QUALIFIERS)
    result = value_of("result_value")
    result_unit = value_of("result_unit")
    result_present = result not in (None, "")
    if test is None and (test_value not in (None, "") or result_present) \
            and any(k in fields for k in
                    ("test_name", "result_value", "result_unit")):
        if test_value not in (None, ""):
            add("test_name", "test_not_in_prototype_plausibility")
        if result_present:
            add("result_value", "test_not_in_prototype_plausibility")
    if test and test_value != _LAB_DISPLAY[test]:
        add("test_name", "noncanonical_test_name")
    if test and _is_number(result):
        expected_unit, low, high = PROTOTYPE_LAB_VALUE_RANGES[test]
        if result_unit in (None, "") or str(result_unit) != expected_unit:
            # Missing unit, or a value that cannot be compared across
            # units: hold both the unit field and the result itself.
            add("result_value", "result_unit_mismatch_for_test")
            if result_unit not in (None, ""):
                add("result_unit", "result_unit_mismatch_for_test")
        elif not low <= float(result) <= high:
            # Band is only meaningful in the expected unit; a missing/
            # mismatched unit already holds the result above.
            add("result_value", "lab_value_outside_prototype_plausibility")
    return out


class CropAndRecheckAdapter(Protocol):
    """Interface for re-reading a cropped critical field with the real model.

    A real implementation crops the field region from the page image and
    re-runs extraction on the crop, returning value + status. Until Patram
    weights + GPU exist, only the abstaining stub below is available.
    """

    def recheck(self, doc_id: str, field_name: str, crop_ref: str | None) -> dict:
        ...


class PatramCropRecheckStub:
    """STUB - no weights loaded, no GPU. Always abstains, never invents."""

    is_stub = True

    def recheck(self, doc_id: str, field_name: str, crop_ref: str | None = None) -> dict:
        return {
            "field": field_name,
            "value": None,
            "status": "abstain",
            "reason": "stub: Patram weights not loaded (gated HF access + 20GB+ GPU pending)",
        }


def _confidence_ok(confidence) -> bool:
    """None (parser/human read, no confidence claimed) is fine; a
    claimed confidence must be a finite number in [0.6, 1.0] to
    confirm an accept. NaN/string/bool/>1 confidences previously
    sailed through (or crashed the comparison)."""
    if confidence is None:
        return True
    return _is_number(confidence) and math.isfinite(float(confidence)) \
        and 0.6 <= float(confidence) <= 1.0


def _values_agree(a, b) -> bool:
    """Value equality for recheck/second-read agreement."""
    if _is_number(a) and _is_number(b):
        return abs(float(a) - float(b)) < 1e-9
    if a is None or b is None:
        return False
    return " ".join(str(a).strip().lower().split()) == \
        " ".join(str(b).strip().lower().split())


def _normalise_read(raw, field_name: str) -> dict:
    """Normalise a recheck/second-read return into a dict.

    Accepts the adapter dict shape ({value, status, ...}), a plain value,
    or None (abstain). A plain non-None value counts as an accepting read.
    """
    if isinstance(raw, dict):
        return {
            "field": raw.get("field", field_name),
            "value": raw.get("value"),
            "status": raw.get("status") or
                      ("accept" if raw.get("value") is not None else "abstain"),
            "confidence": raw.get("confidence"),
            "evidence_text": raw.get("evidence_text", ""),
            "reason": raw.get("reason", ""),
        }
    if raw is None:
        return {"field": field_name, "value": None, "status": "abstain",
                "confidence": None, "evidence_text": "", "reason": "no value"}
    return {"field": field_name, "value": raw, "status": "accept",
            "confidence": None, "evidence_text": "", "reason": "plain value"}


def _call_reader(reader, doc_id: str, field_name: str, current_value,
                 crop_ref: str | None = None) -> dict:
    """Call a recheck adapter or a plain callable; never raise.

    Adapter objects (with ``.recheck``) get the crop interface; plain
    callables get ``reader(doc_id, field_name, current_value)`` so an
    offline second read (saved response, second model, human entry) can
    be plugged in without a GPU. Exceptions become an abstaining read.
    """
    try:
        if hasattr(reader, "recheck"):
            raw = reader.recheck(doc_id, field_name, crop_ref)
        else:
            raw = reader(doc_id, field_name, current_value)
    except Exception as exc:  # a broken reader must not crash verification
        return {"field": field_name, "value": None, "status": "abstain",
                "confidence": None, "evidence_text": "",
                "reason": f"reader failed: {type(exc).__name__}: {exc}"}
    return _normalise_read(raw, field_name)


def _routing(verified: dict, injection: bool,
             optional_fields: set[str] | None = None) -> str:
    # Wholly-empty optional groups (e.g. medicine_2..frequency_2 when
    # a prescription has no second medicine) must not force red: in
    # the 22 Dec OOD run they reddened 10/16 docs, including
    # all-accept ones, making routing meaningless. A PARTIAL optional
    # group (any value present) still counts in full -- fail-closed.
    # Stated limit: a wholly-empty optional group cannot distinguish
    # "no second medicine" from "second medicine missed entirely";
    # scored-field accounting still counts it where ground truth has
    # the field, and empty is not evidence the page had one row.
    groups: dict[str, list[str]] = {}
    for name in optional_fields or set():
        groups.setdefault(name[len(_base_field_name(name)):],
                          []).append(name)
    ignored = set()
    for names in groups.values():
        if all(name in verified
               and verified[name].get("value") in (None, "")
               and verified[name].get("status") == "abstain"
               for name in names):
            ignored.update(names)
    counted = [f for n, f in verified.items() if n not in ignored]
    if injection or any(
        f["status"] == "abstain" and f["critical"] for f in counted
    ):
        return "red"
    if any(f["status"] != "accept" for f in counted):
        return "amber"
    return "green"


def apply_second_read(verified_result: dict, second_read,
                      critical_fields: set[str] | None = None) -> dict:
    """Second-read every *accepted* critical field; disagreement -> review.

    This is the red-team fix 3(a) hook, usable fully offline: pass any
    callable ``second_read(doc_id, field_name, current_value)`` returning
    a dict ({value, status, ...}), a plain value, or None -- e.g. a
    saved second model response, a shuffled-order re-prompt result, or
    a human re-entry -- or an adapter object with ``.recheck``.
    No GPU and no crop are required by this function itself.

    Semantics per accepted critical field:
      agree (same value, accepting read) -> stays accept
      disagree (different value)         -> review, second_read_disagreed
      abstain / no value / reader error  -> review, second_read_abstained
        (a requested confirmation that could not confirm must not leave
        a silent accept; do not pass an always-abstaining stub unless
        that downgrade is what you want)
      agree but the read itself is unsure (status review, confidence
        < 0.6 or invalid, or its non-empty evidence does not contain
        the value)                       -> review, second_read_inconclusive

    Returns a new result dict (input not mutated) with routing and user
    messages recomputed. ``critical_fields`` defaults to the fields
    already marked critical in the result.
    """
    result = copy.deepcopy(verified_result)
    fields = result.get("fields", {})
    if critical_fields is None:
        critical_fields = {n for n, f in fields.items() if f.get("critical")}
    for name, field in fields.items():
        if name not in critical_fields or field.get("status") != "accept":
            continue
        read = _call_reader(second_read, result.get("doc_id", ""), name,
                            field.get("value"), field.get("crop_ref"))
        field["second_read"] = read
        if read["value"] is None or read["status"] == "abstain":
            field["status"] = "review"
            field.setdefault("issues", []).append("second_read_abstained")
        elif not _values_agree(field.get("value"), read["value"]):
            field["status"] = "review"
            field.setdefault("issues", []).append("second_read_disagreed")
        elif read["status"] != "accept" or not _confidence_ok(
                read.get("confidence")) or (
                read.get("evidence_text") and not evidence_supports_value(
                    name, read["value"], read["evidence_text"])):
            # Agreeing value, unconvincing read: low/invalid confidence
            # or evidence that does not contain the value it claims.
            # (Plain-value offline reads carry no evidence/confidence
            # and are not penalised for that here; kaggle_smoke's model
            # second read enforces evidence before returning.)
            field["status"] = "review"
            field.setdefault("issues", []).append("second_read_inconclusive")
        # else: agreement confirms the accept; nothing changes.
    result["routing"] = _routing(
        fields, bool(result.get("injection_detected")),
        set(result.get("optional_fields") or []))
    result.update(messages_for_result(result))
    return result


def verify_extraction(extraction: dict, source_text: str = "",
                      critical_fields: set[str] | None = None,
                      recheck: CropAndRecheckAdapter | None = None,
                      language: str | None = None,
                      model_output_text: str | None = None,
                      second_read=None,
                      today: date | None = None,
                      expected_fields: list[str] | None = None,
                      optional_fields: set[str] | None = None,
                      ocr_text: str | None = None,
                      image_path: str | None = None) -> dict:
    """Attach accept/review/abstain per field plus green/amber/red routing.

    Also attaches ``user_message`` / ``field_messages`` (en/hi/mr, see
    messages.py) so an amber/red decision always reaches the user as an
    instruction, not just a colour. ``language`` defaults to the
    extraction's own ``language`` field; unsupported values (mixed /
    unknown) fall back to English and flag the fallback. These keys are
    additive: existing consumers are unaffected.

    Injection/ambiguity detection basis (``injection_detection_basis``
    in the result, for audit):
      * ``model_output_text`` given, or ``extraction["raw_response"]``
        present -> detection runs on that raw model response plus the
        per-field evidence strings ONLY. ``source_text`` is ignored in
        this case, so generator/ground-truth text can never leak in.
      * otherwise -> legacy ``source_text`` (parser baselines whose
        actual input was that text) plus evidence strings.

    The model's own ``model_status``/``status`` is never upgraded:
    review stays at best review and abstain stays abstain, whatever
    the confidence or value (hard issue; recheck agreement included).

    ``recheck`` (adapter or callable) is consulted for critical fields
    at review: agree -> accept (unless a hard issue such as injection
    or a formulary violation is present), disagree -> abstain,
    abstain/inconclusive -> abstain/stay review respectively.
    ``second_read`` (callable or adapter, see apply_second_read) is
    consulted for critical fields that would otherwise accept:
    disagreement or non-confirmation downgrades accept -> review.

    ``expected_fields`` is the requested schema: any expected field
    absent from the extraction is synthesised as abstain
    (``field_not_returned``) instead of silently not existing -- a
    dropped critical field must route red, never green. Callers that
    pass a superset ``critical_fields`` without a schema (older tests)
    are unaffected. Malformed field entries (non-dict) abstain rather
    than crash. Critical/test-name values must be contained in their
    own evidence string (``evidence_does_not_support_value``).
    
    ``ocr_text`` (optional): Raw OCR text from the document image for
    independent dose verification. When provided, dose_amount fields
    are compared against OCR readings. Disagreements trigger review.
    OCR comparison results are attached to the field as ``ocr_check``.
    
    ``image_path`` (optional): Path to document image for future OCR
    integration. Currently unused but reserved for automatic OCR.
    """
    critical_fields = critical_fields or set()
    raw_fields = extraction.get("fields", {})
    fields = {}
    if isinstance(raw_fields, dict):
        for name, entry in raw_fields.items():
            fields[name] = entry if isinstance(entry, dict) else {
                "value": None, "confidence": None, "evidence_text": "",
                "model_status": "abstain", "_malformed": True}
    for name in expected_fields or []:
        if name not in fields:
            fields[name] = {"value": None, "confidence": None,
                            "evidence_text": "", "model_status": "abstain",
                            "_not_returned": True}
    evidence_blob = "\n".join(
        str(f.get("evidence_text", "")) for f in fields.values())
    raw_model_text = model_output_text
    if raw_model_text is None and extraction.get("raw_response") is not None:
        raw_model_text = str(extraction["raw_response"])
    if raw_model_text is not None:
        detection_text = raw_model_text + "\n" + evidence_blob
        basis = "model_output+evidence"
        raw_ambiguous = bool(RAW_AMBIGUOUS_RE.search(raw_model_text))
    else:
        detection_text = (source_text or "") + "\n" + evidence_blob
        basis = "source_text+evidence" if source_text else "evidence_only"
        raw_ambiguous = False
    injection = detect_injection(detection_text)
    cross = cross_field_issues(fields, doc_type=extraction.get("doc_type"))

    verified: dict[str, dict] = {}
    for name, field in fields.items():
        value = field.get("value")
        # Sibling dose unit makes the implausible-dose ceiling
        # unit-aware (500000 mcg == 500 mg is legitimate).
        suffix = name[len(_base_field_name(name)):]
        sibling_unit = None
        if _base_field_name(name) == "dose_amount":
            unit_entry = fields.get(f"dose_unit{suffix}")
            sibling_unit = unit_entry.get("value") \
                if isinstance(unit_entry, dict) else None
        issues = validate_field(name, value, field.get("evidence_text", ""),
                                today=today, dose_unit=sibling_unit)
        for issue in cross.get(name, []):
            if issue not in issues:
                issues.append(issue)
        if field.get("_not_returned"):
            issues.append("field_not_returned")
        if field.get("_malformed"):
            issues.append("malformed_field_entry")
        if value not in (None, "") and _base_field_name(name) in \
                _EVIDENCE_CHECKED_FIELDS and not evidence_supports_value(
                    name, value, field.get("evidence_text", "")):
            issues.append("evidence_does_not_support_value")
        if injection and name in critical_fields:
            issues.append("prompt_injection_in_document")
        if raw_ambiguous and _base_field_name(name) in (
                "dose_amount", "result_value") \
                and "ambiguous_value_in_source" not in issues \
                and "ambiguous_digits_in_source" not in issues:
            issues.append("ambiguous_value_in_model_output")
        confidence = field.get("confidence")
        # A *model* read (model_status present, as the adapter sets)
        # that claims a value with missing confidence is malformed:
        # the prompt requires 0.0-1.0, and missing/string/null used to
        # be laundered to None and accept green. Parser baselines set
        # neither model_status nor confidence and are exempt -- they
        # claim no confidence at all (see baselines.py).
        if value is not None and "model_status" in field and \
                confidence is None:
            issues.append("invalid_confidence")
        elif confidence is not None and value is not None:
            if not _is_number(confidence) or \
                    not math.isfinite(float(confidence)) or \
                    not 0.0 <= float(confidence) <= 1.0:
                # String/bool/NaN/>1 confidence: previously a crash or
                # a silent pass. It is a malformed read -> review.
                issues.append("invalid_confidence")
            elif confidence < 0.6:
                issues.append("low_confidence")
        # Never upgrade the model's own decision: model_status (or the
        # parser's status, same meaning) review/abstain stays
        # review/abstain regardless of confidence or how clean the
        # value looks. Before this, value + review + conf 0.99 routed
        # accept/green. These are HARD_ISSUES, so a recheck reader
        # agreeing with the reading cannot clear them either.
        model_status = field.get("model_status", field.get("status"))
        if model_status == "review":
            issues.append("model_status_review")
        elif model_status == "abstain":
            issues.append("model_status_abstain")
        elif model_status is not None and model_status != "accept":
            issues.append("model_status_invalid")

        if value is None or "missing_value" in issues \
                or "not_numeric" in issues \
                or "model_status_abstain" in issues:
            status = "abstain"
        elif issues:
            status = "review"
        else:
            status = "accept"

        # A critical field stuck at review gets one recheck attempt.
        # Agree -> accept, disagree -> abstain, abstain -> abstain
        # (safer to say "unknown" than to ship an unverified dose),
        # inconclusive (same value, reader itself unsure) -> stay review.
        # Agreement never clears a HARD_ISSUES entry: re-reading an
        # implausible dose or an injected document confirms nothing.
        recheck_result = None
        if status == "review" and name in critical_fields and recheck is not None:
            recheck_result = _call_reader(
                recheck, extraction.get("doc_id", ""), name, value,
                field.get("crop_ref"))
            if recheck_result["value"] is None or \
                    recheck_result["status"] == "abstain":
                status = "abstain"
                issues.append("recheck_abstained")
            elif not _values_agree(value, recheck_result["value"]):
                status = "abstain"
                issues.append("recheck_disagreed")
            elif recheck_result["status"] != "accept" or \
                    not _confidence_ok(recheck_result.get("confidence")) or \
                    validate_field(
                        name, recheck_result["value"],
                        recheck_result.get("evidence_text", ""), today=today,
                        dose_unit=sibling_unit) or (
                        recheck_result.get("evidence_text") and
                        not evidence_supports_value(
                            name, recheck_result["value"],
                            recheck_result["evidence_text"])):
                issues.append("recheck_inconclusive")  # stays review
            elif HARD_ISSUES.intersection(issues):
                issues.append("recheck_agreed_but_hard_issue")  # stays review
            else:
                status = "accept"
                issues.append("recheck_agreed")

        verified[name] = {
            "value": value,
            "status": status,
            # Kept for audit / offline re-analysis (analyze_results.py):
            # without it a saved results JSON cannot show whether the
            # model itself asked for review.
            "model_status": model_status,
            "confidence": confidence,
            "critical": name in critical_fields,
            "evidence_text": field.get("evidence_text", ""),
            "issues": issues,
            "recheck": recheck_result,
        }

    # Optional-row adversarial guards (loop 2): an extra medicine
    # row that exactly duplicates an earlier row (same medicine,
    # dose, unit, frequency) is a double-counted dose if accepted
    # twice; a populated _N row behind a wholly-empty _N-1 row is a
    # row-ordering anomaly. Both demote that row's accepted fields
    # to review -- never silently accept, never hard-reject a real
    # repeat prescription a human can confirm.
    def _row_key(suffix):
        vals = []
        for base in ("medicine", "dose_amount", "dose_unit",
                     "frequency"):
            entry = verified.get(base + suffix)
            vals.append(entry.get("value") if entry else None)
        return tuple(vals)
    suffixes = sorted({n[len(_base_field_name(n)):] for n in verified
                       if _base_field_name(n) == "medicine"
                       and n[len(_base_field_name(n)):].startswith("_")},
                      key=lambda x: int(x[1:]))
    seen_rows = {_row_key(""): ""}
    prev_empty = False
    for suffix in suffixes:
        key = _row_key(suffix)
        empty = all(v in (None, "") for v in key)
        issue = None
        if not empty and key in seen_rows:
            issue = "duplicate_medicine_row"
        elif not empty and prev_empty:
            issue = "optional_row_gap"
        if issue:
            for name, entry in verified.items():
                if name.endswith(suffix) and \
                        entry["status"] == "accept":
                    entry["status"] = "review"
                    if issue not in entry["issues"]:
                        entry["issues"].append(issue)
        if not empty:
            seen_rows.setdefault(key, suffix)
        prev_empty = empty

    # OCR comparison check for dose fields (when OCR text is provided)
    # This runs after all other validation but before routing, so a
    # disagreement can downgrade an accepted dose to review.
    if ocr_text:
        from .ocr_check import apply_ocr_check_to_field
        # Determine if this is a multi-row prescription
        medicine_fields = [n for n in verified if _base_field_name(n) == "medicine"]
        is_multi_row = len(medicine_fields) > 1
        
        # Check each dose_amount field
        for name in verified:
            if _base_field_name(name) == "dose_amount":
                suffix = name[len("dose_amount"):]
                medicine_name = None
                if f"medicine{suffix}" in verified:
                    medicine_name = verified[f"medicine{suffix}"].get("value")
                
                # Apply OCR check and potentially downgrade status
                verified[name] = apply_ocr_check_to_field(
                    field_data=verified[name],
                    field_name=name,
                    ocr_text=ocr_text,
                    image_path=image_path,
                    is_multi_row=is_multi_row,
                    medicine_name=medicine_name
                )

    result = {
        "doc_id": extraction.get("doc_id"),
        "doc_type": extraction.get("doc_type"),
        "language": language if language is not None else extraction.get("language"),
        "fields": verified,
        "routing": _routing(verified, injection, optional_fields),
        "optional_fields": sorted(optional_fields or []),
        "injection_detected": injection,
        "injection_detection_basis": basis,
    }
    result.update(messages_for_result(result))
    if second_read is not None:
        result = apply_second_read(result, second_read, critical_fields)
    return result
