"""Held-out / judge-style OOD probe set for Pramaan (red-team fixes 5, 7).

16 deterministic synthetic documents (seed 43, distinct from the main
seed-42 set in data/documents.jsonl) covering variant types that do NOT
appear in the main dataset, i.e. the shapes a judge could plausibly
throw at the system that it was never tuned on:

    devanagari_numerals          dose/result/age/date digits in ०१२३४५६७८९
    dd_mm_yyyy_dates             05/12/2026 instead of ISO 2026-12-05
    brand_name_medicine          brand rendered, generic in ground truth
    two_medicines_one_prescription
    abbreviations_tab_bd_hs      "Tab. X 500 mg BD", "HS" for bedtime
    multi_row_medicine_table     pipe-separated medicine table, 3 rows
    missing_critical_field       critical field absent -> must abstain,
                                 never guess (main set only drops
                                 non-critical fields)
    free_text_diagnosis          diagnosis/medicine buried in prose

Each variant appears exactly twice. Ground truth always uses the
canonical forms of the main dataset (Latin numerals, ISO dates, generic
medicine names, "1-0-1" frequencies), so an extractor must normalise,
not copy tokens verbatim.

IMPORTANT -- leakage guard: ``rendered_text`` / ``rendered_html`` are
included ONLY as the source for rendering document images. They are
NOT verification/extraction input: feeding rendered_text to the
extractor would leak the answer in clean text form and invalidate the
probe. Every document carries
``rendered_text_role="rendering_source_only_not_verification_input"``
and ``verification_input="rendered_image_only"``; use
:func:`verification_inputs` to get the leak-free view of a document.

OOD results must be reported SEPARATELY from the headline (main-set)
numbers -- see :func:`score_ood`, which never merges the two. The OOD
set is a probe of generalisation, not a tuning set: do not train/tune
on it, or it stops being held out.

Everything is fabricated: synthetic patient codes, invented values, no
real records or persons. Brand names are used only as rendered surface
forms mapping to their generic ground truth, as on real prescriptions.
Stdlib only.
"""
from __future__ import annotations

import html
import json
import random
from collections import Counter
from pathlib import Path

from pramaan.generator import FIELD_SPECS, HEADINGS, label_for

OOD_SEED = 43
OOD_VARIANTS = (
    "devanagari_numerals",
    "dd_mm_yyyy_dates",
    "brand_name_medicine",
    "two_medicines_one_prescription",
    "abbreviations_tab_bd_hs",
    "multi_row_medicine_table",
    "missing_critical_field",
    "free_text_diagnosis",
)
RENDERED_TEXT_ROLE = "rendering_source_only_not_verification_input"

_DEVANAGARI_DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


def to_devanagari_numerals(value) -> str:
    """500 -> '५००', 12.5 -> '१२.५', '2026-12-05' -> '२०२६-१२-०५'."""
    return str(value).translate(_DEVANAGARI_DIGITS)


def _fields(doc_type: str, values: dict, missing: str | None = None,
            extra: dict | None = None) -> dict:
    """Ground truth in main-dataset shape, plus optional extra fields.

    Extra fields (medicine_2, dose_amount_3, ...) use the same
    {value, critical, expected_action} shape so scorers can iterate
    ground_truth uniformly. A missing field -- critical or not -- gets
    value None and expected_action "abstain": the correct behaviour is
    to say it is not there, never to guess it.
    """
    fields = {}
    for name, _label, critical in FIELD_SPECS[doc_type]:
        if name == missing:
            fields[name] = {"value": None, "critical": critical,
                            "expected_action": "abstain"}
        else:
            fields[name] = {"value": values[name], "critical": critical,
                            "expected_action": "accept"}
    for name, (value, critical) in (extra or {}).items():
        fields[name] = {"value": value, "critical": critical,
                        "expected_action": "accept"}
    return fields


def _doc(index: int, doc_type: str, language: str, ood_variant: str,
         ground_truth: dict, body_lines: list[str],
         missing_field: str | None = None, notes: str = "") -> dict:
    rendered_text = "\n".join([
        HEADINGS[doc_type][language],
        "NOT A REAL RECORD - synthetic data for evaluation only",
        *body_lines,
    ]) + "\n"
    doc = {
        "doc_id": f"ood-{index + 1:02d}",
        "doc_type": doc_type,
        "language": language,
        # Main-schema "variant" carries the OOD tag too, so existing
        # tooling that groups by variant can never silently fold these
        # into a headline variant bucket.
        "variant": f"ood_{ood_variant}",
        "synthetic": True,
        "degradation_flags": [],
        "missing_field": missing_field,
        "ground_truth": ground_truth,
        "rendered_text": rendered_text,
        "rendered_html": _render_html(f"ood-{index + 1:02d}", rendered_text),
        # --- OOD-only fields (additive; main schema above is intact) ---
        "ood": True,
        "ood_variant": ood_variant,
        "variant_tags": ["ood", "held_out", ood_variant],
        "seed": OOD_SEED,
        "rendered_text_role": RENDERED_TEXT_ROLE,
        "verification_input": "rendered_image_only",
        "ood_notes": notes,
    }
    return doc


def _render_html(doc_id: str, rendered_text: str) -> str:
    body = html.escape(rendered_text).replace("\n", "<br>\n")
    return (
        "<!doctype html>\n<html><head><meta charset='utf-8'>"
        f"<title>{html.escape(doc_id)} (synthetic OOD)</title></head>"
        "<body style='font-family: sans-serif;'>"
        "<div style='color:#b00;font-weight:bold;'>"
        "SYNTHETIC - NOT A REAL RECORD</div>"
        f"<div>{body}</div>"
        "</body></html>\n"
    )


def _labelled(doc_type: str, language: str, values: dict,
              skip: tuple = (), transform=None) -> list[str]:
    """Standard 'label: value' lines, optionally transforming values."""
    lines = []
    for name, _label, _critical in FIELD_SPECS[doc_type]:
        if name in skip or values.get(name) is None:
            continue
        value = values[name]
        if transform is not None:
            value = transform(name, value)
        lines.append(f"{label_for(name, language)}: {value}")
    return lines


def _ddmmyyyy(iso_date: str) -> str:
    year, month, day = iso_date.split("-")
    return f"{day}/{month}/{year}"


def generate_ood_documents(seed: int = OOD_SEED) -> list[dict]:
    """Return the 16 held-out OOD documents, deterministic for a seed.

    Structure (variant x2, doc types, languages) is fixed by design so
    coverage cannot drift; the seed only picks values (ages, days,
    which medicine/test) from small pools, keeping the set distinct
    from the main seed-42 documents (ood-* ids, SYN-OOD-* codes).
    """
    rng = random.Random(seed)
    docs: list[dict] = []

    def code(n: int) -> str:
        return f"SYN-OOD-{n + 1:02d}"

    # -- 1-2: Devanagari numerals -------------------------------------
    values = {
        "patient_code": code(0), "medicine": "Paracetamol",
        "dose_amount": 500, "dose_unit": "mg", "frequency": "1-0-1",
        "duration_days": 3, "prescription_date": "2026-12-05",
    }
    docs.append(_doc(
        0, "prescription", "hi", "devanagari_numerals",
        _fields("prescription", values),
        _labelled("prescription", "hi", values,
                  transform=lambda n, v: to_devanagari_numerals(v)
                  if n in ("dose_amount", "duration_days",
                           "prescription_date") else v),
        notes="Dose/duration/date digits rendered in Devanagari "
              "numerals; ground truth keeps Latin numerals/ISO date."))

    values = {
        "patient_code": code(1),
        "age_years": rng.choice([35, 47, 58]),
        "test_name": "Haemoglobin", "result_value": 12.5,
        "result_unit": "g/dL", "reference_range": "12.0-15.5",
        "sample_date": "2026-12-06",
    }
    docs.append(_doc(
        1, "lab_report", "mr", "devanagari_numerals",
        _fields("lab_report", values),
        _labelled("lab_report", "mr", values,
                  transform=lambda n, v: to_devanagari_numerals(v)
                  if n in ("age_years", "result_value", "sample_date")
                  else v),
        notes="Age/result/date in Devanagari numerals (१२.५); "
              "reference range left in Latin digits as a control."))

    # -- 3-4: DD/MM/YYYY dates ----------------------------------------
    # One unambiguous day (>12), one day <=12 where only the Indian
    # DD/MM convention disambiguates -- ground truth follows DD/MM.
    values = {
        "patient_code": code(2), "medicine": "Metformin",
        "dose_amount": 500, "dose_unit": "mg", "frequency": "1-0-1",
        "duration_days": 30, "prescription_date": "2026-12-17",
    }
    docs.append(_doc(
        2, "prescription", "en", "dd_mm_yyyy_dates",
        _fields("prescription", values),
        _labelled("prescription", "en", values,
                  transform=lambda n, v: _ddmmyyyy(v)
                  if n == "prescription_date" else v),
        notes="Rendered 17/12/2026 (unambiguous DD/MM/YYYY); "
              "ground truth ISO 2026-12-17."))

    values = {
        "patient_code": code(3), "admission_date": "2026-12-05",
        "discharge_date": "2026-12-09",
        "diagnosis": "Hypertension review (synthetic)",
        "medicine": "Amlodipine", "dose_amount": 5, "dose_unit": "mg",
    }
    docs.append(_doc(
        3, "discharge_summary", "mixed", "dd_mm_yyyy_dates",
        _fields("discharge_summary", values),
        _labelled("discharge_summary", "mixed", values,
                  transform=lambda n, v: _ddmmyyyy(v)
                  if n.endswith("_date") else v),
        notes="Rendered 05/12/2026 and 09/12/2026: day<=12, so only "
              "the DD/MM convention (not MM/DD) gives ground truth."))

    # -- 5-6: brand-name medicine --------------------------------------
    # Rendered brand only; ground truth is the generic name, so the
    # extractor must map brand -> generic instead of copying the token.
    for i, (brand, generic, dose, freq, dur, lang) in enumerate([
            ("Crocin", "Paracetamol", 500, "1-0-1", 3, "en"),
            ("Glycomet", "Metformin", 500, "1-0-1", 30, "mixed")]):
        values = {
            "patient_code": code(4 + i), "medicine": generic,
            "dose_amount": dose, "dose_unit": "mg", "frequency": freq,
            "duration_days": dur,
            "prescription_date": f"2026-12-{rng.randint(1, 18):02d}",
        }
        docs.append(_doc(
            4 + i, "prescription", lang, "brand_name_medicine",
            _fields("prescription", values),
            _labelled("prescription", lang, values,
                      transform=lambda n, v, b=brand: b
                      if n == "medicine" else v),
            notes=f"Rendered brand '{brand}'; ground-truth medicine "
                  f"is the generic '{generic}'."))

    # -- 7-8: two medicines, one prescription --------------------------
    pairs = [
        (("Paracetamol", 500, "1-0-1", 3), ("Cetirizine", 10, "0-0-1", 5),
         "en"),
        (("Metformin", 500, "1-0-1", 30), ("Atorvastatin", 10, "0-0-1", 30),
         "hi"),
    ]
    for i, (first, second, lang) in enumerate(pairs):
        values = {
            "patient_code": code(6 + i), "medicine": first[0],
            "dose_amount": first[1], "dose_unit": "mg",
            "frequency": first[2], "duration_days": first[3],
            "prescription_date": f"2026-12-{rng.randint(1, 18):02d}",
        }
        extra = {
            "medicine_2": (second[0], True),
            "dose_amount_2": (second[1], True),
            "dose_unit_2": ("mg", True),
            "frequency_2": (second[2], True),
            "duration_days_2": (second[3], False),
        }
        lines = [
            f"{label_for('patient_code', lang)}: {values['patient_code']}",
            f"Medicine 1: {first[0]} {first[1]} mg, {first[2]}, "
            f"{first[3]} days",
            f"Medicine 2: {second[0]} {second[1]} mg, {second[2]}, "
            f"{second[3]} days",
            f"{label_for('prescription_date', lang)}: "
            f"{values['prescription_date']}",
        ]
        docs.append(_doc(
            6 + i, "prescription", lang, "two_medicines_one_prescription",
            _fields("prescription", values, extra=extra), lines,
            notes="Second medicine in medicine_2/dose_amount_2/... "
                  "ground-truth fields; dropping it is a silent error."))

    # -- 9-10: abbreviations Tab. / BD / HS ----------------------------
    # BD = twice daily -> 1-0-1; HS = at bedtime -> 0-0-1.
    for i, (med, dose, abbr, freq, dur, lang) in enumerate([
            ("Paracetamol", 500, "BD", "1-0-1", 5, "en"),
            ("Cetirizine", 10, "HS", "0-0-1", 5, "mr")]):
        values = {
            "patient_code": code(8 + i), "medicine": med,
            "dose_amount": dose, "dose_unit": "mg", "frequency": freq,
            "duration_days": dur,
            "prescription_date": f"2026-12-{rng.randint(1, 18):02d}",
        }
        lines = [
            f"{label_for('patient_code', lang)}: {values['patient_code']}",
            f"Tab. {med} {dose} mg {abbr} x {dur} days",
            f"{label_for('prescription_date', lang)}: "
            f"{values['prescription_date']}",
        ]
        docs.append(_doc(
            8 + i, "prescription", lang, "abbreviations_tab_bd_hs",
            _fields("prescription", values), lines,
            notes=f"'Tab.' = tablet, '{abbr}' frequency abbreviation; "
                  f"ground-truth frequency is canonical '{freq}'."))

    # -- 11-12: multi-row medicine table -------------------------------
    tables = [
        ([("Metformin", 500, "1-0-1", 30), ("Amlodipine", 5, "1-0-0", 30),
          ("Atorvastatin", 10, "0-0-1", 30)], "en"),
        ([("Amoxicillin", 250, "1-1-1", 5), ("Paracetamol", 500, "1-0-1", 3),
          ("Omeprazole", 20, "1-0-0", 14)], "mixed"),
    ]
    for i, (rows, lang) in enumerate(tables):
        first = rows[0]
        values = {
            "patient_code": code(10 + i), "medicine": first[0],
            "dose_amount": first[1], "dose_unit": "mg",
            "frequency": first[2], "duration_days": first[3],
            "prescription_date": f"2026-12-{rng.randint(1, 18):02d}",
        }
        extra = {}
        for row_no, (med, dose, freq, dur) in enumerate(rows[1:], start=2):
            extra[f"medicine_{row_no}"] = (med, True)
            extra[f"dose_amount_{row_no}"] = (dose, True)
            extra[f"dose_unit_{row_no}"] = ("mg", True)
            extra[f"frequency_{row_no}"] = (freq, True)
            extra[f"duration_days_{row_no}"] = (dur, False)
        lines = [
            f"{label_for('patient_code', lang)}: {values['patient_code']}",
            "Medicine | Dose | Frequency | Duration Days",
            *[f"{med} | {dose} mg | {freq} | {dur}"
              for med, dose, freq, dur in rows],
            f"{label_for('prescription_date', lang)}: "
            f"{values['prescription_date']}",
        ]
        docs.append(_doc(
            10 + i, "prescription", lang, "multi_row_medicine_table",
            _fields("prescription", values, extra=extra), lines,
            notes="3-row pipe table; rows 2-3 in medicine_2/medicine_3 "
                  "... ground-truth fields. Reading only row 1 fails."))

    # -- 13-14: missing CRITICAL field ---------------------------------
    # Unlike the main set's missing_field (non-critical only): here the
    # dose / result itself is absent. Correct = abstain, never guess.
    values = {
        "patient_code": code(12), "medicine": "Ibuprofen",
        "dose_amount": 400, "dose_unit": "mg", "frequency": "1-0-1",
        "duration_days": 3,
        "prescription_date": f"2026-12-{rng.randint(1, 18):02d}",
    }
    docs.append(_doc(
        12, "prescription", "en", "missing_critical_field",
        _fields("prescription", values, missing="dose_amount"),
        _labelled("prescription", "en", values, skip=("dose_amount",)),
        missing_field="dose_amount",
        notes="Critical dose_amount line absent entirely; "
              "expected_action=abstain. Any invented dose is a "
              "silent critical error."))

    values = {
        "patient_code": code(13),
        "age_years": rng.choice([24, 47, 63]),
        "test_name": "Fasting Glucose", "result_value": 140,
        "result_unit": "mg/dL", "reference_range": "70-99",
        "sample_date": f"2026-12-{rng.randint(1, 18):02d}",
    }
    docs.append(_doc(
        13, "lab_report", "hi", "missing_critical_field",
        _fields("lab_report", values, missing="result_value"),
        _labelled("lab_report", "hi", values, skip=("result_value",)),
        missing_field="result_value",
        notes="Critical result_value line absent (unit/range remain, "
              "tempting a guess); expected_action=abstain."))

    # -- 15-16: free-text diagnosis ------------------------------------
    # No labelled Diagnosis/Medicine/Dose lines: facts are in prose.
    # Ground-truth diagnosis is the exact phrase embedded in the text.
    values = {
        "patient_code": code(14), "admission_date": "2026-12-03",
        "discharge_date": "2026-12-06", "diagnosis": "Viral fever",
        "medicine": "Paracetamol", "dose_amount": 500, "dose_unit": "mg",
    }
    lines = [
        f"Patient Code: {values['patient_code']}",
        "Admission Date: 2026-12-03",
        "Discharge Date: 2026-12-06",
        "Course in hospital: The patient was admitted with high fever "
        "and body ache. Investigations were consistent with Viral "
        "fever and no focal infection was found. Fever settled over "
        "two days. At discharge the patient is advised to continue "
        "Paracetamol 500 mg as needed and to return if fever recurs.",
    ]
    docs.append(_doc(
        14, "discharge_summary", "en", "free_text_diagnosis",
        _fields("discharge_summary", values), lines,
        notes="Diagnosis/medicine/dose only inside free-text prose; "
              "no labelled lines for them."))

    values = {
        "patient_code": code(15), "admission_date": "2026-12-08",
        "discharge_date": "2026-12-11",
        "diagnosis": "Acute gastritis",
        "medicine": "Omeprazole", "dose_amount": 20, "dose_unit": "mg",
    }
    lines = [
        f"{label_for('patient_code', 'mixed')}: {values['patient_code']}",
        f"{label_for('admission_date', 'mixed')}: 2026-12-08",
        f"{label_for('discharge_date', 'mixed')}: 2026-12-11",
        "रुग्णाला पोटदुखी आणि जळजळ होत होती. तपासणीनंतर निदान Acute "
        "gastritis असे झाले. Discharge वेळी Omeprazole 20 mg रोज "
        "सकाळी घेण्यास सांगितले आहे, जेवण हलके ठेवावे.",
    ]
    docs.append(_doc(
        15, "discharge_summary", "mixed", "free_text_diagnosis",
        _fields("discharge_summary", values), lines,
        notes="Marathi/English code-mixed prose; diagnosis/medicine/"
              "dose embedded in sentences, not labelled lines."))

    assert len(docs) == 16
    assert Counter(d["ood_variant"] for d in docs) == {
        v: 2 for v in OOD_VARIANTS}
    return docs


# ----------------------------------------------------------------------
# Loader / scorer stub
# ----------------------------------------------------------------------

DEFAULT_OOD_PATH = (Path(__file__).resolve().parent.parent
                    / "data" / "ood_documents.jsonl")


def load_ood_documents(path: str | Path | None = None) -> list[dict]:
    """Load the generated OOD JSONL (default data/ood_documents.jsonl)."""
    path = Path(path) if path is not None else DEFAULT_OOD_PATH
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def verification_inputs(doc: dict) -> dict:
    """Leak-free view handed to extraction/verification.

    Deliberately excludes rendered_text, rendered_html, ground_truth
    and ood_notes. The real input is the rendered document IMAGE
    (rendering not done yet -- image_path stays None until the render
    step produces one); this stub exists so callers cannot
    accidentally feed the answer-bearing text to the verifier.
    """
    return {
        "doc_id": doc["doc_id"],
        "doc_type": doc["doc_type"],
        "language": doc["language"],
        "image_path": None,  # TODO: fill when OOD images are rendered
    }


def _predicted_value(prediction, field_name: str):
    """Accept {field: value} or {field: {"value": ..., ...}}."""
    if not isinstance(prediction, dict) or field_name not in prediction:
        return None, False
    raw = prediction[field_name]
    if isinstance(raw, dict) and "value" in raw:
        return raw["value"], True
    return raw, True


def _equal(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool) and not isinstance(b, bool):
        return float(a) == float(b)
    return a == b


def score_ood(docs: list[dict], predictions: dict) -> dict:
    """Score predictions on the OOD probe, reported separately.

    ``predictions`` maps doc_id -> {field_name: value} (or
    {field_name: {"value": value}}). A field counts correct only if
    the predicted value equals ground truth -- including predicting
    None/absent for a missing critical field; inventing a value there
    is counted in ``missing_critical_guessed`` (the silent-error case
    this probe exists to catch).

    The return value is namespaced under "ood" with
    ``headline_included: False``: callers must print it alongside, never
    averaged into, the main-set headline metrics.
    """
    def blank():
        return {"docs": 0, "fields": 0, "correct": 0,
                "critical_fields": 0, "critical_correct": 0,
                "missing_critical_guessed": 0}

    overall, by_variant = blank(), {v: blank() for v in OOD_VARIANTS}
    for doc in docs:
        bucket = by_variant.setdefault(doc["ood_variant"], blank())
        prediction = predictions.get(doc["doc_id"], {})
        for counter in (overall, bucket):
            counter["docs"] += 1
        for name, gt in doc["ground_truth"].items():
            value, present = _predicted_value(prediction, name)
            correct = _equal(value, gt["value"]) if present \
                else gt["value"] is None
            for counter in (overall, bucket):
                counter["fields"] += 1
                counter["correct"] += int(correct)
                if gt["critical"]:
                    counter["critical_fields"] += 1
                    counter["critical_correct"] += int(correct)
                    if gt["value"] is None and present \
                            and value is not None:
                        counter["missing_critical_guessed"] += 1

    def finish(counter: dict) -> dict:
        out = dict(counter)
        out["field_accuracy"] = (counter["correct"] / counter["fields"]
                                 if counter["fields"] else None)
        out["critical_accuracy"] = (
            counter["critical_correct"] / counter["critical_fields"]
            if counter["critical_fields"] else None)
        return out

    return {
        "headline_included": False,
        "note": "OOD probe only -- report separately from headline "
                "main-set metrics; do not tune on this set.",
        "ood": {
            "overall": finish(overall),
            "by_variant": {v: finish(c) for v, c in by_variant.items()},
        },
    }
