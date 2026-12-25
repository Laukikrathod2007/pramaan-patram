# Criticality map — governance and honest limits

The headline silent-error rate counts only fields marked **critical**.
Who decided which fields are critical, and how much does that choice
move the headline? This file answers both, plainly.

## Governance: author-defined, not clinician-governed

- The map lives in `FIELD_SPECS` (`pramaan/generator.py`) and is
  mirrored into ground truth, the OOD set, verification routing and
  `ledger_check.py`'s row→critical mapping. One source, consistently
  applied — but that source is **the project author**.
- **No clinician, pharmacist or hospital reviewer has signed off on
  this map.** It is a prototype judgement for a hackathon entry, not
  a clinical risk classification. Do not present it as medically
  validated, and do not use it to triage real paperwork.
- Because the same author wrote the generator, the map and the
  scorer, the headline is partly a function of our own definitions.
  The union rate below bounds that: it is the number you get if
  *every* non-critical field were reclassified critical.

## The map

| Document | Critical | Non-critical |
|---|---|---|
| Prescription | medicine, dose_amount, dose_unit, frequency | patient_code, duration_days, prescription_date |
| Lab report | result_value, result_unit | patient_code, age_years, test_name, reference_range, sample_date |
| Discharge summary | admission_date, discharge_date, medicine, dose_amount, dose_unit | patient_code, diagnosis |

Extra medicine rows (`_2`/`_3`) inherit the primary row's criticality.

## Contestable choices (named, not hidden)

- **duration_days non-critical** — a wrong duration changes total
  exposure; a pharmacist could reasonably call it critical.
- **diagnosis non-critical** — a wrong diagnosis is clinically
  serious even if it does not change a dose today.
- **test_name / reference_range non-critical** — a wrong test name
  makes a correct result value misleading (the verifier does
  evidence-check test_name and hold unknown tests at review, but the
  silent-rate scope still excludes it).
- **age_years non-critical** — age drives dosing bands in real care.
- **admission/discharge dates critical** — arguably administrative;
  including them inflates the critical denominator with easier fields.
- **patient_code non-critical** — wrong-patient linkage is a real
  safety failure in deployment, excluded here because codes are
  synthetic.

## Sensitivity: A, B and the union (22 Dec Kaggle Version 2, pre-fix)

Sets are never merged; main and OOD are separate rows, always.

| Set | A critical silent | B non-critical wrong-accepted | A ∪ B union / scored |
|---|---|---|---|
| Main 84 | 0/308 (0.0%) | 1/274 (0.36%) | **1/582 (0.17%)** |
| OOD 16 (seen dev stress) | 1/85 (1.2%) | 3/55 (5.45%) | **4/140 (2.86%)** |

Per accepted field the union is 1/556 main, 4/129 OOD.
`ledger_check.py` recomputes all of these from rows and fails closed
if critical + non-critical denominators do not sum to scored, or if
the union does not equal the bucket counts. B items are named in
FAILURE_ANALYSIS.md §7.

Read the headline as: "0 observed silent errors among the 308 fields
we defined as critical; 1 wrong-accepted field among all 582 scored."
Any stronger reading is claiming governance we do not have.

## What would make this governed

1. Independent clinician/pharmacist review of the map, with
   disagreements recorded (not just a signature).
2. Pre-registering the map before a frozen evaluation run, so it
   cannot be tuned after seeing errors.
3. Reporting A, B and the union together in every venue (done here
   and in README) until (1) exists.
