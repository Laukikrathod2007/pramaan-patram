# Changelog — Pramaan

All notable changes to this project are logged here. This project was
built for Patram Innovision (BharatGen), Track 3: "Zero silent errors."
Public name: **Pramaan** (renamed from Pramaan on 22 Dec 2026;
internal package/paths still use `pramaan`).

> Honesty note on history: the local git history was initialized on
> 22 Dec 2026 from the already-built, stage-ready tree. Commits are a
> logical grouping of that existing work by subsystem — they are not
> backdated, and they do not claim the work was written in commit order
> on that day. Development itself happened 19–22 Dec 2026, before this
> repository existed.

## [Unreleased] — pre-submission, not yet published

### Added
- Verification-first extraction pipeline: every field is accepted, sent
  to review, or abstained on (`pramaan/verify.py`), with schema /
  plausibility checks, cross-field consistency, ambiguous-digit
  detection, and prompt-injection detection.
- Patram 1.5 adapter (`pramaan/patram_adapter.py`), headline load
  mode `fp16_split`, greedy decoding, tolerant JSON parser that abstains
  on malformed output, and one blind full-page second read per document
  (downgrade-only) in the real runner.
- Synthetic Hindi/Marathi hospital-document sets: main 84 documents
  (prescriptions, lab reports, discharge summaries) with rendered HTML,
  images and manifests, plus a separate 16-document OOD stress set
  (seen dev stress — never merged into the headline numbers).
- One-command evaluation and result analysis (`eval.py`,
  `analyze_results.py`) reporting coverage vs. silent-error rate, with
  absent-field hallucinations counted separately.
- Baselines, calibration and user-facing routing messages
  (green / amber / red).
- Offline demo (`demo/index.html`) with synthetic-data labelling —
  it is not live Patram inference.
- Test suite: 245/245 tests pass in the full local tree (22 Dec
  evening final QA, after 4 red-team loops).
- Failure analysis and GPU runbook (`FAILURE_ANALYSIS.md`,
  `GPU_RUNBOOK.md`).

### Results recorded so far (labelled, do not over-claim)
- 22 Dec 2026 Kaggle Version 2 run (T4 x2, `fp16_split`, second-read
  ON, **pre-fix package**): main 84 docs — 95.5% coverage, 99.8% field
  accuracy, **0/308 observed silent critical errors** (95% CI
  0–1.23%); separate OOD 16 docs — 92.1% coverage, 96.9% field
  accuracy, **1/85 silent** (ood-01 dose 500 read as 400, named in the
  failure analysis). Zero is the target, not a guarantee.
- Injection flagging was 0/6 in that run; the catches came from
  second-read disagreement. Stated honestly in README/failure analysis.
- Synthetic parser smoke (88.8% coverage, 0/308) is **not** Patram
  performance and is never reported as such.
- 21 Dec 2026 older-package run (97.6% / 4/308 main, 4/85 OOD) is
  superseded; kept only as before/after context.

### Known limitations
- Crop-and-recheck is not wired end-to-end (no crop generation), so it
  abstains rather than recovering fields. Do not claim recheck recovery.
- Injection detection sees only the model's raw response + per-field
  evidence; there is no independent OCR pass yet.
- `8bit` load mode is dead (failed in Kaggle smoke); `bf16` retained
  for validation only.
- Confidence was 1.0 on every accepted field in the recorded run, so
  calibration is uninformative and is not claimed.

### Not yet done at time of writing
- Public repo not published; repo name/account and LICENSE copyright
  holder still to confirm. `WRITEUP.md` is added only after the repo
  URL exists (its draft is local-only until then).
- Demo video, team-acceptance confirmation, and final submission are
  still pending (submit target 26 Dec 2026, deadline 28 Dec 2026
  11:59 PM IST).

### Red-team v7 (22 Dec 2026 evening, local)
- Added `ledger_check.py` integer-ledger audit; fixed field-accuracy
  definition wording (correct/accepted: 555/556 main, 125/129 OOD).
- Optional empty medicine rows no longer force red routing when
  declared optional; partial rows remain fail-closed.
- Injection pattern expansion + tests; measured 0/6 flag rate
  unchanged until re-run. Test suite 228 tests.

### Red-team loop 2 (22 Dec 2026 evening, local)
- Named silent-scope buckets + row→critical mapping in
  `ledger_check.py` (B non-critical wrong-accepted: main 1, OOD 3,
  named; headline remains bucket A only).
- Duplicate/gap optional medicine rows demote to review.
- `injection_detector_dump()` audit dump + wiring tests.
- Test suite 238 tests. Nothing published/submitted.

### Red-team loop 3 (22 Dec 2026 evening, local)
- Union headline: B denominators (main 1/274, OOD 3/55) and A ∪ B
  wrong-accepted per scored field (main 1/582, OOD 4/140) in
  `ledger_check.py`, README and CRITICALITY.md; sets never merged.
- `CRITICALITY.md`: map is author-defined, not clinician-governed;
  contestable fields named; union = reclassification sensitivity bound.
- Guard-bypass patterns (role-header imperatives, substitution
  orders, verification-bypass, accept-all) with benign clinical
  controls staying unflagged.
- Synthetic injection suite (`pramaan/injection_suite.py`):
  40/40 self-authored synthetic attacks flagged, 0/40 benign flagged.
  Labelled synthetic/regression only; real-run flag rate stays 0/6
  until a frozen re-run. Kaggle zips re-synced locally (gitignored).
- Test suite 245 tests. Nothing published/submitted/pushed.
