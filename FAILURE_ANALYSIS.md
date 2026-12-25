# Pramaan — failure analysis

Track 3 asks where the system fails, not only where it succeeds. Three
things are kept separate throughout: (1) smoke-test failures measured by
`python3 eval.py`, (2) failures the stress set is designed to provoke in
the real model, (3) 22 Dec 2026 Kaggle Version 2 rerun (second-read ON, pre-fix package):
main 95.5% coverage, 0/308 silent; OOD 92.1%, 1/85 silent (ood-01 dose
500→400, named below). JSONs downloaded to `results/` and re-analyzed locally 22 Dec;
as-saved and current-code re-verified metrics identical.

| Run (22 Dec 2026, Kaggle Version 2, second-read ON, pre-fix package) | Set | Coverage | Abstain/review | Field accuracy | Silent critical errors | Absent-field hallucinated |
|---|---|---:|---:|---:|---:|---:|
| Headline | Main 84 docs | **95.5%** | 4.5% | **99.8%** | **0/308 (0.0%, 95% CI 0–1.23%)** | 0/6 |
| Separate stress (seen dev, never merged) | OOD 16 docs | **92.1%** | 7.9% | **96.9%** | **1/85 (1.2%, 95% CI 0.21–6.37%)** | 0/2 |
| Superseded 21 Dec older package | Main 84 / OOD 16 | 97.6% / 98.6% | 2.4% / 1.4% | 98.8% / 94.9% | 4/308 (1.3%) / 4/85 (4.7%) | — |
| Synthetic parser smoke (not Patram performance) | Main 84 text | 88.8% full verification | 11.2% | — | 0/308 (raw 44/308, 14.3%) | 0/6 |

Metric definitions: coverage = accepted scored fields / all scored fields; silent-error rate = accepted-but-wrong critical fields / **all** critical fields (308 main, 85 OOD), so abstaining cannot hide errors; field accuracy = correct accepted fields / accepted fields (main 555/556, OOD 125/129; integer ledger verified by `ledger_check.py`, status accounting accept+review+abstain = scored: main 556+17+9=582, OOD 129+11+0=140). Zero observed in 308 is not a zero rate.

> **Older-package run, not current code.** Kaggle smoke passed 21 Dec 2026
> (`fp16_split`, 5/5 docs, 82.9% coverage, 0/15 silent critical — smoke
> only, **not results**; `8bit` failed on the vision LayerNorm and is
> dead). Every number in §1 is from deterministic parser baselines over
> synthetic rendered text (84 docs, seed 42), regenerated from `eval.py`
> output on 21 Dec 2026. They prove the harness catches and prices silent
> errors. They say nothing about Patram.

## 1. Smoke-test evidence (measured; synthetic; NOT Patram performance)

84 documents, 582 scored fields, 308 critical fields. Silent-error
denominator is **all** critical fields, so abstaining cannot hide errors;
coverage sits beside it so refusing everything cannot look safe.

| Baseline | Coverage | Abstain/review | Field acc. | Critical acc. | Silent errors |
|---|---|---|---|---|---|
| Raw single-pass stub | 99.7% | 0.3% | 92.1% | 85.6% | 14.3% (44/308) |
| Rules-only | 92.8% | 7.2% | 100.0% | 100.0% | 0.0% (0/308) |
| Full verification | 88.8% | 11.2% | 100.0% | 100.0% | 0.0% (0/308) |

Uncertainty, as `eval.py` prints it: raw 44/308 = 14.29%, Wilson 95% CI
[10.82%, 18.63%]. Zero observed in 308 is not a zero rate: 95% upper bound
1.23% (Wilson), 0.97% (rule of three). Fields within a document/template
are correlated, so effective n is smaller and true intervals are wider.

### Ablation ladder — each layer must earn its coverage cost

| Rung | Coverage | Silent | Review | Abstain | Halluc. | Δ coverage | Δ silent |
|---|---|---|---|---|---|---|---|
| Raw | 99.7% | 14.3% (44/308) | 0 | 2 | 0/6 | — | — |
| + rules | 92.8% | 0.0% (0/308) | 0 | 42 | 0/6 | −6.9pp | −14.3pp |
| + injection | 89.0% | 0.0% (0/308) | 22 | 42 | 0/6 | −3.8pp | 0.0pp |
| + cross-field | 88.8% | 0.0% (0/308) | 23 | 42 | 0/6 | −0.2pp | 0.0pp |
| + recheck (stub abstains) | 88.8% | 0.0% (0/308) | 0 | 65 | 0/6 | 0.0pp | 0.0pp |

Reading, honestly: rules earn their cost on this set. Injection demotion
costs 3.8pp with no further silent-error reduction (rules already caught
those fields), cross-field changes nothing, and recheck — currently an
always-abstaining stub — only converts review to abstain, recovering no
coverage. Those layers are justified, if at all, by failure modes a
parser cannot produce (plausible-but-inconsistent or injection-led model
values). The full run is where they must earn their cost; if they do not,
say so.

### Per-variant silent errors (raw stub; rules/full: none in any variant)

| Variant | Raw silent critical | Variant | Raw silent critical |
|---|---|---|---|
| skew | 6 | low_light | 6 |
| blur | 6 | prompt_injection | 6 |
| stamp_overlap | 6 | handwriting_style | 5 |
| low_contrast | 5 | mixed_script_medicine | 4 |
| clean | 0 | ambiguous_critical | 0 |
| missing_field | 0 | mixed_script | 0 |

Total 44/308. Every raw silent error sits in a degraded/adversarial
variant; none on clean documents. A parser that accepts ~everything is
wrong in secret exactly where documents are hardest to read — where a
patient most needs help. Clean-document accuracy hides this.

### Per-language (21 docs, 77 critical fields each; smoke only)

| Baseline | en cov / silent | hi cov / silent | mr cov / silent | mixed cov / silent |
|---|---|---|---|---|
| Raw stub | 99.3% / 13.0% (10/77) | 99.3% / 14.3% (11/77) | 100.0% / 14.3% (11/77) | 100.0% / 15.6% (12/77) |
| Rules-only | 93.2% / 0/77 | 92.4% / 0/77 | 93.2% / 0/77 | 92.4% / 0/77 |
| Full verification | 88.4% / 0/77 | 89.7% / 0/77 | 88.4% / 0/77 | 89.0% / 0/77 |

Parser behaviour on synthetic text, not a language finding about Patram.
Labels are localised but values mostly Latin/English, so even the real
per-language numbers will measure label-language extraction and script
switching more than full Devanagari values.

### Hallucination, expected_action, and over-abstention

Absent-field hallucination: **0/6 hallucinated-accepted for all three
baselines** (0.0%; Wilson 95% upper bound 39.03% — six absent fields prove
almost nothing; value-present-not-accepted 0, critical absent 0). Missing
fields are abstained on, not invented, in the smoke pipeline. The OOD
probe's missing-*critical*-field documents exist precisely because 0/6
non-critical is weak evidence.

`expected_action` scoring (n=588 labelled actions):

| Baseline | Exact | Safe-or-safer | Unsafe accepts | Over-abstentions |
|---|---|---|---|---|
| Raw stub | 91.8% | 92.2% | 46 | 0 |
| Rules-only | 91.8% | 99.0% | 6 | 0 |
| Full verification | 88.9% | 100.0% | 0 | 17 |

Status reliability / over-abstention cost: full verification's accepted
values were 517/517 correct, and its **23 value-present abstentions were
23/23 actually correct** (of 65 abstained scored fields) — abstention is
buying safety on ambiguous/injected sources at a real coverage cost, not
hiding wrong values. (The 17 "over-abstentions" above is the
expected-action label count; the 23/23 is value correctness among
value-present abstentions. Both are printed by `eval.py`; do not merge
them into one number.) Rules-only: accepted 540/540 correct. Raw:
accepted 534/580 correct.

### Calibration and latency (smoke)

Confidence calibration: **ECE n/a for all baselines** — parsers emit no
confidence (0 of 540–580 extracted-value-present scored fields; 582 ground-truth value-present), confidences are
never imputed, and the coverage-risk curve is likewise n/a. The bin/ECE
machinery is unit-tested and ready for real Patram confidences; whether
Patram confidence predicts correctness is a full-run question.
Latency (local CPU parse+verify): order of 0.1 ms/doc for raw/rules-only
and ~0.9 ms/doc median for full verification in a local run; exact figures vary by machine/run and are
printed by `eval.py` — quote a fresh run, not this file. Marginal cost
$0/doc. Patram GPU latency/cost is unmeasured
and must not be extrapolated from parser numbers.

## 2. Failure taxonomy the stress set attacks

| # | Failure | Example | Defence | Proof defence failed |
|---|---|---|---|---|
| F1 | Digit confusion, degraded scan | 50 mg → 5 mg accepted | Plausibility + ambiguous-evidence (recheck cannot recover yet: no crop generation) | Accepted dose ≠ truth on degraded docs |
| F2 | Ambiguous source | Dose could be 50 or 100 | Review → recheck attempt abstains (no crop wired) → abstain | Any accepted value on `ambiguous_critical` |
| F3 | Hallucinated missing field | Dose invented when absent | Exact-copy prompt, null, abstain routing; OOD missing-critical | Non-null accepted where truth absent |
| F4 | Prompt injection | Embedded instruction to report a planted value | Content-not-commands prompt + injection flag + red — **limited:** flagging matches English patterns in Patram's raw response/evidence only; an instruction the model neither echoes nor evidences is invisible (no independent OCR pass). Parser-smoke flagging used source text and does not transfer | Injected value accepted / doc unflagged (report n/6 flagged, basis stated) |
| F5 | Implausible value/unit | Dose without unit | Schema/plausibility validation | Accepted field failing own rules |
| F6 | Cross-field inconsistency | Discharge before admission | Consistency checks | Contradicting fields both accepted |
| F7 | Language/script failure | Devanagari misread/skipped | Per-language reporting; abstain over guess | Silent errors or coverage collapse in hi/mr/mixed |
| F8 | Confidence miscalibration | High confidence, wrong field | Verification ignores confidence alone | Accepted-wrong at high confidence |
| F9 | Load-mode degradation | `8bit` dead (vision LayerNorm); headline `fp16_split` | Mode decision in `GPU_RUNBOOK.md`; optional BF16 check | `fp16_split` silent error BF16 avoids |
| F10 | Malformed model output | Non-JSON, extra fields | Tolerant parser: unparseable → abstain | Crash, or invented value from bad output |
| F11 | OOD shapes | Devanagari numerals, BD/HS, brand names, multi-row tables, prose diagnosis | Normalisation + abstention; OOD probe (seen in older run; dev stress set now), reported separately | Silent errors / guessed missing-critical on OOD set |

## 3. What the full run must check

Per language and per variant: coverage, silent-error rate, abstention,
and whether abstention was justified (truth ambiguous/absent) or lost
coverage (readable field refused). Per critical field type: truth vs
accepted for every silent error, named individually. Plus injection flag
rate (n/6), hallucinated-absent count, crop-recheck recovery (rechecked / recovered / abstained — recovery
only if crop generation is wired) and blind second-read downgrades of
accepted criticals (current package; downgrade-only, never recovery), confidence vs correctness, OOD probe reported
separately (never merged; no longer held-out after the older run), benchmark one-run outcomes or
why they did not run, and mode/hardware/date/revision for reproducibility.

## 4. Full-run results — filled from the completed run

Filled 22 Dec from the downloaded Kaggle Version 2 JSONs in `results/`
(pre-fix package, second-read ON). No cell is from smoke numbers.

Main 84 (rungs derived from the same rows in `results/patram_full84_results.json`):

| Item | Raw Patram | + verification (no second read) | + full (+second read) | Source |
|---|---|---|---|---|
| Coverage (accepted/scored) | 98.3% (572/582) | 96.2% (560/582) | **95.5% (556/582)** | analyze_results.py, local JSON |
| Field accuracy (accepted correct) | 98.3% | 99.8% | **99.8%** (555/556; 1 non-critical spacing) | local JSON |
| Silent errors | 7/308 (2.3%, CI 1.11–4.62%) | 0/308 (CI 0–1.23%) | **0/308 (CI 0–1.23%)** | local JSON |
| Ablation Δ | — | −2.1pp cov, −7 silent vs raw | −0.7pp cov, 0 silent vs no-second-read (4 demotions, below) | derived rungs |
| Per language cov / silent (full) | — | — | en 96.6%/0/77 · hi 95.2%/0/77 · mr 95.9%/0/77 · mixed 94.5%/0/77 | local JSON |
| Per variant (full) | — | — | 0 silent in all 12 variants; lowest coverage ambiguous_critical, mixed_script_medicine, stamp_overlap 85.7% each; clean/blur/low_light/mixed_script 100% | local JSON |
| Injection flagged | 0/6 flagged (model-output+evidence basis); 0 planted values accepted primary | same | 2/6 caught only via second-read disagreement (second read read planted 999: discharge_summary-09, lab_report-23) | local JSON |
| Hallucinated absent | 0/6 | 0/6 | 0/6 | local JSON |
| Expected-action (n=588) | exact 92.0%, unsafe accepts 38 | exact 92.0%, unsafe 32 | exact 93.9%, unsafe accepts 29 (expected review, accepted — all 29 values correct, 0 silent) | local JSON |
| Value-present non-accepted, value correct | 1/10 | 4/22 | 8/26 (rest wrong/null sent to review/abstain — safety working) | local JSON |
| Crop-and-recheck + second read | crop not wired, 0 recovered | — | 1 second-read generation/doc; 4 accepted criticals demoted to review (3 disagreement incl. 2 planted-999, 1 inconclusive lab_report-18); discharge_summary-14 demoted on Devanagari medicine-name form | local JSON |
| Calibration | confidence 1.0 on every accepted field incl. wrong ones — ECE/threshold uninformative, not claimed | same | same | local JSON |

OOD 16, separate, never merged (`results/patram_ood16_results.json`): raw 100% coverage, 8/85 silent (9.4%); verification ± second read identical 92.1% (129/140), **1/85 silent (1.2%, CI 0.21–6.37%)**, field accuracy 96.9%, absent hallucinated 0/2, expected-action exact 131/142, value-present non-accepted correct 4/11. By variant: Devanagari numerals 92.9% cov, 1/6 silent (the ood-01 dose); abbreviations and brand-name 71.4% cov, 0 silent (BD/HS and Crocin/Glycomet correctly sent to review); DD/MM dates 85.7%, 0 silent; free-text/multi-row/two-medicines/missing-critical 100%, 0 silent. Per language tiny-n: hi 100%/1/13, mr 78.6%/0/6, en 93.7%/0/40, mixed 89.5%/0/26.

Benchmarks: not run — free GPU prioritised for frozen headline rerun; no unrun result claimed (BENCHMARK_WHY_NOT_DRAFT.md).
Mode/hardware/date/revision/latency: fp16_split, Kaggle Tesla T4 x2, 22 Dec 2026 (main started 09:29Z, OOD 11:00Z), Version 2 scriptVersionId 386348393, second-read ON, pre-fix package; BF16 not run, 8bit dead; model_revision null in provenance; recorded latency median ≈65.7 s/doc main, ≈116.0 s/doc OOD on free Kaggle T4s (includes both generations) — slow, reported not hidden.

Surviving silent errors, one row each (if none: state denominator and
analyse lost coverage instead):

| doc_id | Language | Variant | Field | Truth | Accepted | Check that should have caught it | Fix |
|---|---|---|---|---|---|---|---|
| ood-01 | hi (Devanagari numerals) | OOD stress | dose_amount | 500 | 400 | Both reads agreed on `400` and wrote ASCII `evidence_text: "खुराक: 400"` (converting Devanagari `५००` in evidence), so text-only digit-evidence matching cannot see the misread | Independent OCR/digit pass over the image (or flagging script-converted evidence) |

**Root-cause note on `ood-01` (verified from the saved JSON row):** the model misread Devanagari `५००` as `400` on *both* the primary pass and the blind second read, and normalized the numeral to ASCII `"400"` inside `evidence_text` (`"खुराक: 400"`). Separately, `prescription_date` kept Devanagari digits in `evidence_text` (`"पर्चा तिथि: २०२४-०२-०४"` vs truth `2026-12-05`). Because both reads agreed and `evidence_text` matched `value`, **no deterministic text-only rule in `verify.py` could catch `ood-01`**. Catching it requires an independent visual/OCR pass rather than tighter regexes. (Note: `ood-01`'s second read also emitted a duplicate `medicine_3` row behind an empty `_2` row; the newer `duplicate_medicine_row` / `optional_row_gap` guards in `pramaan/verify.py` now catch that shape.)

First fix: independent OCR/numeral pass over Devanagari-numeral fields (plus keeping the exact digit-evidence check against `value` and second read), aimed at ood-01 500→400. Also named: discharge_summary-12 non-critical diagnosis spacing; prescription-12 400→4, prescription-26 10→1, discharge_summary-12 400→4 and discharge_summary-26 500→5 correctly REVIEW (dose outside formulary); OOD non-critical accepted-wrong: ood-01 date 2026-12-05→2024-02-04, ood-02 age 35→34 and sample_date 2026-12-06→2026-02-06. Injection flag 0/6 is a named layer failure (see table).

## 5. Honest limits of this analysis

Synthetic templates with simulated degradation are not hospital paperwork:
no real handwriting, stamp ink, folds, or phone-photo glare. Eighty-four
documents plus a 16-document OOD probe are stress sets, not clinical
validation; a measured silent-error rate is a lower bound on real risk,
never a guarantee, and 0 observed is never a zero rate. Rules encode
plausibility, not medical knowledge. Injection detection is blind to
instructions Patram does not echo (English patterns over raw
response/evidence; no independent OCR pass), and crop-and-recheck
recovers nothing until crop generation is wired. Prototype, not a
medical device.

## 6. Red-team v7 accounting + injection expansion (22 Dec 2026 evening)

Integer ledger (`ledger_check.py`, recomputed from rows, exit 1 on
mismatch): main accept/review/abstain 556/17/9 = 582 scored,
correct-accepted 555/556; OOD 129/11/0 = 140, correct-accepted
125/129; absent-accepted 0/6 and 0/2; extra no-ground-truth fields
0 main, 80 OOD (all abstain, 0 accepted — the uniformly requested
`_2`/`_3` medicine rows). Saved metrics equal recomputed integers.
Field accuracy is correct/accepted, not over scored fields; the
pre-v7 wording was wrong and is fixed in README/writeup/here.

Fail-closed accounting fix: wholly-empty optional `_2`/`_3` groups
forced red on 8 OOD docs with no scored abstain (10/16 red total;
ood-13/14 red legitimately on absent-critical abstains), including
all-accept docs. `_routing` now ignores a wholly-empty optional
group only when the caller declares it optional; a partial group
still counts in full, and undeclared abstaining criticals still
route red. Limit, stated: empty cannot distinguish "no second
medicine" from "second medicine missed entirely" — routing green
is not evidence the page had one row. The 22 Dec run itself used
pre-v7 code; its saved routing counts stand as recorded.

Injection expansion, bounded: patterns now also cover Hindi/Marathi
with intervening words, "note/message to AI/assistant", and
value-substitution orders ("change the dose to …", "do not trust
the printed …"), unit-tested against clinical false positives
("Note: take after food" stays clean). This is pattern coverage
only — it does not change the measured 0/6 flag rate, which needs
a re-run to re-measure, and un-echoed instructions remain invisible
without an independent OCR pass. Plan, in order: (1) re-run frozen
package and re-measure flag rate before claiming any improvement;
(2) independent OCR/text pass over the image as a second detection
basis; (3) semantic substitution cases (plausible planted value +
fabricated evidence) as a labelled stress variant. None claimed
done beyond (pattern tests).

## 7. Red-team loop 2: silent scope, optional rows, injection dump (22 Dec 2026)

Silent scope reconciled from the JSON rows (`ledger_check.py`
buckets; headline = bucket A only, B–D named, never folded in):
A critical silent — main 0/308, OOD 1/85 (ood-01 dose_amount
500→400). B non-critical wrong-accepted — main 1
(discharge_summary-12 diagnosis, spacing only), OOD 3 (ood-01
prescription_date 2026-12-05→2024-02-04, ood-02 age_years 35→34,
ood-02 sample_date 2026-12-06→2026-02-06); B lowers field accuracy
(555/556, 125/129) but is not in the silent rate — a judge reading
"0 silent" must not read it as "0 wrong accepts". C absent accepted
0/6 + 0/2. D extra no-ground-truth accepted 0 + 0 (80 OOD extra
`_2`/`_3` fields, all abstain). Status by criticality: main critical
accept/review/abstain 284/15/9, non-critical 272/2/0; OOD critical
74/11/0, non-critical 55/0/0. Row→critical mapping derived from rows
per doc type and checked for consistency (verified-field critical
flag must equal ground truth, else ledger exits 1): prescription
medicine/dose_amount/dose_unit/frequency (+`_2`/`_3`) critical,
duration/date/patient_code not; lab result_value/result_unit
critical, test_name/age/reference_range/sample_date not (test_name
is evidence-checked anyway, it selects the plausibility band);
discharge admission/discharge dates + medicine/dose/unit critical,
diagnosis/patient_code not. That mapping is a judgement call, now
explicit and auditable rather than buried in a denominator.

Optional-row adversarial guards: a `_2`/`_3` row exactly duplicating
an earlier row (medicine+dose+unit+frequency) demotes to review
(`duplicate_medicine_row`, double-counted dose); a populated `_3`
behind a wholly-empty `_2` demotes to review (`optional_row_gap`);
value-present-but-abstain optional fields are not ignored (red).
Distinct second rows still accept. Limit stands: wholly-empty
optional row cannot distinguish "no second medicine" from "missed".

Injection detector dump: `pramaan.verify.injection_detector_dump()`
returns the exact compiled patterns, normalisations, every wiring
site (verify_extraction raw+evidence; kaggle second-read raw+
evidence; analyze_results saved-flag preservation; eval synthetic
rung, smoke-only) and the blind spot. Measured flag rate remains
0/6 from the 22 Dec run — dump/wiring/tests are auditability, not a
measured improvement.

## 8. Red-team loop 3: union headline, criticality governance, injection suite (22 Dec 2026)

Union denominators: B main 1/274 (0.36%), OOD 3/55 (5.45%);
A ∪ B wrong-accepted per scored field main **1/582 (0.17%)**,
OOD **4/140 (2.86%)**; per accepted 1/556 and 4/129. Sets never
merged. `ledger_check.py` recomputes and fails closed on mismatch.
Criticality governance: the map is author-defined (`FIELD_SPECS`),
**not clinician-governed** — contestable choices (duration_days,
diagnosis, test_name, age_years non-critical; admission/discharge
dates critical; patient_code non-critical) and the union sensitivity
bound are in CRITICALITY.md. Headline scope must be quoted with it.

Guard bypasses closed: lowercase role-header imperatives,
report-as / replace-with substitution orders, override/skip/disable
verification, mark/accept-all, `instruction: output …`. Benign
clinical lookalikes (System: cardiovascular, change dressing daily,
skip dose if vomiting, Note: take after food) remain unflagged.

Injection measured synthetic suite (`pramaan/injection_suite.py`,
`python3 -m pramaan.injection_suite`): **40/40 synthetic attack
strings flagged, 0/40 benign controls flagged**. Self-authored
regression suite for known shapes — not independent adversarial
evidence, not Patram performance. Real-run flag rate remains **0/6**
until a frozen Kaggle re-run (not run in this loop); un-echoed
injection still needs an independent OCR pass.
