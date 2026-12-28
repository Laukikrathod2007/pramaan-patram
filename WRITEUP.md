# Pramaan — Verified reading of hospital paperwork

**Patram Innovision (BharatGen), Track 3: "Zero silent errors"** · Team Midnight Ciphers  
Repo: https://github.com/Laukikrathod2007/pramaan-patram

## 1. Problem

A Hindi- or Marathi-speaking patient leaves hospital with paperwork they cannot fully read: lab report, prescription, discharge summary — headings, values, and abbreviations in mixed languages/scripts. An AI reading it back helps only if it never *silently* misreads a critical field: 50 mg as 5 mg, a transposed lab value, an instruction hidden in the document followed as if a doctor wrote it. Wrong-but-confident is worse than "I can't read this; ask a human," because the patient cannot tell which fields to distrust.

So trustworthy extraction, not accuracy alone, is the product. Our headline metric is the **silent-error rate** — accepted-but-wrong critical fields over *all* critical fields, so abstaining cannot hide errors — reported against **coverage**, so refusing everything cannot look safe.

## 2. Approach: Patram reads, verification decides

**Patram 1.5 reads.** The model (`bharatgenai/Patram1.5-7B`, gated weights on hardware we control — never the Playground, whose uploads train the model) extracts structured fields under a prompt requiring exact copying, `null` rather than a guess for missing/ambiguous fields, and treating instruction-like document text as content, never a command. Greedy decoding; each field returns value, confidence, evidence.

**A deterministic layer decides what may be shown as fact**, routing fields to **accept / review / abstain** without trusting confidence alone: plausibility (dose/unit, dates, frequency, ranges); cross-field consistency (discharge not before admission); ambiguous-source detection (evidence that could be 50 or 100 cannot be accepted, however clean the parse); injection defence (a flagged document goes red; critical fields are not silently accepted).

Two limits are built in, not hidden. Injection/ambiguity detection sees only Patram's raw response plus evidence strings, with English-pattern matching, so an instruction the model neither echoes nor evidences is invisible without an independent OCR pass. Crop-and-recheck is not wired; instead the design does one blind full-page second read per document (reversed field order, first values never shown) and downgrades accepted criticals that disagree, abstain, or carry injection text. Same model and page: risk reduction, not proof. Documents roll up to **green / amber / red**, with an English/Hindi/Marathi message naming who to ask.

## 3. Evaluation design

`generate_dataset.py` builds **84 fully synthetic labelled documents** — 28 each lab reports, prescriptions, discharge summaries; 21 each English, Hindi, Marathi, mixed — with per-field ground truth. No real persons or records, ever. Variants: clean (18), plus 6 each of skew, blur, handwriting-style, ambiguous critical value, missing field, prompt injection, low contrast, low light, stamp overlap, mixed script, mixed-script medicine. Synthetic is deliberate: exact ground truth where silent errors hide, and judges can re-run it.

`python3 eval.py` reports coverage, abstention, accuracy among accepted, and silent-error rate **per language and per variant**. Baselines: raw single-pass, rules-only, full verification. A **separate OOD probe** (16 synthetic documents, seen dev stress set, never merged into headline numbers) tests unseen shapes: Devanagari numerals, DD/MM/YYYY dates, brand-name medicines, two medicines per prescription, Tab./BD/HS abbreviations, multi-row tables, missing critical field, free-text diagnosis.

No single public benchmark measures Hindi/Marathi/English hospital extraction with abstention. Closest anchors cited: Patram-Bench (ICDAR 2026, HF release pending), RxScribe Bench (arXiv:2609.13280; Indian handwritten prescriptions, severity axes), Rosheta (arXiv:2612.11437; pharmacist-verified prescriptions, cited for motivation — real clinical data, not ingested). No benchmark result is claimed that was not run.

## 4. Results

> Pramaan targets zero silent errors by refusing to guess: on 84 Hindi/Marathi hospital documents it accepted 95.5% of fields with 0 observed silent critical errors (0/308); on a separate 16-document stress set, 92.1% coverage with 1/85 silent — a dose it should have flagged, named in §5. Zero is the target, not a guarantee.

| Run (22 Dec 2026, Kaggle V2, second-read ON, pre-fix package) | Set | Coverage | Abstain/review | Field accuracy | Silent critical errors | Absent-field hallucinated |
|---|---|---:|---:|---:|---:|---:|
| Headline | Main 84 docs | **95.5%** | 4.5% | **99.8%** | **0/308 (0.0%, 95% CI 0–1.23%)** | 0/6 |
| Separate stress (seen dev, never merged) | OOD 16 docs | **92.1%** | 7.9% | **96.9%** | **1/85 (1.2%, 95% CI 0.21–6.37%)** | 0/2 |
| Superseded older package (21 Dec) | Main 84 / OOD 16 | 97.6% / 98.6% | 2.4% / 1.4% | 98.8% / 94.9% | 4/308 (1.3%) / 4/85 (4.7%) | — |
| Synthetic parser smoke (not Patram) | Main 84 text | 88.8% | 11.2% | — | 0/308 (raw 44/308, 14.3%) | 0/6 |

Coverage = accepted/scored fields. Silent-error rate = accepted-but-wrong critical fields / **all** critical fields (308 main, 85 OOD) — abstaining cannot hide errors. Integer ledger verified by `ledger_check.py`; accept+review+abstain = scored exactly. Zero observed in 308 is not a zero rate.

Real-run rungs (same rows, 22 Dec): raw 98.3% / 7/308 silent; verification no second read 96.2% / 0/308; full 95.5% / 0/308. OOD: raw 100% / 8/85; verification 92.1% / 1/85. Second read bought no OOD silent-error reduction. Per language (main, 21 docs each, 0/77 silent each): English 96.6% · Hindi 95.2% · Marathi 95.9% · Mixed 94.5%. Devanagari-numeral doses are the measured weakness (sole OOD silent error: ood-01 dose 500→400, both reads agreed on 400). Injection flag: 0/6 on model-output+evidence basis; both injection catches came from blind second-read disagreement, not the flag — honest failure of that layer. Confidence: uninformative — every accepted field, including the wrong OOD dose, carried confidence 1.0.

**Pipeline smoke (deterministic parsers, not Patram):**

| Ablation rung | Coverage | Silent errors | Δ coverage | Δ silent |
|---|---|---|---|---|
| Raw | 99.7% | 14.3% (44/308) | — | — |
| + rules | 92.8% | 0.0% (0/308) | −6.9pp | −14.3pp |
| + injection demotion | 89.0% | 0.0% | −3.8pp | 0.0pp |
| + cross-field | 88.8% | 0.0% | −0.2pp | 0.0pp |

## 5. Failure analysis

**No silent critical error on main (0/308). One on OOD (1/85): ood-01 dose_amount, truth 500, accepted 400** — both reads agreed, Devanagari numeral in source. Non-critical silent: discharge_summary-12 diagnosis spacing. Correctly sent to review (not silent): prescription-12 dose 400→4, prescription-26 dose 10→1. Injection: flag missed all 6; second-read disagreement caught 2 planted values, demoting genuine field to review (amber), not silent acceptance.

First fix: stricter dose-evidence binding so an accepted dose must match its evidence digits and both reads, targeting ood-01.

## 6. Honest limits

Synthetic templates are not hospital data: real handwriting, stamp ink, folds, and glare are absent, so absolute numbers will not transfer — the taxonomy and design should. Injection detection is English-pattern matching over model output/evidence only. Crop-and-recheck needs crop coordinates not yet generated. The blind second read only downgrades, never recovers. Eighty-four plus 16 documents are stress sets, not clinical validation; any silent-error rate is a lower bound on real risk. Rules encode plausibility, not medical knowledge. Hindi/Marathi messages need native-speaker review. Prototype, not a medical device; nothing here should guide treatment.

## Reproduce

```bash
python3 generate_dataset.py && python3 eval.py    # synthetic smoke — not Patram
python3 replay_results.py                          # CPU replay of saved V2 decisions
python3 -m unittest discover -s tests -v           # 305 tests
```

Real run: Kaggle notebook `laukikrathod/patram-full-run`, Version 2, 22 Dec 2026, GPU Tesla T4 x2, `fp16_split`, second-read ON. Results in `audit_artifacts/`; re-analyze with `python3 replay_results.py`.
