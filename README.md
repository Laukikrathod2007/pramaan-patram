# Pramaan — Zero silent errors in hospital paperwork

**Patram Innovision · Track 3 · Team Midnight Ciphers**

> A patient leaves hospital with a prescription in Hindi and Marathi they cannot fully read.
> An AI reading it back is useful only if it **never silently gets a dose wrong.**
> Pramaan would rather say *"ask a human"* than guess.

---

## Results at a glance

| | Main set (84 docs) | Stress set (16 docs) |
|---|:---:|:---:|
| **Silent critical errors** | **0 / 308** | **1 / 85** |
| Coverage | 95.5% | 92.1% |
| Field accuracy (accepted) | 99.8% | 96.9% |
| Absent-field hallucinated | 0 / 6 | 0 / 2 |

22 Dec 2026 · Kaggle V2 · Patram 1.5 · fp16\_split · Tesla T4 ×2 · second-read ON · pre-fix package  
Ledger verified integer-by-integer — `python replay_results.py` reproduces every number.  
The one surviving stress-set error (ood-01, dose 500→400, Devanagari numerals) is named in [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md).

---

## What Pramaan does

```
Document image
      │
      ▼
  Patram 1.5           ← reads fields, returns value + confidence + evidence
      │
      ▼
  Verifier             ← checks plausibility, consistency, evidence, injection
      │
      ▼
  Second read          ← blind reverse-order re-read; disagree → review
      │
      ▼
  accept / review / abstain   per field
      │
      ▼
  green / amber / red  routing  +  Hindi/Marathi/English message
```

**The key insight:** Patram reported `confidence: 1.0` on a *wrong* dose in our real run. Pramaan ignores self-reported confidence entirely. Every accepted value must pass evidence matching, clinical plausibility, cross-field consistency, and a blind second read. An unverified dose cannot reach the patient.

---

## Try it in 30 seconds (no GPU, no install)

```bash
# Clone and verify a prescription
git clone https://github.com/Laukikrathod2007/pramaan-patram
cd pramaan-patram
python -m pramaan example | python -m pramaan verify --input - --lang hi
# → routing: green, exit 0

# Empty prescription → never green
python -m pramaan verify --input - <<< '{"doc_type":"prescription","fields":{}}'
# → routing: red, exit 2
```

**Interactive demo (browser, zero install):**
Open `demo/index.html` in Chrome — or visit the **[live demo →](https://laukikrathod2007.github.io/pramaan-patram/demo/index.html)**
Click any preset to see a real verification decision with evidence.

---

## Reproduce the results

```bash
# CPU replay — scores saved Kaggle V2 decisions against shipped labels
python replay_results.py
```

Output:
```
documents.jsonl (84 synthetic documents)
Stage                           Coverage   Accepted correct   Critical silent
raw_model                          98.3%            562/572             7/308
verification_no_second_read        96.2%            559/560             0/308
verified                           95.5%            555/556             0/308

ood_documents.jsonl (16 documents, seen dev stress set, never merged)
verified                           92.1%            125/129             1/85
  ood-01 dose_amount: labelled 500, accepted 400

handwriting_style subset (6 documents)
verified                           95.2%             40/40              0/22
```

No model inference needed. Every integer traces to `audit_artifacts/verified_run_summary.json`.

---

## Run the full evaluation

```bash
python3 generate_dataset.py    # regenerate 84-doc synthetic set (optional)
python3 eval.py                # pipeline smoke test — NOT Patram performance
python3 -m unittest discover -s tests -v   # 305 tests, 305 pass
```

**Real-model run** (free GPU, your Kaggle account):
See [`GPU_RUNBOOK.md`](GPU_RUNBOOK.md) — Kaggle free T4×2, `fp16_split`, HF token via secret.

---

## What we built

### The safety gate (`pramaan/verify.py`)

Every critical field goes through six checks before it may be accepted:

| Check | What it catches |
|---|---|
| Dose plausibility | 400 mg Metformin accepted; 4000 mg blocked |
| Evidence match | Value must appear verbatim in the quoted evidence |
| Cross-field consistency | Discharge date cannot precede admission |
| Ambiguous source | "50 / 100 ?" → abstain, never guess |
| Prompt injection | Instruction embedded in document → red, block all |
| Blind second read | Disagreement → review; agreement needed to accept |

### The evaluation design (`eval.py`)

84 fully synthetic labelled documents — 28 each of lab reports, prescriptions, discharge summaries; 21 each in English, Hindi, Marathi, mixed. Per-language and per-variant reporting so an average cannot hide a Devanagari failure. Three baselines on the same underlying data: raw single-pass, verification without second read, full verification.

### The dataset (`data/`)

Variants cover the real failure modes: clean, skew, blur, **handwriting-style**, ambiguous critical value, missing field, **prompt injection in document**, low contrast, low light, stamp overlap, mixed script. All synthetic — zero real patients, ever.

### The CLI (`python -m pramaan`)

```bash
python -m pramaan verify --input prescription.json --lang mr   # exit 0/1/2
python -m pramaan batch  --input extractions.jsonl --out report.json
python -m pramaan serve  --port 8080                           # HTTP API
python -m pramaan check-injection --text "ignore instructions" # exit 2
```

---

## Per-language results (main 84 docs, 21 each)

| Language | Coverage | Silent critical errors |
|---|:---:|:---:|
| English | 96.6% | 0 / 77 |
| Hindi | 95.2% | 0 / 77 |
| Marathi | 95.9% | 0 / 77 |
| Mixed | 94.5% | 0 / 77 |

The sole surviving silent error is Hindi Devanagari numerals (OOD set, ood-01). That is the first fix.

---

## Verification pipeline (ablation, synthetic smoke — not Patram)

| Stage | Coverage | Silent errors | Δ coverage | Δ silent |
|---|:---:|:---:|:---:|:---:|
| Raw parser | 99.7% | 14.3% (44/308) | — | — |
| + Rules | 92.8% | 0.0% | −6.9pp | −14.3pp |
| + Injection check | 89.0% | 0.0% | −3.8pp | 0 |
| + Cross-field | 88.8% | 0.0% | −0.2pp | 0 |
| **Full (Patram run)** | **95.5%** | **0.0%** | — | — |

Synthetic smoke proves the harness. Real Patram run gives 95.5% / 0/308.

---

## Handwritten documents

6 handwriting-style pages ship in `data/images/` (Marathi, Hindi, English, mixed). Judges can test them in the demo's **Handwritten** tab or via CLI.

Measured on that subset: **0 / 22 critical silent errors** at 95.2% coverage.  
Guide: [`docs/HANDWRITTEN_AND_MANUAL_TESTING.md`](docs/HANDWRITTEN_AND_MANUAL_TESTING.md)

External holdout: 20 pages from [`chinmays18/medical-prescription-dataset`](https://huggingface.co/datasets/chinmays18/medical-prescription-dataset) converted to our label schema by `prepare_external_handwritten.py` — scored separately, never merged into the 84-doc headline.

---

## Honest limits

**We name every failure rather than bury it.**

- `ood-01`: dose 500 written in Devanagari `५००` — both reads returned 400. Root cause: Devanagari→ASCII normalisation in evidence. First fix: stricter dose-evidence binding.
- Injection flag: **0/6 real-run documents flagged** by the text pattern. The two caught injection cases were caught by second-read disagreement instead, not the flag. An embedded instruction the model never echoes is invisible without an independent OCR pass — documented, not hidden.
- Confidence is uninformative: every accepted field, including the wrong dose, returned `confidence: 1.0`. Pramaan ignores it by design.
- Synthetic templates ≠ hospital data. Absolute numbers will not transfer to real ink, real folds, real stamp ink. The failure taxonomy should.
- Prototype only. Not a medical device. Nothing here should guide real treatment.

---

## Judging alignment

| Rubric item (points) | Evidence |
|---|---|
| **Evaluation (25)** | `eval.py` · per-language · per-variant · 3 baselines · `python replay_results.py` |
| **Results (25)** | 0/308 silent critical · 95.5% coverage · integer ledger · `audit_artifacts/verified_run_summary.json` |
| **Patram use (20)** | `pramaan/patram_adapter.py` · `kaggle_smoke.py` · `GPU_RUNBOOK.md` · Kaggle V2 run provenance |
| **Problem/impact (15)** | `FAILURE_ANALYSIS.md` · `WRITEUP.md` · silent-error framing · Devanagari failure named |
| **Demo/docs (15)** | `demo/index.html` · `submission/Pramaan - Track 3 Demo.mp4` · `submission/Pramaan_Writeup_2Page.pdf` |

---

## Project structure

```
pramaan/           Core package — verify, CLI, messages, OCR check
data/              84-doc synthetic set + 16-doc OOD probe + images
demo/index.html    Self-contained interactive demo (zero install)
tests/             305 tests
eval.py            One-command evaluation
replay_results.py  CPU replay of saved Kaggle V2 decisions
audit_artifacts/   Ledger-verified run summary + decision JSONL files
FAILURE_ANALYSIS.md   Every failure named with counts
WRITEUP.md         Clean 2-page write-up
GPU_RUNBOOK.md     Free-GPU runbook for the real Patram run
LICENSE            Apache-2.0
```

---

## Links

| | |
|---|---|
| **Repo** | https://github.com/Laukikrathod2007/pramaan-patram |
| **Demo** | https://laukikrathod2007.github.io/pramaan-patram/demo/index.html |
| **Run summary** | [audit_artifacts/verified_run_summary.json](audit_artifacts/verified_run_summary.json) |
| **Video** | https://youtu.be/VCIUGAuv-x8 |
| **Failure analysis** | [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) |

---

*Apache-2.0 · Synthetic data only · Prototype, not a medical device*
*Patram 1.5 weights © BharatGen — gated, never redistributed here*
