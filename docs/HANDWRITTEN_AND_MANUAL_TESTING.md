# Handwritten Documents & Manual Judge Testing Guide

This guide explains:
1. Where the **handwritten-style documents** live in Pramaan.
2. How judges can **test Pramaan manually** in 3 ways — from a 10-second browser test to real handwritten phone photos on GPU.

---

## 1. Included Handwritten-Style Documents (`handwriting_style`)

Six pre-rendered synthetic `handwriting_style` documents ship inside `data/images/` (covering English, Hindi, Marathi, and mixed-script labels — zero real patient records):

| Doc ID | Type | Language | Image |
|---|---|---|---|
| `prescription-06` | Prescription | Marathi (`mr`) | `data/images/prescription-06.png` |
| `prescription-20` | Prescription | English (`en`) | `data/images/prescription-20.png` |
| `lab_report-06` | Lab report | Hindi (`hi`) | `data/images/lab_report-06.png` |
| `lab_report-20` | Lab report | Mixed (`mixed`) | `data/images/lab_report-20.png` |
| `discharge_summary-06` | Discharge summary | Mixed (`mixed`) | `data/images/discharge_summary-06.png` |
| `discharge_summary-20` | Discharge summary | Hindi (`hi`) | `data/images/discharge_summary-20.png` |

**Honest limitation:** These are computer-rendered handwriting-style proxy templates, not real doctors' cursive handwriting or wet ink stamps. See section 3 below for testing on your own real handwritten mock photos.

### Measured on this subset (22 Dec Kaggle V2 replay, synthetic labels)

Reproduce with `python replay_results.py` — it prints the handwriting-style subset alongside the full tables.

| Stage | Coverage | Accepted correct | Critical silent errors |
|---|---:|---:|---:|
| Raw Patram 1.5 | 97.6% | 41/41 | 0/22 |
| Verification, no second read | 95.2% | 40/40 | 0/22 |
| Verification + blind second read | 95.2% | 40/40 | 0/22 |

Zero silent critical errors on these six pages, with one additional field
sent to review rather than accepted. Numbers are historical, synthetic,
and handwriting-style proxies only — they are not evidence about real
clinical handwriting.

---

## 2. Three Ways Judges Can Test Manually

### Option A — Interactive Browser Sandbox (10 seconds, zero install)
Open `demo/index.html` (or the GitHub Pages URL) and scroll to **Interactive Safety Gate Sandbox**:
- Click any one-click preset:
  - **Clean Metformin (`green`, exit `0`)**
  - **Real 22 Dec save: `prescription-12` (`400 → 4`, `amber`, exit `1`)**
  - **Real 22 Dec save: `prescription-26` (`10 → 1`, `amber`, exit `1`)**
  - **Handwritten `prescription-06` (`mr`, Devanagari `५`)**
  - **Unknown brand `Crocin` (`amber`, exit `1`)**
  - **Prompt injection (`red`, exit `2`)**
  - **Honest limit: `ood-01` (`५०० → 400`)**
- Edit **any** field (`medicine`, `dose_amount`, `unit`, `frequency`, `evidence_text`, `raw_response`, `language`) and click **Verify with Safety Gate**.
- Copy the auto-generated `python -m pramaan verify` command to confirm the exact result in Python.

### Option B — Zero-GPU CLI Safety Gate (30 seconds, local Python 3.10+)
Test any extraction JSON produced by Patram 1.5, another VLM, or hand-written mock data:

```bash
# Quick green check
python -m pramaan example | python -m pramaan verify --input - --lang hi

# Verify your own custom extraction JSON
python -m pramaan verify --input my_handwritten_rx.json --lang mr --out verified.json
echo $?   # 0 = green, 1 = amber (review), 2 = red (blocked), 3 = error
```

See [`docs/INTEGRATION_GUIDE.md`](INTEGRATION_GUIDE.md) for the full JSON schema and Python API.

### Option C — Real Handwritten Mock Photos on Patram 1.5 (GPU)
Because real medical records contain PHI, never upload real patient prescriptions to the Patram Playground. Instead:
1. Write **3–5 mock prescriptions by hand** on paper using fake patient codes (e.g., `SYN-TEST-01`), generic medicines (`Metformin 500 mg 1-0-1`), and deliberate degradations (dim light, skew, smudge, or Devanagari numerals `५००`).
2. Photograph them with a phone camera.
3. From the repository root on the [configured GPU environment](../GPU_RUNBOOK.md), run the command below. Replace the image path with your synthetic photo. Use `--lang hi` or `--lang mr` for the warning language. A successful run prints field decisions and the page routing as JSON.

```bash
python read_page.py data/images/prescription-06.png --type prescription --lang mr
```


### External handwritten holdout — the finalised dataset

The labelled external handwriting set is the public synthetic handwritten
prescription collection
[`chinmays18/medical-prescription-dataset`](https://huggingface.co/datasets/chinmays18/medical-prescription-dataset)
(~1–10k synthetic pages with per-medication structured annotations). It was
chosen because it is the only candidate that is simultaneously synthetic
(respecting this project's no-real-records rule) and field-labelled at the
medicine / dose / frequency level our verifier scores.

Build the labels from the repository root:

```bash
python prepare_external_handwritten.py --split test --count 20
```

The command pins provenance (dataset revision SHA, per-document annotation
and image paths) into the tracked
`audit_artifacts/external_handwritten_manifest.json` and writes the derived
label file `data/external_handwritten_documents.jsonl`, which stays local
and gitignored because the upstream dataset carries no licence tag — it is
consumed and cited, never redistributed. Scoring runs through the same
ledger integers as the main set and is always reported as its own table,
never merged into the 84-document headline.

Two neighbouring handwritten resources were evaluated and deliberately kept
citation-only: the *Doctor's Handwritten Prescription BD* crops (real ink,
Roman script, medicine names only — no dose fields) and *DohaScript*
(consented Hindi handwriting under a research-only licence). Real-ink dose
reading is covered instead by the self-authored mock-photo test in section 3.

---

## 3. What Judges Should Expect to See


- **Order-of-magnitude dose errors** (e.g., `400 → 4`, `10 → 1`) → **`amber` (`review`)**, never silently accepted.
- **Unknown brand names** (outside the 8-medicine prototype formulary) → **`amber` (`review`)** until paired with a pharmacist-reviewed formulary.
- **Echoed prompt injections** → **`red` (blocked, exit `2`)**.
- **Non-leaking warnings** (`en`/`hi`/`mr`) → never print an unverified dose inside the warning text.
- **Known honest limit (`ood-01`)** → when *both* reads misread Devanagari `५००` as `400` and normalize the evidence to ASCII `"खुराक: 400"`, text-only verification cannot catch it; an independent OCR pass is required.
