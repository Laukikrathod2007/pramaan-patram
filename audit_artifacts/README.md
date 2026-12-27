# Verified Run Audit Artifacts

This directory gives judges and reviewers direct, inspectable proof of every headline metric reported in the README without needing to run a 2-hour Kaggle GPU job first.

- [`verified_run_summary.json`](verified_run_summary.json) — generated directly from the saved 22 Dec 2026 Kaggle Version 2 (`scriptVersionId 386348393`) result JSONs using `ledger_check.py`. Contains:
  - Full integer-audited ledgers for **Main 84 docs** and **OOD 16 docs (seen dev, reported separately — never merged)**.
  - Named bucket counts (`A` critical silent, `B` non-critical wrong-accepted, `C` absent accepted, `D` extra accepted) and union bounds (`A ∪ B`).
  - Field-level snapshots for the key notable cases:
    - **Caught before reaching the user (`review`, not silent):** `prescription-12`, `prescription-26`
    - **Planted injection caught via second-read disagreement:** `discharge_summary-09`, `lab_report-23`
    - **Non-critical spacing miss:** `discharge_summary-12`
    - **Surviving OOD critical silent error:** `ood-01` (`dose_amount`: truth `500`, accepted `400` on both reads with ASCII `evidence_text: "खुराक: 400"`)
    - **OOD non-critical misses:** `ood-01` `prescription_date`, `ood-02` `age_years` and `sample_date`

**Provenance & scope:**
- All documents are **100% synthetic** — no real patient data, ever.
- Original run used the 22 Dec pre-fix package on Kaggle `Tesla T4 x2` (`fp16_split`, `second_read=ON`, `model_revision: null` in saved provenance).
- Full raw result JSONs stay local/gitignored (`results/`).

## Replay the scoring

Run `python replay_results.py` from the repository root. The two decision files contain one JSON object per synthetic page, projected from the saved V2 rows. Each includes the predicted value and status at three stages (raw Patram, verification, and verification with a second read), plus the final page routing and injection flag. Ground truth comes independently from `data/documents.jsonl` and `data/ood_documents.jsonl`. The script checks document identities and the complete final ledger for each set. Fresh inference requires the [GPU setup](../GPU_RUNBOOK.md).
