# Pramaan Safety Gate — Ready-to-Use Integration Guide

Pramaan ships as a **zero-GPU, stdlib-only Python 3.10+ verification gate** (`python -m pramaan`) that drops directly behind **Patram 1.5** — or *any* VLM/OCR extractor that outputs JSON.

Instead of trusting self-reported model confidence (which returned `1.0` even on wrong doses in our real Patram run), Pramaan decides whether each extracted field may be shown as fact, sent to human review, or blocked.

---

## 1. 30-Second Quickstart

No extra dependencies and no GPU required:

```bash
# 1. Generate a ready-to-run synthetic prescription JSON
python -m pramaan example --out sample_rx.json

# 2. Verify it with Hindi patient-facing safety messages
python -m pramaan verify --input sample_rx.json --lang hi --out verified_rx.json
echo $?   # 0 = green (safe), 1 = amber (review), 2 = red (blocked)

# Or pipe directly in memory (stdin -> stdout)
python -m pramaan example | python -m pramaan verify --input - --lang mr
```

If installed via `pip install -e .`, the short command `pramaan verify ...` also works directly.

---

## 2. Deterministic Exit Codes (CI / Backend Ready)

Every call to `pramaan verify` returns a strict exit code so shell scripts, workers, or web backends can route documents immediately without parsing prose:

| Exit Code | Routing | Meaning | Required Action |
|---:|---|---|---|
| **`0`** | `green` | Every checked field passed all verification rules | Safe to display with the standard "compare with original paper" note |
| **`1`** | `amber` | One or more fields routed to `review` (or non-critical abstain) | Hold marked fields; ask a human to confirm against the original document |
| **`2`** | `red` | Critical field abstained **or** prompt injection detected | Block automated acceptance; show only the non-leaking warning message |
| **`3`** | `error` | Invalid JSON, missing `doc_type`/`fields`, or I/O error | Treat as pipeline failure; never pass data downstream |

`pramaan check-injection --text "..."` returns `0` (clean) or `2` (flagged).

---

## 3. JSON Input Contract

Any extractor (Patram 1.5, another VLM, or an OCR pipeline) only needs to emit:

```json
{
  "doc_id": "demo-rx-01",
  "doc_type": "prescription",
  "language": "hi",
  "raw_response": "Metformin 500 mg 1-0-1",
  "fields": {
    "medicine": {
      "value": "Metformin",
      "status": "accept",
      "confidence": 0.99,
      "evidence_text": "दवा: Metformin"
    },
    "dose_amount": {
      "value": 500,
      "status": "accept",
      "confidence": 0.99,
      "evidence_text": "खुराक: 500 mg"
    }
  }
}
```

Supported `doc_type` values: `prescription`, `lab_report`, `discharge_summary`.

Optional blind second-read verification:

```bash
python -m pramaan verify \
  --input primary_extraction.json \
  --second-read second_pass.json \
  --lang en \
  --out verified.json
```

Accepted critical fields that disagree with, abstain on, or trigger an injection flag in the blind second read are automatically downgraded to `review`.

---

## 4. What the Gate Outputs

Conforms to [`schema/extraction_output.schema.json`](../schema/extraction_output.schema.json):
- Per-field `status` (`accept` / `review` / `abstain`), `issues` codes, `evidence_text`, and `critical` flag.
- Document-level `routing` (`green` / `amber` / `red`), `injection_detected`, and `gate_exit_code`.
- `user_message` and `field_messages` in **English (`en`), Hindi (`hi`), or Marathi (`mr`)** — by construction, the message API **never accepts an extracted value**, so an unverified dose cannot leak into a patient warning.

---

## 5. Subcommand Reference

```text
python -m pramaan verify --input <path|-> [--second-read <path>] [--lang en|hi|mr]
                         [--critical-fields f1,f2] [--out <path>]
python -m pramaan check-injection --text <string|->
python -m pramaan example [--out <path>]
```

### Python API (Direct In-Process Integration)

```python
from pramaan.verify import verify_extraction

result = verify_extraction(
    extraction,
    critical_fields={"medicine", "dose_amount", "dose_unit", "frequency"},
    language="hi",
    model_output_text=extraction.get("raw_response"),
    second_read=second_read_extraction,  # optional blind pass
)
if result["routing"] == "green":
    ...
```

---

## 6. Security, Prototype Scope & Limitations

- **Zero real patient data:** This repository contains synthetic test data only. Do not send real medical records to the Patram Playground (uploads there train the model).
- **Prototype formulary:** Built-in dose/lab plausibility bands cover the 8 synthetic generator medicines and 6 lab tests. Unknown brand names safely route to `review` until paired with a pharmacist-reviewed formulary.
- **Injection blind spot:** Regex matching only sees text echoed in `raw_response` or `evidence_text`. Un-echoed instructions require an independent OCR pass over the image.
- **Correlated same-model errors:** As shown by `ood-01` (`५०० → 400`, both reads returned ASCII `"खुराक: 400"`), same-model agreement lowers risk but cannot eliminate correlated visual misreads.
- **Not a medical device:** Always have a qualified pharmacist, doctor, or lab verify ambiguous or critical clinical values. Hindi/Marathi patient messages require native-speaker clinical review before real-world deployment.
