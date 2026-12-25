# GPU runbook — running real Patram 1.5 for Pramaan

> **FREE-ONLY (user decision, 19 Dec 2026):** Do not spend money on GPU or anything else. Kaggle free T4x2 is the route; Nebius $25 free credit / Colab free / HF ZeroGPU are free fallbacks only. Paid options (RunPod, Colab Pro, etc.) are rejected, not fallbacks, and must not be used.


Deadline: 28 Dec 2026, 11:59 PM IST. Team Midnight Ciphers is
registered (19 Dec 2026, HackerEarth). Nothing here buys anything or
uploads documents anywhere. Synthetic data only, always. **Never use
the Patram Playground** — uploads there train the model.

> **Status 21 Dec 2026:** HF gated access **granted**. Kaggle smoke
> **PASS** in `fp16_split` mode: 5/5 docs, 82.9% coverage, 0/15
> silent critical errors — smoke only, **not results**. `8bit` mode
> **failed on the vision LayerNorm and is dead**: do not retry it, do
> not report 8-bit numbers. `fp16_split` is the headline mode for the
> full 84-doc run.

## The route (in order)

| Step | Where | Cost | Mode | Purpose |
|---|---|---|---|---|
| 1 | Kaggle GPU T4 x2 | Free, 30 GPU-h/week, 12h sessions | `fp16_split` (both 16GB T4s) — headline mode, smoke-passed | Daily iteration, full 84-doc eval |
| 2 | Nebius AI Builder credit | $25 credit, L40S 48GB | `bf16` | Optional validation cross-check of the `fp16_split` numbers |
| 3 | Colab free / HF ZeroGPU | Free | smoke only (mode depends on GPU offered) | Last free fallbacks if Kaggle quota/queue and Nebius both fail; paid GPU is rejected, not a fallback |

Why: Patram 1.5 (`bharatgenai/Patram1.5-7B`) is 7.8B params, BF16
weights ~16GB, gated on Hugging Face, `trust_remote_code=True`, no
public API, no official quantized build. A single 16GB T4 cannot hold
BF16/FP16 weights plus activations — hence FP16 split across two T4s
(headline), or BF16 on a 48GB card (optional validation). **`8bit`
mode is dead**: it failed on the vision LayerNorm in the Kaggle smoke
(21 Dec 2026). Do not retry it and never report 8-bit numbers.

Pinned stack: `transformers==4.57.6` plus `accelerate pillow`.
**No bitsandbytes** (8bit is dead). Torch: Kaggle's preinstalled
build worked in the smoke (2.11 cu130) -- do not reinstall torch
(model card pins 2.10.0; the smoke proved the preinstalled build).
Greedy decoding is already set in the adapter.

---

## Step 0 — Hugging Face gated access + token (✅ granted 21 Dec 2026)

1. ~~Create/log into a Hugging Face account.~~ Done.
2. ~~Open `bharatgenai/Patram1.5-7B` and accept the gated conditions.~~
   Done — gated access granted 21 Dec 2026.
3. Create a token: Settings → Access Tokens → **fine-grained** token,
   **read-only**, scoped to **only** `bharatgenai/Patram1.5-7B` if the
   UI allows repo scoping. No write permission, no org access.
4. Treat the token like a password:
   - It goes in a Kaggle secret / environment variable named
     `HF_TOKEN`. Never in notebook code, never in this repo, never in
     a screenshot, never in chat.
   - The adapter reads it from the environment only and never prints it.
   - Revoke it when the hackathon ends, or immediately if it leaks.
5. `trust_remote_code=True` means the repo's Python code runs on the
   GPU machine. Only ever load the official `bharatgenai` repo, skim
   its `.py` files on the model page first, and pin a revision
   (`PatramConfig(revision="<commit-sha>")`) once access works, so the
   code cannot change under you mid-eval.

## Step 1 — Kaggle (free, primary)

1. Kaggle account; complete phone verification if asked (required for
   GPU + internet in notebooks).
2. Create a notebook. Upload this project as a Kaggle dataset (zip of
   `pramaan-patram/`, **without** any token or `.hf_cache`) and
   attach it, or clone from your own repo if you publish one. Copy it
   into **`/tmp/`** in the notebook and run from there, with
   `PRAMAAN_HF_CACHE=/tmp/hf_cache`: the smoke learned
   `/kaggle/working` has only ~19.5GiB free, too small for the ~16GB
   weights plus cache. Only the small results JSONs get copied back
   to `/kaggle/working/` at the end (see
   `kaggle_package/full/README_KAGGLE_FULL.md`).
   **Include `data/images/`** (84 pre-rendered page PNGs + manifest,
   rendered locally with Noto Sans Devanagari by
   `render_images.py`): `kaggle_smoke.py` prefers them, so no font
   install is needed on Kaggle and Hindi/Marathi headings cannot
   degrade into boxes there.
3. Notebook settings: **Accelerator = GPU T4 x2**, **Internet = ON**.
   (Internet is required to download gated weights; a notebook with
   internet off will fail the download, not the code.)
4. Add the token: Add-ons → Secrets → add `HF_TOKEN`. In the notebook:
   ```python
   from kaggle_secrets import UserSecretsClient
   import os
   os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
   ```
   Do not print it. Do not save a notebook version with it in output.
5. Install/check the pinned stack (check first — reinstalling torch is
   slow and can break Kaggle's CUDA build; only install what's missing
   or mismatched, and restart the session after a torch change):
   ```bash
   pip install transformers==4.57.6 accelerate pillow
   # NO bitsandbytes (8bit dead). Do NOT reinstall torch: Kaggle's
   # preinstalled 2.11 cu130 passed the smoke.
   ```
6. Preflight, downloads nothing:
   ```bash
   python3 kaggle_smoke.py --preflight-only --mode fp16_split
   ```
   Fix every problem it lists before continuing.
7. Smoke run, 5 synthetic documents (already PASS 21 Dec 2026 —
   5/5 docs, 82.9% coverage, 0/15 silent critical; smoke only):
   ```bash
   python3 kaggle_smoke.py --mode fp16_split --n 5
   ```
   Check: model loads, JSON parses, diffs vs ground truth look sane,
   `results/patram_smoke_results.json` saved, and each doc's
   `input=pre-rendered image (...)` line confirms `data/images/`
   shipped with the upload. If it instead says "on-the-fly image",
   the pre-rendered PNGs are missing — Devanagari may render as
   boxes with Pillow's default font, which is a render problem, not
   a model result; re-upload including `data/images/` before judging
   Hindi/Marathi. No font install on Kaggle is needed otherwise.
8. Do **not** fall back to `8bit`: it failed on the vision LayerNorm
   and is dead. If `fp16_split` loading fails, debug that mode or use
   the free fallbacks (Step 3) — never report 8-bit numbers.
9. Full 84-doc eval in `fp16_split` (headline mode). Watch the
   30 GPU-h/week quota and 12h session
   cap: save results JSON to `/kaggle/working/` after every run,
   because the session filesystem dies with the session.

### Disk-space warning (Kaggle and everywhere)

Weights are ~16GB; with HF cache overhead, partial downloads, and
results, keep **25GB+ free** where the cache lives or the download
dies halfway and looks like a model bug. `kaggle_smoke.py` preflight
checks free disk **on the HF cache filesystem**. On Kaggle set
`PRAMAAN_HF_CACHE=/tmp/hf_cache` and run the project from `/tmp`:
`/kaggle/working` has only ~19.5GiB free (smoke lesson, 21 Dec 2026)
plus an output quota — never put the 16GB cache there. Copy only
`results/*.json` back to `/kaggle/working/` before saving a version.

## Step 2 — Nebius Builder $25 credit (BF16 validation)

Purpose: one clean BF16 run on an L40S 48GB as an optional
validation cross-check of the Kaggle `fp16_split` headline numbers.
Budget the $25 for validation + final eval, not iteration. (This
step no longer gates anything: `8bit` is dead, `fp16_split` is
headline regardless.)

1. Sign up for Nebius AI Builder / claim the $25 builder credit
   (check current terms on their site; credit amount and expiry are
   theirs to change — the $25 figure is what we verified, re-confirm
   at claim time).
2. Launch an L40S 48GB instance with enough disk (40GB+), CUDA image.
3. Copy the project over (no token in the copy), set `HF_TOKEN` in the
   environment, install the pinned stack.
4. Run the **same** documents as the Kaggle smoke, in BF16:
   ```bash
   python3 kaggle_smoke.py --mode bf16 --n 5
   ```
   Then a larger identical subset (e.g. `--n 20`) in both
   `fp16_split` (Kaggle) and BF16 (Nebius) for the comparison.
5. Download `results/*.json`, then **stop/delete the instance** so
   credit does not burn idle. Confirm in the console that it stopped.

## Step 3 — Free fallbacks only (paid GPU rejected)

User decision (19 Dec 2026): **spend nothing.** RunPod, Colab Pro, and
every other paid GPU are rejected — they are not fallbacks, however
cheap. If Kaggle quota/queue and the Nebius free credit both fail, the
remaining options, in order, are:

1. **Wait for the Kaggle quota reset** (30 GPU-h/week) and re-run
   Step 1. The full 84-document eval is the priority use of quota.
2. **Colab free** — GPU type and session length vary and are not
   guaranteed; a single free GPU generally cannot run `fp16_split`
   (which needs both Kaggle T4s) and `8bit` is dead, so treat Colab
   as at most a load/smoke check if the offered GPU can hold the
   weights — not a source of headline numbers.
3. **HF ZeroGPU** — short-burst free GPU; suitable at most for a
   load/smoke check, not a full 84-document eval.
4. If no free route produces a real run by 25 Dec, escalate to the
   user the same day (see `VIDEO_SCRIPT.md` fallback 7 and
   `SUBMISSION_CHECKLIST.md`). Never relabel smoke footage/numbers as
   Patram, and never quietly switch to a paid route.

Whichever free route is used: project copy without any token,
`HF_TOKEN` via secret/env only, pinned stack, synthetic data only, and
download `results/*.json` before the session ends.

---

## Load-mode decision (settled 21 Dec 2026 — no quantization gate)

- **`fp16_split` is the headline mode.** Kaggle smoke PASS 21 Dec
  2026: 5/5 docs, 82.9% coverage, 0/15 silent critical errors
  (smoke only, not results). Full 84-doc numbers are reported from
  this mode, with hardware/date attached.
- **`8bit` is dead.** It failed on the vision LayerNorm in the Kaggle
  smoke. Do not retry it, do not report 8-bit numbers, and do not
  present it as a baseline — the only honest mention is the failure
  itself, which is a legitimate Track 3 finding about quantized
  deployment of this custom-code model.
- **BF16 (Nebius, Step 2) is optional validation only.** If run,
  compare the identical document subset (same `--n`, deterministic
  selection) against `fp16_split`: any silent critical error in
  `fp16_split` that BF16 does not make, critical-field accuracy
  drops >5 points, coverage drops >10 points, JSON parse failures
  >10%, or Hindi/Marathi collapse in one mode — report the
  discrepancy honestly and state which mode's numbers are headline
  and why. It does not block reporting `fp16_split`.

## Security notes

- Read-only, fine-grained, single-repo HF token; secret/env only;
  revoke after the hackathon. Never hardcode, print, commit, or
  screenshot it. If it appears in notebook output, revoke and rotate.
- Synthetic/public/permitted documents only. Never real medical
  records, never Aadhaar/PAN/bank documents — on any GPU, in any mode.
- Never upload hospital-style documents to the Patram Playground
  (uploads train the model). All runs are self-hosted weights.
- `trust_remote_code=True`: official `bharatgenai` repo only, skim the
  code, pin the revision after first successful load.
- Remote GPU machines are strangers: no personal files, no other
  accounts' tokens, terminate instances and confirm billing stopped.
- Smoke numbers (5 docs) are never results. Full-set numbers are
  reported with mode (`fp16_split` headline), hardware, and date
  attached.
