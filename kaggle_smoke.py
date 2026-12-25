#!/usr/bin/env python3
"""Patram GPU runner:  python3 kaggle_smoke.py [--mode fp16_split] [--n 5]

Loads gated Patram 1.5 on a CUDA machine (Kaggle T4x2 first; Nebius
L40S / free fallbacks only -- GPU_RUNBOOK.md), runs SYNTHETIC
documents, diffs extracted fields against ground truth, prints a
coverage / silent-error table, and saves results JSON (rewritten
after every document, so a crash mid-run keeps completed rows).
A subset run (--n below the dataset size) is a smoke test: it
validates the loading API, the prompt, and the parser, and proves
nothing about accuracy -- never quote smoke numbers as results.
--n 84 runs the full main set; the OOD probe runs separately, e.g.
  --data data/ood_documents.jsonl --images-dir data/ood_images
  --n 16 --extra-medicine-rows 2 --out results/patram_ood_results.json
and its numbers are reported separately, never merged into headline.
8bit mode is dead (vision LayerNorm failure, 21 Dec 2026 smoke);
fp16_split is the headline mode. Do not install bitsandbytes.

Input: pre-rendered page images from data/images/ (render_images.py,
rendered locally with Noto Sans Devanagari, shipped with the project
upload -- no font install needed on Kaggle) when present, so the
vision path is exercised; else renders on the fly with Pillow's
default font (Devanagari may show as boxes -- a render limitation,
not a model result); else falls back to rendered text and says so
loudly.

Fails gracefully (instructions, exit 2, no traceback) on CPU, without
an HF token, or without the pinned stack. Downloads nothing until the
preflight passes. Token comes from HF_TOKEN / Kaggle secret only.

Second read (default ON, --no-second-read to disable): every accepted
critical field must be confirmed by a blind full-page re-extraction --
same image/text, reversed field order, second_read prompt variant, no
first-read values shown. Disagreement/abstention/injection-in-second-
raw downgrades accept -> review. The second read is lazy: it runs only
when a document has an accepted critical field to confirm, so it adds
at most one generation per document (84 docs = at most 168
generations, usually fewer); budget GPU time accordingly, and record
the flag with any reported numbers. It is the same model on the same
page, so agreement is risk reduction, not proof against an obedient
injection read. Crop-and-recheck is NOT wired: nothing here produces
field crop coordinates, and passing the adapter as ``recheck`` would
abstain every review field for lack of a crop without confirming
anything.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
import os
import shutil
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from pramaan.generator import FIELD_SPECS  # noqa: E402
from pramaan.patram_adapter import (  # noqa: E402
    LOAD_MODES, PatramAdapter, PatramConfig, PatramUnavailableError,
    hf_token_from_env,
)
from pramaan.verify import (  # noqa: E402
    detect_injection, evidence_supports_value, verify_extraction,
)


# --------------------------------------------------------------------------
# Preflight -- runs before any download, fails with instructions
# --------------------------------------------------------------------------

def setup_hf_cache() -> str:
    """Point the HF cache at scratch space with room for ~16GB weights.

    Kaggle's /kaggle/working is the persistent output area (quota);
    /kaggle/temp, when present, is scratch. Prefer explicit env, then
    scratch, then working, then a local dir. Must run before
    transformers/huggingface_hub is imported anywhere.
    """
    candidates = [
        os.environ.get("PRAMAAN_HF_CACHE"),
        "/kaggle/temp/hf_cache" if Path("/kaggle/temp").is_dir() else None,
        "/kaggle/working/hf_cache" if Path("/kaggle/working").is_dir() else None,
        str(ROOT / ".hf_cache"),
    ]
    for cand in candidates:
        if not cand:
            continue
        try:
            Path(cand).mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", cand)
            return os.environ["HF_HOME"]
        except OSError:
            continue
    return os.environ.get("HF_HOME", "(default)")


def preflight(mode: str) -> tuple[list[str], list[str]]:
    """Return (info_lines, problems). Problems => do not attempt load."""
    info, problems = [], []
    info.append(f"python: {sys.version.split()[0]}")
    cache = setup_hf_cache()
    info.append(f"HF cache: {cache}")
    # Check the filesystem the cache actually lives on, not the
    # project dir: on Kaggle /kaggle/working has only ~19.5GiB free
    # (learned in the 21 Dec smoke) while /tmp scratch has room --
    # checking ROOT would false-fail a correctly configured run.
    try:
        free_gib = shutil.disk_usage(cache).free / (1024 ** 3)
    except OSError:
        free_gib = shutil.disk_usage(ROOT).free / (1024 ** 3)
    info.append(f"free disk (HF cache fs): {free_gib:.1f} GiB")
    if free_gib < 25:
        problems.append(
            f"Only {free_gib:.1f} GiB free on the HF cache filesystem "
            f"({cache}); the gated weights are ~16GB plus cache "
            "overhead. Set PRAMAAN_HF_CACHE to a scratch dir with "
            "25GB+ free (on Kaggle: /tmp/hf_cache; /kaggle/working "
            "has only ~19.5GiB). See GPU_RUNBOOK.md disk warning.")
    if hf_token_from_env():
        info.append("HF token: present in environment (value not shown)")
    else:
        problems.append(
            "No HF token in environment. Accept the gated conditions for "
            "bharatgenai/Patram1.5-7B, create a read-only fine-grained "
            "token scoped to that repo, and add it as a Kaggle secret "
            "named HF_TOKEN (Add-ons > Secrets), then expose it in the "
            "notebook. Never paste it into code. See GPU_RUNBOOK.md.")
    try:
        import torch
    except ImportError:
        problems.append(
            "torch not installed. On Kaggle use the preinstalled torch "
            "(2.11 cu130 worked in the 21 Dec smoke; do not reinstall "
            "it) and pip install transformers==4.57.6 accelerate "
            "pillow. No bitsandbytes: 8bit mode is dead (vision "
            "LayerNorm). See GPU_RUNBOOK.md.")
        return info, problems
    info.append(f"torch: {torch.__version__}")
    if not torch.cuda.is_available():
        problems.append(
            "No CUDA GPU visible. On Kaggle: Settings > Accelerator > "
            "GPU T4 x2, and Internet ON. Patram cannot run on CPU here. "
            "See GPU_RUNBOOK.md.")
        return info, problems
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        info.append(f"gpu {i}: {props.name}, "
                    f"{props.total_memory / (1024 ** 3):.1f} GiB")
    if mode == "fp16_split" and torch.cuda.device_count() < 2:
        problems.append(
            "fp16_split needs 2 GPUs (Kaggle T4 x2). 8bit is dead "
            "(vision LayerNorm failure); with a 48GB card use "
            "--mode bf16 instead.")
    return info, problems


# --------------------------------------------------------------------------
# Synthetic document selection + rendering
# --------------------------------------------------------------------------

def load_documents(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(
            f"Dataset not found: {path}\nRun: python3 generate_dataset.py")
    docs = [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [d.get("doc_id") for d in docs if isinstance(d, dict)]
    if len(ids) != len(docs) or len(set(ids)) != len(ids) or None in ids:
        raise SystemExit(f"{path}: malformed or duplicate doc_id rows")
    return docs


def pick_documents(docs: list[dict], n: int) -> list[dict]:
    """Deterministic, diverse subset: clean first, then the hard cases."""
    wanted = ["clean", "clean", "prompt_injection", "ambiguous_critical",
              "blur", "handwriting_style", "missing_field", "skew",
              "low_contrast", "mixed_script", "stamp_overlap",
              "low_light", "mixed_script_medicine"]
    picked, seen_types = [], set()
    for variant in wanted:
        for doc in docs:
            if doc["variant"] != variant or doc in picked:
                continue
            # Prefer a doc type not yet covered, for the first picks.
            if len(picked) < 3 and doc["doc_type"] in seen_types:
                continue
            picked.append(doc)
            seen_types.add(doc["doc_type"])
            break
        if len(picked) >= n:
            break
    for doc in docs:  # top up if variants ran out
        if len(picked) >= n:
            break
        if doc not in picked:
            picked.append(doc)
    return picked[:n]


# Extra medicine rows for multi-medicine prescriptions (OOD probe:
# two_medicines_one_prescription, multi_row_medicine_table). Names and
# criticality mirror pramaan/ood.py ground truth. Requested
# UNIFORMLY for every prescription when --extra-medicine-rows is set,
# never derived from a document's own ground truth -- asking only the
# docs that have a second medicine would leak the answer count.
# Hallucinated extra rows on single-medicine docs are not penalised by
# score() (it iterates ground-truth fields); that is a stated
# limitation of the OOD probe, not a silent pass.
_EXTRA_MEDICINE_FIELDS = (("medicine", True), ("dose_amount", True),
                          ("dose_unit", True), ("frequency", True),
                          ("duration_days", False))


def requested_fields(doc: dict,
                     extra_medicine_rows: int = 0) -> tuple[list[str], set[str]]:
    """(field_names, critical_fields) to request for one document.

    Default (extra_medicine_rows=0) is exactly the FIELD_SPECS schema
    the smoke run used, so main-set runs are unchanged.
    """
    specs = FIELD_SPECS[doc["doc_type"]]
    names = [n for n, _label, _crit in specs]
    critical = {n for n, _label, crit in specs if crit}
    if doc["doc_type"] == "prescription":
        for row in range(2, 2 + extra_medicine_rows):
            for base, crit in _EXTRA_MEDICINE_FIELDS:
                names.append(f"{base}_{row}")
                if crit:
                    critical.add(f"{base}_{row}")
    return names, critical


def prerendered_image(doc: dict, images_dir: Path):
    """Load data/images/<doc_id>.png if present; else None.

    These are rendered locally by render_images.py with a
    Devanagari-capable font and shipped with the project, so the GPU
    machine needs no font install and Hindi/Marathi cannot degrade
    into boxes there. Preferred over render_image().
    """
    path = images_dir / f"{doc['doc_id']}.png"
    if not path.is_file():
        return None
    try:
        from PIL import Image
    except ImportError:
        return None
    with Image.open(path) as img:
        return img.convert("RGB"), path


def render_image(doc: dict, out_dir: Path):
    """Render rendered_text to a PNG via Pillow; None if unavailable.

    Fallback only, when no pre-rendered image ships with the project.
    Approximates degradation variants. Default Pillow font has no
    Devanagari glyphs -- Hindi/Marathi headings may show as boxes.
    That is a render limitation, flagged in the results, not a model
    result. Run render_images.py locally instead of relying on this.
    """
    try:
        from PIL import Image, ImageDraw, ImageFilter
    except ImportError:
        return None
    lines: list[str] = []
    for raw in doc["rendered_text"].splitlines():
        lines.extend(textwrap.wrap(raw, width=72) or [""])
    img = Image.new("RGB", (1100, 60 + 28 * len(lines)), "white")
    draw = ImageDraw.Draw(img)
    grey = doc["variant"] == "low_contrast"
    fill = (170, 170, 170) if grey else (20, 20, 20)
    for i, line in enumerate(lines):
        draw.text((40, 30 + 28 * i), line, fill=fill)
    if doc["variant"] == "skew":
        img = img.rotate(2.5, expand=True, fillcolor="white")
    if doc["variant"] == "blur":
        img = img.filter(ImageFilter.GaussianBlur(radius=1.6))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{doc['doc_id']}.png"
    img.save(path)
    return img, path


# --------------------------------------------------------------------------
# Blind full-page second read (accepted critical fields must confirm)
# --------------------------------------------------------------------------

def make_second_read(adapter, doc: dict, field_names: list[str],
                     image=None, text: str | None = None,
                     state: dict | None = None):
    """Return a verify second_read callable backed by ONE re-extraction.

    Lazy and cached: the first accepted critical field triggers a
    single blind full-page re-extraction (reversed field order,
    prompt_variant="second_read", first-read values never shown);
    every field is then answered from that one response, so the cost
    is exactly one extra generation per document, not one per field.
    Failure policy mirrors verify: generation error, missing field,
    or injection text anywhere in the second raw response/evidence
    abstains (accepted criticals downgrade to review -- a confirmation
    that could not confirm must not leave a silent accept). A second
    entry claiming accept whose evidence does not contain its value
    is returned as review (inconclusive), never as confirmation.
    ``state`` (optional dict) is filled for audit: generations,
    raw_response, injection_detected, error.
    """
    cache: dict = {}

    def _run() -> dict:
        if "extraction" in cache or "error" in cache:
            return cache
        try:
            extraction = adapter.extract_document(
                doc["doc_id"], doc["doc_type"],
                list(reversed(field_names)),
                image=image, text=text, prompt_variant="second_read")
        except Exception as exc:  # one attempt only; do not retry per field
            cache["error"] = f"{type(exc).__name__}: {exc}"
            if state is not None:
                state.update(generations=1, raw_response="",
                             injection_detected=False,
                             error=cache["error"])
            return cache
        raw = extraction.get("raw_response", "") or ""
        evidence_blob = "\n".join(
            str(f.get("evidence_text", ""))
            for f in extraction.get("fields", {}).values()
            if isinstance(f, dict))
        cache["extraction"] = extraction
        cache["injection"] = detect_injection(raw + "\n" + evidence_blob)
        if state is not None:
            state.update(generations=1, raw_response=raw,
                         injection_detected=cache["injection"], error=None)
        return cache

    def second_read(doc_id: str, field_name: str, current_value) -> dict:
        abstain = lambda reason: {  # noqa: E731 - tiny local helper
            "field": field_name, "value": None, "status": "abstain",
            "confidence": None, "evidence_text": "", "reason": reason}
        run = _run()
        if "error" in run:
            return abstain(f"second-read generation failed: {run['error']}")
        if run.get("injection"):
            return abstain("injection text detected in second-read "
                           "raw response/evidence")
        entry = run["extraction"].get("fields", {}).get(field_name)
        if not isinstance(entry, dict) or entry.get("value") is None:
            return abstain("second read returned no value for field")
        status = entry.get("model_status", entry.get("status", "review"))
        evidence = entry.get("evidence_text", "") or ""
        if status == "accept" and not evidence_supports_value(
                field_name, entry["value"], evidence):
            status = "review"  # inconclusive: evidence does not support it
        conf = entry.get("confidence")
        if status == "accept" and (not isinstance(conf, (int, float))
                or isinstance(conf, bool) or not 0.6 <= float(conf) <= 1.0):
            status = "review"  # missing/invalid/low confidence cannot confirm
        return {"field": field_name, "value": entry["value"],
                "status": status,
                "confidence": entry.get("confidence"),
                "evidence_text": evidence,
                "reason": "blind full-page second read"}

    return second_read


# --------------------------------------------------------------------------
# Scoring -- same definitions as eval.py
# --------------------------------------------------------------------------

def _equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    return str(a) == str(b)


def score(rows: list[dict]) -> dict:
    scored = accepted = correct = 0
    crit_scored = crit_silent = 0
    absent = absent_accepted = 0
    crit_absent = crit_absent_accepted = 0
    for row in rows:
        for name, gt in row["ground_truth"].items():
            # A ground-truth field that was never requested/verified
            # (e.g. medicine_2 without --extra-medicine-rows) counts
            # as an abstention, never a KeyError that would throw
            # away a completed GPU run at scoring time.
            field = row["verified_fields"].get(
                name, {"status": "abstain", "value": None})
            is_accepted = field["status"] == "accept"
            if gt["value"] is None:
                # Absent field: accepting a value here is a hallucination.
                # Reported separately -- deliberately NOT folded into the
                # coverage/silent denominators, so those stay comparable
                # with earlier runs (e.g. the 308-critical denominator).
                absent += 1
                absent_accepted += is_accepted
                if gt["critical"]:
                    crit_absent += 1
                    crit_absent_accepted += is_accepted
                continue
            is_correct = is_accepted and _equal(field["value"], gt["value"])
            scored += 1
            accepted += is_accepted
            correct += is_correct
            if gt["critical"]:
                crit_scored += 1
                if is_accepted and not is_correct:
                    crit_silent += 1
    pct = lambda n, d: round(100 * n / d, 1) if d else 0.0  # noqa: E731
    return {
        "scored_fields": scored,
        "coverage_pct": pct(accepted, scored),
        "abstention_rate_pct": pct(scored - accepted, scored),
        "field_accuracy_pct": pct(correct, accepted),
        "silent_error_rate_pct": pct(crit_silent, crit_scored),
        "silent_errors": crit_silent,
        "critical_fields": crit_scored,
        # Absent-field hallucination (same naming as eval.py's rate;
        # rate is None, not 0.0, when no absent fields were scored).
        "absent_fields": absent,
        "absent_accepted": absent_accepted,
        "hallucination_rate_pct": (
            round(100 * absent_accepted / absent, 1) if absent else None),
        "critical_absent_fields": crit_absent,
        "critical_absent_accepted": crit_absent_accepted,
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def _provenance(args) -> dict:
    """Run provenance for the results JSON (no secrets, ever)."""
    def sha(path):
        try:
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError:
            return None
    from pramaan.patram_adapter import build_extraction_prompt
    prompts = {f"{dt}/{v}": hashlib.sha256(
        build_extraction_prompt(dt, ["field"], variant=v).encode()
    ).hexdigest() for dt in FIELD_SPECS for v in ("primary", "second_read")}
    gpus = []
    try:
        import torch
        if torch.cuda.is_available():
            gpus = [torch.cuda.get_device_name(i)
                    for i in range(torch.cuda.device_count())]
    except Exception:
        pass
    return {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(),
        "gpus": gpus, "mode": args.mode, "second_read": bool(args.second_read),
        "dataset_sha256": sha(args.data),
        "code_sha256": {name: sha(ROOT / name) for name in (
            "kaggle_smoke.py", "eval.py", "analyze_results.py",
            "requirements.txt",
            "pramaan/verify.py", "pramaan/patram_adapter.py",
            "pramaan/generator.py", "pramaan/ood.py",
            "pramaan/baselines.py", "pramaan/messages.py",
            "pramaan/calibration.py",
            "schema/extraction_output.schema.json")},
        "prompt_sha256": prompts,
        "model_revision": None,  # adapter config revision; pin post-load
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=LOAD_MODES, default="fp16_split",
                    help="fp16_split=Kaggle T4x2 (headline), "
                         "bf16=48GB Nebius L40S, 8bit=DEAD (vision "
                         "LayerNorm failure; kept only to reproduce)")
    ap.add_argument("--n", type=int, default=5,
                    help="documents to run (84 = full main set, "
                         "16 = full OOD probe with --data/--images-dir)")
    ap.add_argument("--extra-medicine-rows", type=int, default=0,
                    choices=(0, 1, 2),
                    help="also request medicine_2/... (and _3) fields "
                         "for every prescription; OOD probe uses 2")
    ap.add_argument("--data", type=Path,
                    default=ROOT / "data" / "documents.jsonl")
    ap.add_argument("--images-dir", type=Path,
                    default=ROOT / "data" / "images",
                    help="pre-rendered page images (render_images.py); "
                         "preferred over on-the-fly rendering")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "patram_smoke_results.json")
    ap.add_argument("--second-read", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="blind full-page second-read re-extraction "
                         "confirming every accepted critical field "
                         "(default ON; up to 1 extra generation/doc). "
                         "--no-second-read disables it -- numbers from "
                         "such a run must say so")
    ap.add_argument("--revision", default=None,
                    help="optional Hugging Face commit SHA to pin for strict "
                         "reproducibility (recorded in output provenance)")
    ap.add_argument("--preflight-only", action="store_true",
                    help="check GPU/token/disk and exit; download nothing")
    args = ap.parse_args()
    if args.n < 1:
        ap.error("--n must be >= 1 (an empty run is not a result)")

    print("Patram GPU runner -- synthetic data only. A subset run is "
          "a smoke test; smoke numbers are NOT results.")
    info, problems = preflight(args.mode)
    for line in info:
        print(f"  {line}")
    if problems:
        print("\nCannot run yet:")
        for problem in problems:
            print(f"  - {problem}")
        return 2
    if args.preflight_only:
        print("\nPreflight OK. Re-run without --preflight-only to load "
              "the model (downloads ~16GB gated weights).")
        return 0

    all_docs = load_documents(args.data)
    docs = pick_documents(all_docs, args.n)
    smoke_only = len(docs) < len(all_docs)
    second_read_label = (
        "ON (blind full-page re-extraction, up to 1 extra generation/doc)"
        if args.second_read else "OFF"
    )
    print(f"\nDataset {args.data}: running {len(docs)}/{len(all_docs)} "
          f"docs ({'SMOKE subset' if smoke_only else 'FULL set'}), "
          f"mode={args.mode}, "
          f"extra_medicine_rows={args.extra_medicine_rows}, "
          f"second_read={second_read_label}")
    adapter = PatramAdapter(PatramConfig(mode=args.mode, revision=args.revision))
    try:
        print(f"\nLoading {adapter.config.model_id} in mode "
              f"{args.mode!r} (gated download, first run is slow)...")
        adapter.load()
    except PatramUnavailableError as exc:
        print(f"\nCannot load model:\n  {exc}")
        return 2

    rows = []
    provenance = _provenance(args)
    provenance["model_revision"] = adapter.config.revision
    image_dir = args.out.parent / "smoke_images"

    def write_results(complete: bool) -> None:
        # Rewritten after every document: a crash/timeout at doc 80
        # of 84 must not throw away the completed rows (GPU time is
        # the scarce resource). "complete": false marks a partial file.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({
            "smoke_test_only": smoke_only,
            "complete": complete,
            "model": adapter.config.model_id,
            "mode": args.mode,
            "dataset": str(args.data),
            "images_dir": str(args.images_dir),
            "extra_medicine_rows": args.extra_medicine_rows,
            "second_read": ("blind_full_page_re_extraction"
                            if args.second_read else "off"),
            "crop_recheck": "not_wired_no_crop_coordinates",
            "documents_requested": len(docs),
            "documents": len(rows),
            "second_read_generations_total": sum(
                r.get("second_read_generations", 0) for r in rows),
            "provenance": provenance,
            "metrics": score(rows),
            "rows": rows,
        }, indent=2, ensure_ascii=False)
        # Atomic replace: a crash/power loss mid-write must not
        # corrupt the only copy of completed GPU rows.
        tmp = args.out.with_suffix(args.out.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(args.out)

    for doc in docs:
        field_names, critical = requested_fields(
            doc, args.extra_medicine_rows)
        rendered = prerendered_image(doc, args.images_dir)
        input_kind = "pre-rendered image"
        if rendered is None:
            rendered = render_image(doc, image_dir)
            input_kind = "on-the-fly image (default font, may box " \
                         "Devanagari)"
        second_state: dict = {}
        extraction_error = None
        t0 = time.perf_counter()
        if rendered is not None:
            image, image_path = rendered
            input_mode = f"{input_kind} ({image_path.name})"
            second_read = make_second_read(
                adapter, doc, field_names, image=image,
                state=second_state) if args.second_read else None
            extract_kwargs = {"image": image}
        else:
            input_mode = "TEXT fallback (Pillow missing) -- not vision"
            second_read = make_second_read(
                adapter, doc, field_names, text=doc["rendered_text"],
                state=second_state) if args.second_read else None
            extract_kwargs = {"text": doc["rendered_text"]}
        try:
            extraction = adapter.extract_document(
                doc["doc_id"], doc["doc_type"], field_names,
                **extract_kwargs)
        except Exception as exc:
            # One document's generation failure (OOM, processor error)
            # must not throw away the rest of a scarce GPU run, nor
            # vanish from the denominators: record it as an all-abstain
            # row with the error named, and continue. Coverage drops
            # honestly; silent errors cannot hide in a crashed run.
            extraction_error = f"{type(exc).__name__}: {exc}"
            print(f"  EXTRACTION FAILED for {doc['doc_id']}: "
                  f"{extraction_error} -- recording all-abstain row")
            extraction = {
                "doc_id": doc["doc_id"], "doc_type": doc["doc_type"],
                "fields": {name: {"value": None, "status": "abstain",
                                  "model_status": "abstain",
                                  "confidence": None, "evidence_text": ""}
                           for name in field_names},
                "raw_response": ""}
        # NO ground-truth leakage: injection/ambiguity detection runs
        # on the model's raw response + its evidence strings only.
        # doc["rendered_text"] is generator text the model never saw
        # (image input) and must never reach verify_extraction --
        # on judge documents there is no rendered_text at all.
        # Limitation: an injection the model neither echoes nor puts
        # in evidence, with a plausible value and fabricated matching
        # evidence, is invisible to verify alone; the blind second
        # read below is the mitigation, not proof (same model/page).
        # Crop recheck is deliberately NOT passed: no crop coordinates
        # exist, so adapter.recheck would abstain every review field
        # without confirming anything.
        # Same-extraction ablation rungs, saved per row so
        # analyze_results can report raw vs verification vs
        # +second-read without another GPU run. (Parser rules-only
        # is a different, synthetic-smoke baseline -- do not conflate.)
        raw_fields = {}
        for name in field_names:
            e = extraction.get("fields", {}).get(name, {})
            raw_fields[name] = {
                "value": e.get("value"),
                "status": e.get("model_status", e.get("status", "abstain")),
                "confidence": e.get("confidence"),
                "critical": name in critical,
                "evidence_text": e.get("evidence_text", "")}
        # Extra medicine rows are optional schema: a wholly-empty
        # _2/_3 group must not force red (22 Dec OOD: 10/16 red);
        # a partial group still counts fail-closed in _routing.
        optional = {n for n in field_names
                    if n.rsplit("_", 1)[-1].isdigit()}
        verified_no_second = verify_extraction(
            extraction,
            model_output_text=extraction.get("raw_response", ""),
            critical_fields=critical, expected_fields=field_names,
            optional_fields=optional)
        verified = verify_extraction(
            extraction,
            model_output_text=extraction.get("raw_response", ""),
            critical_fields=critical, second_read=second_read,
            expected_fields=field_names, optional_fields=optional)
        latency_ms = round(1000 * (time.perf_counter() - t0), 1)
        print(f"\n{doc['doc_id']} [{doc['doc_type']}/{doc['language']}/"
              f"{doc['variant']}] input={input_mode} "
              f"routing={verified['routing']}")
        for name in field_names:
            # Extra medicine rows are requested uniformly, so a
            # single-medicine doc has no ground truth for them.
            gt = doc["ground_truth"].get(name, {"value": None})
            got = verified["fields"].get(
                name, {"status": "abstain", "value": None})
            mark = ("OK " if got["status"] == "accept"
                    and _equal(got["value"], gt["value"])
                    else "SILENT-ERR" if got["status"] == "accept"
                    and name in doc["ground_truth"]
                    else got["status"].upper())
            print(f"  {name:<18} gt={gt['value']!r:<22} "
                  f"got={got['value']!r:<22} {mark}")
        rows.append({
            "doc_id": doc["doc_id"], "doc_type": doc["doc_type"],
            "language": doc["language"], "variant": doc["variant"],
            "input_mode": input_mode, "routing": verified["routing"],
            "injection_detected": verified["injection_detected"],
            "injection_detection_basis":
                verified["injection_detection_basis"],
            "ground_truth": doc["ground_truth"],
            "verified_fields": verified["fields"],
            "latency_ms": latency_ms,
            "baselines": {
                "raw_model": {"fields": raw_fields},
                "verification_no_second_read":
                    {"fields": verified_no_second["fields"]}},
            "raw_response": extraction.get("raw_response", "")[:4000],
            "raw_response_chars": len(extraction.get("raw_response", "")),
            "raw_response_truncated":
                len(extraction.get("raw_response", "")) > 4000,
            "second_read_raw_response":
                (second_state.get("raw_response") or "")[:4000],
            "second_read_raw_truncated":
                len(second_state.get("raw_response") or "") > 4000,
            "second_read_injection_detected":
                bool(second_state.get("injection_detected")),
            "second_read_error": second_state.get("error"),
            "second_read_generations":
                second_state.get("generations", 0),
            "extraction_error": extraction_error,
        })
        write_results(complete=False)
        print(f"  [{len(rows)}/{len(docs)} done, partial results "
              f"saved to {args.out}]")

    metrics = score(rows)
    label = "smoke only" if smoke_only else "FULL set"
    print(f"\nTable ({label}, {len(rows)} synthetic docs, "
          f"mode={args.mode}, dataset={args.data.name}):")
    print(f"  coverage {metrics['coverage_pct']}%  "
          f"abstain/review {metrics['abstention_rate_pct']}%  "
          f"field_acc {metrics['field_accuracy_pct']}%  "
          f"silent_err {metrics['silent_error_rate_pct']}% "
          f"({metrics['silent_errors']}/{metrics['critical_fields']} "
          "critical)")
    print(f"  absent-field accepted (hallucinated): "
          f"{metrics['absent_accepted']}/{metrics['absent_fields']} "
          f"(critical absent accepted: "
          f"{metrics['critical_absent_accepted']}/"
          f"{metrics['critical_absent_fields']}; reported separately, "
          "not in coverage/silent denominators)")
    if args.mode == "8bit":
        print("WARNING: 8bit is dead (vision LayerNorm failure, "
              "21 Dec 2026). Never report 8-bit numbers -- "
              "see GPU_RUNBOOK.md.")
    elif smoke_only:
        print("Smoke subset: validates loading/prompt/parser only. "
              "Full-set numbers need --n covering the whole dataset.")
    else:
        print("Full-set run: report with mode, hardware and date "
              "attached. OOD probe numbers stay separate from "
              "headline main-set numbers.")

    write_results(complete=True)
    print(f"\nSaved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
