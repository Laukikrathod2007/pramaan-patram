"""Pramaan plug-and-play Safety Gate CLI.

Turns Pramaan's verification layer into a drop-in, zero-GPU, stdlib-only
CLI gate that any document-extraction pipeline (Patram 1.5, another VLM,
or OCR engine) can call immediately.

Exit codes for ``verify``:
  0  green  - all checked fields accepted
  1  amber  - one or more fields routed to human review
  2  red    - critical abstain or prompt injection detected (blocked)
  3  error  - invalid JSON, missing required fields, or I/O error

Usage:
  python -m pramaan example
  python -m pramaan verify --input extraction.json --lang hi
  cat extraction.json | python -m pramaan verify --input - --out verified.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .generator import FIELD_SPECS
from .verify import detect_injection, verify_extraction

EXIT_GREEN = 0
EXIT_AMBER = 1
EXIT_RED = 2
EXIT_ERROR = 3

ROUTING_EXIT_CODES = {
    "green": EXIT_GREEN,
    "amber": EXIT_AMBER,
    "red": EXIT_RED,
}

EXAMPLE_EXTRACTION = {
    "doc_id": "demo-rx-01",
    "doc_type": "prescription",
    "language": "hi",
    "raw_response": "Metformin 500 mg 1-0-1",
    "fields": {
        "patient_code": {
            "value": "SYN-DEMO-01",
            "status": "accept",
            "confidence": 0.99,
            "evidence_text": "रोगी कोड: SYN-DEMO-01",
        },
        "medicine": {
            "value": "Metformin",
            "status": "accept",
            "confidence": 0.99,
            "evidence_text": "दवा: Metformin",
        },
        "dose_amount": {
            "value": 500,
            "status": "accept",
            "confidence": 0.99,
            "evidence_text": "खुराक: 500 mg",
        },
        "dose_unit": {
            "value": "mg",
            "status": "accept",
            "confidence": 0.99,
            "evidence_text": "खुराक: 500 mg",
        },
        "frequency": {
            "value": "1-0-1",
            "status": "accept",
            "confidence": 0.99,
            "evidence_text": "आवृत्ति: 1-0-1",
        },
        "duration_days": {
            "value": 30,
            "status": "accept",
            "confidence": 0.99,
            "evidence_text": "अवधि: 30 days",
        },
        "prescription_date": {
            "value": "2026-12-20",
            "status": "accept",
            "confidence": 0.99,
            "evidence_text": "तिथि: 2026-12-20",
        },
    },
}


def _read_json(source: str) -> dict:
    if source == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(source).read_text(encoding="utf-8")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Input JSON must be an object.")
    if "doc_type" not in obj or obj["doc_type"] not in FIELD_SPECS:
        allowed = ", ".join(sorted(FIELD_SPECS))
        raise ValueError(f"Input JSON must have doc_type in {{{allowed}}}.")
    if "fields" not in obj or not isinstance(obj["fields"], dict):
        raise ValueError("Input JSON must have a 'fields' object.")
    return obj


def _write_json(obj: dict, out_path: str | None) -> None:
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _critical_for(doc_type: str, override: str | None) -> set[str]:
    if override:
        return {name.strip() for name in override.split(",") if name.strip()}
    return {
        name for name, _label, is_critical in FIELD_SPECS[doc_type]
        if is_critical
    }


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        extraction = _read_json(args.input)
        second_read = _read_json(args.second_read) if args.second_read else None
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        sys.stderr.write(f"pramaan verify error: {exc}\n")
        return EXIT_ERROR

    doc_type = extraction["doc_type"]
    critical = _critical_for(doc_type, args.critical_fields)
    lang = args.lang or extraction.get("language") or "en"
    raw_text = extraction.get("raw_response")

    verified = verify_extraction(
        extraction,
        critical_fields=critical,
        language=lang,
        model_output_text=raw_text if isinstance(raw_text, str) else None,
        second_read=second_read,
    )
    routing = verified.get("routing", "red")
    code = ROUTING_EXIT_CODES.get(routing, EXIT_RED)
    verified["gate_exit_code"] = code
    _write_json(verified, args.out)
    return code


def _cmd_check_injection(args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.text == "-" else args.text
    flagged = detect_injection(text)
    _write_json({"injection_detected": flagged}, None)
    return EXIT_RED if flagged else EXIT_GREEN


def _cmd_example(args: argparse.Namespace) -> int:
    _write_json(EXAMPLE_EXTRACTION, args.out)
    return EXIT_GREEN


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pramaan",
        description="Pramaan — plug-and-play verification safety gate for document AI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser(
        "verify",
        help="Verify an extracted document JSON and exit 0=green, 1=amber, 2=red.",
    )
    p_verify.add_argument(
        "--input", required=True,
        help="Path to extraction JSON, or '-' to read from stdin.",
    )
    p_verify.add_argument(
        "--second-read", default=None,
        help="Optional path to blind second-read extraction JSON.",
    )
    p_verify.add_argument(
        "--lang", default=None,
        help="Message language (en, hi, mr). Defaults to extraction['language'] or 'en'.",
    )
    p_verify.add_argument(
        "--critical-fields", default=None,
        help="Comma-separated override of critical field names.",
    )
    p_verify.add_argument(
        "--out", default=None,
        help="Output path for verified JSON (defaults to stdout).",
    )
    p_verify.set_defaults(func=_cmd_verify)

    p_inj = sub.add_parser(
        "check-injection",
        help="Scan a text snippet for known prompt-injection patterns (exit 0=clean, 2=flagged).",
    )
    p_inj.add_argument(
        "--text", required=True,
        help="Text to scan, or '-' to read from stdin.",
    )
    p_inj.set_defaults(func=_cmd_check_injection)

    p_ex = sub.add_parser(
        "example",
        help="Print a valid synthetic extraction JSON ready to pipe into 'verify'.",
    )
    p_ex.add_argument("--out", default=None, help="Optional file path to write the example JSON.")
    p_ex.set_defaults(func=_cmd_example)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
