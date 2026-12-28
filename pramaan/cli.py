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
  python -m pramaan batch --input extractions.jsonl --out report.json
  python -m pramaan serve --port 8080
  cat extraction.json | python -m pramaan verify --input - --out verified.json
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import sys
from collections import Counter
from pathlib import Path

from .generator import FIELD_SPECS
from .verify import detect_injection, evidence_supports_value, verify_extraction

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
        # Force UTF-8 encoding for stdout to handle Devanagari characters
        try:
            sys.stdout.buffer.write(text.encode("utf-8"))
        except AttributeError:
            # Fallback if buffer is not available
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
        verified, code = _verify_payload(
            extraction, second_read, args.lang, args.critical_fields)
        _write_json(verified, args.out)
        return code
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"pramaan verify error: {exc}\n")
        return EXIT_ERROR



def _cmd_check_injection(args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.text == "-" else args.text
    flagged = detect_injection(text)
    _write_json({"injection_detected": flagged}, None)
    return EXIT_RED if flagged else EXIT_GREEN


def _cmd_example(args: argparse.Namespace) -> int:
    _write_json(EXAMPLE_EXTRACTION, args.out)
    return EXIT_GREEN


def _saved_reader(primary: dict, second: dict):
    if not isinstance(second, dict) or not isinstance(second.get("fields"), dict):
        raise ValueError("Second read must be an extraction with a fields object.")
    for key in ("doc_type", "doc_id"):
        if second.get(key) != primary.get(key):
            raise ValueError(f"Second read must match the primary {key}.")
    fields = second["fields"]
    evidence = [str(entry.get("evidence_text", "")) for entry in fields.values()
                if isinstance(entry, dict)]
    flagged = detect_injection("\n".join([str(second.get("raw_response", "")), *evidence]))

    def read(doc_id, name, current_value):
        entry = fields.get(name)
        if flagged or not isinstance(entry, dict) or entry.get("value") is None:
            return None
        status = entry.get("model_status", entry.get("status"))
        confidence = entry.get("confidence")
        if status not in ("accept", "review", "abstain"):
            status = "review"
        if status == "accept" and (
            type(confidence) not in (float, int) or not 0.6 <= confidence <= 1
            or not evidence_supports_value(name, entry["value"], str(entry.get("evidence_text") or ""))
        ):
            status = "review"
        return {**entry, "status": status}

    return read


def _verify_payload(extraction: dict, second_read: dict | None = None,
                    lang: str | None = None,
                    critical_override: str | None = None) -> tuple[dict, int]:
    if not isinstance(extraction, dict):
        raise ValueError("Input JSON must be an object.")
    doc_type = extraction.get("doc_type")
    if doc_type not in FIELD_SPECS:
        allowed = ", ".join(sorted(FIELD_SPECS))
        raise ValueError(f"Input JSON must have doc_type in {{{allowed}}}.")
    if "fields" not in extraction or not isinstance(extraction["fields"], dict):
        raise ValueError("Input JSON must have a 'fields' object.")
    critical = _critical_for(doc_type, critical_override)
    # Extract expected field names from FIELD_SPECS for this document type
    # Format: [(field_name, label, is_critical), ...]
    expected_fields = [field_name for field_name, _label, _is_critical in FIELD_SPECS[doc_type]]
    use_lang = lang or extraction.get("language") or "en"
    raw_text = extraction.get("raw_response")
    if second_read is None:
        second_read = extraction.get("second_read")
    verified = verify_extraction(
        extraction,
        critical_fields=critical,
        language=use_lang,
        model_output_text=raw_text if isinstance(raw_text, str) else None,
        second_read=_saved_reader(extraction, second_read) if second_read is not None else None,
        expected_fields=expected_fields,
        ocr_text=extraction.get("ocr_text") if isinstance(extraction.get("ocr_text"), str) else None,
        image_path=extraction.get("image_path") if isinstance(extraction.get("image_path"), str) else None,
    )
    routing = verified.get("routing", "red")
    code = ROUTING_EXIT_CODES.get(routing, EXIT_RED)
    verified["gate_exit_code"] = code
    return verified, code


def _load_batch_inputs(target: Path) -> list[dict]:
    if target.is_dir():
        records = []
        for p in sorted(target.glob("*.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                records.append(obj)
        return records
    raw = target.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if target.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    obj = json.loads(raw)
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        return [obj]
    raise ValueError("Batch input must be a .jsonl file, JSON array/object, or directory of .json files.")


def batch_verify(records: list[dict], lang: str | None = None,
                 critical_override: str | None = None) -> tuple[dict, int]:
    routing_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    results = []
    errors = []
    worst_code = EXIT_GREEN
    for idx, rec in enumerate(records):
        try:
            out, code = _verify_payload(rec, lang=lang, critical_override=critical_override)
            results.append(out)
            routing_counts[out.get("routing", "red")] += 1
            for f in (out.get("fields") or {}).values():
                status_counts[f.get("status", "abstain")] += 1
            if code > worst_code:
                worst_code = code
        except ValueError as exc:
            errors.append({"index": idx, "doc_id": rec.get("doc_id") if isinstance(rec, dict) else None, "error": str(exc)})
            worst_code = EXIT_ERROR
    summary = {
        "documents": len(records),
        "verified": len(results),
        "errors_count": len(errors),
        "routing": {"green": routing_counts["green"], "amber": routing_counts["amber"], "red": routing_counts["red"]},
        "field_statuses": {"accept": status_counts["accept"], "review": status_counts["review"], "abstain": status_counts["abstain"]},
        "injections_detected": sum(1 for r in results if r.get("injection_detected")),
        "gate_exit_code": worst_code,
        "errors": errors,
        "results": results,
    }
    return summary, worst_code


def _cmd_batch(args: argparse.Namespace) -> int:
    try:
        records = _load_batch_inputs(Path(args.input))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        sys.stderr.write(f"pramaan batch error: {exc}\n")
        return EXIT_ERROR
    summary, code = batch_verify(records, lang=args.lang, critical_override=args.critical_fields)
    if args.out:
        _write_json(summary, args.out)
    compact = {k: v for k, v in summary.items() if k != "results"}
    _write_json(compact, None)
    return code


def make_server(host: str = "127.0.0.1", port: int = 8080,
                static_root: Path | None = None) -> http.server.ThreadingHTTPServer:
    root = (static_root or Path.cwd()).resolve()

    class PramaanHandler(http.server.SimpleHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(body)

        def _read_body_json(self) -> dict:
            length = int(self.headers.get("Content-Length") or "0")
            if length > 10 * 1024 * 1024:
                raise ValueError("Payload too large (>10 MB).")
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            return json.loads(raw)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._send_json({"ok": True}, 200)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/health":
                self._send_json({
                    "status": "ok",
                    "engine": "pramaan.verify.verify_extraction (full Python ruleset)",
                    "endpoints": ["/api/health", "/api/verify", "/api/batch", "/api/check-injection"],
                }, 200)
                return
            if self.path in ("/", ""):
                self.send_response(302)
                self.send_header("Location", "/demo/")
                self.end_headers()
                return
            super().do_GET()

        def do_POST(self) -> None:  # noqa: N802
            try:
                body = self._read_body_json()
                if self.path == "/api/verify":
                    second = body.get("second_read") if isinstance(body, dict) else None
                    out, _code = _verify_payload(body, second_read=second)
                    self._send_json(out, 200)
                    return
                if self.path == "/api/batch":
                    recs = body.get("documents") if isinstance(body, dict) else body
                    if not isinstance(recs, list):
                        raise ValueError("POST /api/batch expects a JSON array or {'documents': [...]}.")
                    summary, _code = batch_verify(recs)
                    self._send_json(summary, 200)
                    return
                if self.path == "/api/check-injection":
                    text = body.get("text", "") if isinstance(body, dict) else ""
                    self._send_json({"injection_detected": detect_injection(str(text))}, 200)
                    return
                self._send_json({"error": f"Unknown endpoint: {self.path}"}, 404)
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json({"error": str(exc), "gate_exit_code": EXIT_ERROR}, 400)

        def log_message(self, fmt: str, *args) -> None:
            sys.stderr.write(f"[pramaan serve] {self.address_string()} - {fmt % args}\n")

    handler = functools.partial(PramaanHandler, directory=str(root))
    return http.server.ThreadingHTTPServer((host, port), handler)


def _cmd_serve(args: argparse.Namespace) -> int:
    root = Path(args.root).resolve()
    server = make_server(args.host, args.port, static_root=root)
    print(f"Pramaan live server running at http://{args.host}:{args.port}/demo/")
    print(f"  Full Python API: http://{args.host}:{args.port}/api/verify")
    print(f"  Batch endpoint:  http://{args.host}:{args.port}/api/batch")
    print(f"  Health check:    http://{args.host}:{args.port}/api/health")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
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

    p_batch = sub.add_parser(
        "batch",
        help="Verify a .jsonl file, JSON array, or directory of .json extractions automatically.",
    )
    p_batch.add_argument("--input", required=True, help="Path to .jsonl, .json, or folder of .json files.")
    p_batch.add_argument("--lang", default=None, help="Optional message language override (en, hi, mr).")
    p_batch.add_argument("--critical-fields", default=None, help="Comma-separated override of critical field names.")
    p_batch.add_argument("--out", default=None, help="Optional path to save full batch report JSON.")
    p_batch.set_defaults(func=_cmd_batch)

    p_serve = sub.add_parser(
        "serve",
        help="Start local web UI + full Python /api/verify HTTP server (zero GPU, stdlib-only).",
    )
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)
    p_serve.add_argument("--root", default=".", help="Static root directory containing demo/.")
    p_serve.set_defaults(func=_cmd_serve)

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
    # Windows consoles default to a legacy code page; every payload we
    # read or print may contain Devanagari evidence text. Force UTF-8 so
    # piped CLI usage cannot fail with UnicodeEncode/DecodeError.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError, OSError):
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
