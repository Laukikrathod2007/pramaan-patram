"""Re-score saved Patram field decisions against the shipped synthetic labels."""
import json
from pathlib import Path
from ledger_check import audit

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "audit_artifacts"


def keyed_rows(path):
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["doc_id"]
        if key in records:
            raise ValueError(f"Duplicate {key} in {path.name}")
        records[key] = row
    return records


def replay(dataset, decisions, expected, subset=None):
    labels = keyed_rows(ROOT / "data" / dataset)
    saved = keyed_rows(ARTIFACTS / decisions)
    if subset is not None:
        labels = {doc_id: doc for doc_id, doc in labels.items()
                  if doc.get("variant") == subset}
    if labels.keys() != saved.keys() and subset is None:
        raise ValueError(f"Document inventory mismatch in {decisions}")
    if subset is None and len(labels) != expected["documents"]:
        raise ValueError(f"Document inventory mismatch in {decisions}")
    if subset is not None and not labels:
        print(f"\n{dataset}: no '{subset}' documents in this set; subset skipped")
        return
    title = f"{dataset}" if subset is None else f"{dataset} · {subset} subset ({len(labels)} documents)"
    print(f"\n{title}")
    print(f"{'Stage':29} {'Coverage':>10} {'Accepted correct':>18} {'Critical silent':>17}")
    scores = None
    for stage in ("raw_model", "verification_no_second_read", "verified"):
        rows = []
        for doc_id, doc in labels.items():
            prediction = saved[doc_id]
            rows.append({
                "doc_id": doc_id, "doc_type": doc["doc_type"],
                "ground_truth": doc["ground_truth"],
                "verified_fields": prediction[stage],
                "routing": prediction["routing"], "injection_detected": prediction["injection_detected"],
            })
        scores = audit({"rows": rows})
        if scores["errors"]:
            raise ValueError(scores["errors"])
        if subset is None and stage == "verified" and scores != expected:
            changed = [key for key in scores if scores[key] != expected.get(key)]
            raise ValueError(f"Published ledger mismatch for {decisions}: {changed}")
        correct = f"{scores['correct_accepted']}/{scores['accepted']}"
        silent = f"{scores['silent_errors']}/{scores['critical_fields']}"
        print(f"{stage:29} {scores['coverage_pct']:9.1f}% {correct:>18} {silent:>17}")
    for miss in scores["buckets"]["critical_silent"]:
        print(f"  {miss['doc_id']} {miss['field']}: labelled {miss['expected']}, accepted {miss['got']}")


if __name__ == "__main__":
    summary = json.loads((ARTIFACTS / "verified_run_summary.json").read_text(encoding="utf-8"))
    print("Scoring the saved 22 Dec Kaggle V2 predictions (no model inference).")
    replay("documents.jsonl", "main_decisions.jsonl", summary["main_84"]["ledger"])
    replay("ood_documents.jsonl", "ood_decisions.jsonl", summary["ood_16_seen_dev_separate"]["ledger"])
    replay("documents.jsonl", "main_decisions.jsonl", None, subset="handwriting_style")
    replay("ood_documents.jsonl", "ood_decisions.jsonl", None, subset="handwriting_style")
