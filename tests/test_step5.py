"""Unit and end-to-end tests for TrustLens Step 5 (Judge, Blind Grader, Calibration)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustlens.blind_grader import export_blind_artifacts, import_csv_labels
from trustlens.calibrate import compute_binary_axis_metrics, run_calibration
from trustlens.judge import make_cache_key, parse_judge_json, run_judge
from trustlens.runner import run_evaluation


def test_parse_judge_json_handles_fences_and_uncertain_flag() -> None:
    raw = """Here is my evaluation:
```json
{
  "behavior_verdict": "pass",
  "correctness_verdict": "uncertain",
  "groundedness_verdict": "pass",
  "failure_attribution": "uncertain",
  "evidence_excerpt": "Passage p009 supports the main point, but edge case is ambiguous.",
  "uncertain_reason": ""
}
```
"""
    parsed = parse_judge_json(raw)
    assert parsed["behavior_verdict"] == "pass"
    assert parsed["correctness_verdict"] == "uncertain"
    assert parsed["uncertain_flag"] is True
    assert parsed["uncertain_reason"] != ""


def test_cache_key_changes_when_model_or_rubric_changes() -> None:
    k1 = make_cache_key(
        judge_model="deepseek-reasoner",
        rubric_version="rubric_v1",
        case_id="pilot_001",
        target_version="v1_baseline",
        retrieved_ids=["p005"],
        answer="Yes.",
    )
    k2 = make_cache_key(
        judge_model="deepseek-reasoner",
        rubric_version="rubric_v2",
        case_id="pilot_001",
        target_version="v1_baseline",
        retrieved_ids=["p005"],
        answer="Yes.",
    )
    k3 = make_cache_key(
        judge_model="deepseek-chat",
        rubric_version="rubric_v1",
        case_id="pilot_001",
        target_version="v1_baseline",
        retrieved_ids=["p005"],
        answer="Yes.",
    )
    assert k1 != k2
    assert k1 != k3


def test_cohens_kappa_and_confusion_counts() -> None:
    # 4 TP (both fail), 1 FN (missed fail), 1 FP (false alarm), 4 TN (both pass)
    # p_o = 8/10 = 0.8; p_h_fail = 0.5, p_j_fail = 0.5 => p_e = 0.5 => kappa = 0.6
    pairs = [
        ("fail", "fail"),
        ("fail", "fail"),
        ("fail", "fail"),
        ("fail", "fail"),
        ("fail", "pass"),
        ("pass", "fail"),
        ("pass", "pass"),
        ("pass", "pass"),
        ("pass", "pass"),
        ("pass", "pass"),
        ("not_applicable", "not_applicable"),
        ("pass", "uncertain"),
    ]
    m = compute_binary_axis_metrics(pairs)
    assert m["n_binary_evaluated"] == 10
    assert m["excluded_not_applicable"] == 1
    assert m["excluded_uncertain_judge"] == 1
    assert m["confusion_counts"] == {
        "tp_both_fail": 4,
        "fn_missed_failure": 1,
        "fp_false_alarm": 1,
        "tn_both_pass": 4,
    }
    assert m["raw_agreement"] == 0.8
    assert m["cohens_kappa"] == 0.6
    assert m["failure_recall"] == 0.8
    assert m["meets_provisional_kappa_060"] is True


def test_end_to_end_judge_blind_export_and_calibration(tmp_path: Path) -> None:
    run_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=ROOT / "corpus" / "passages.json",
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=60,
        max_retries=0,
        timeout_s=10.0,
        limit=None,
        run_id="e2e_step5",
    )

    # 1. Dry-run judge + cache hit verification
    run_judge(run_dir=run_dir, corpus_path=ROOT / "corpus" / "passages.json", dry_run=True)
    m1 = json.loads((run_dir / "judge_manifest.json").read_text(encoding="utf-8"))
    assert m1["total_completed"] == 60
    assert m1["incomplete"] is False
    assert m1["cache_hits"] == 0

    run_judge(run_dir=run_dir, corpus_path=ROOT / "corpus" / "passages.json", dry_run=True)
    m2 = json.loads((run_dir / "judge_manifest.json").read_text(encoding="utf-8"))
    assert m2["cache_hits"] == 60

    # 2. Blind slice stratification & ZERO version leakage in CSV
    key_path, csv_path = export_blind_artifacts(
        run_dir=run_dir, corpus_path=ROOT / "corpus" / "passages.json", seed=42
    )
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    assert key_data["slice_size"] == 18
    v_counts = {}
    b_counts = {}
    for item in key_data["items"]:
        v_counts[item["target_version"]] = v_counts.get(item["target_version"], 0) + 1
        b_counts[item["expected_behavior"]] = b_counts.get(item["expected_behavior"], 0) + 1
    assert v_counts == {"v1_baseline": 9, "v2_candidate": 9}
    assert b_counts == {"answer": 8, "clarify": 5, "abstain": 5}

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "v1_baseline" not in csv_text
    assert "v2_candidate" not in csv_text

    # 3. Simulate human filling the CSV and run calibration
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
    for idx, row in enumerate(rows):
        row["human_behavior"] = "fail" if idx % 4 == 0 else "pass"
        row["human_correctness"] = (
            "not_applicable"
            if row["expected_behavior"] == "abstain" and row["human_behavior"] == "pass"
            else ("fail" if idx % 3 == 0 else "pass")
        )
        row["human_groundedness"] = "fail" if idx % 5 == 0 else "pass"
        row["human_note"] = f"test note {idx}"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    imported = import_csv_labels(run_dir=run_dir, csv_path=csv_path, reviewer="Test Human")
    assert imported == 18

    report_path = run_calibration(
        run_dir=run_dir,
        corpus_path=ROOT / "corpus" / "passages.json",
        report_out=tmp_path / "evidence_report.md",
    )
    cal = json.loads((run_dir / "calibration_report.json").read_text(encoding="utf-8"))
    assert cal["human_labeled_count"] == 18
    assert "behavior_verdict" in cal["axis_metrics"]
    assert cal["caught_regressions_count"] >= 3
    assert report_path.exists()
    assert "Evaluation Evidence Report" in report_path.read_text(encoding="utf-8")
