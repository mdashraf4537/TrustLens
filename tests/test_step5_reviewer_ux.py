"""Tests for TrustLens Phase A — Step 5 multi-reviewer blinding, raw human agreement,
explicit human decision log (with stale-after-rerun detection), and compact case inspector.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustlens.blind_grader import (
    compute_human_agreement,
    export_blind_artifacts,
    import_csv_labels,
    load_existing_labels,
)
from trustlens.calibrate import run_calibration
from trustlens.judge import run_judge
from trustlens.reviewer import (
    build_case_views,
    export_html_review_view,
    format_case_text,
    format_queue_text,
    load_decisions,
    record_explicit_decision,
)
from trustlens.runner import load_jsonl, run_evaluation


def _fill_csv(csv_path: Path, out_path: Path, flip_first_row: bool = False) -> Path:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
    for idx, row in enumerate(rows):
        beh = "fail" if (idx == 0 and flip_first_row) else ("fail" if idx % 5 == 0 else "pass")
        corr = (
            "not_applicable"
            if row["expected_behavior"] == "abstain" and beh == "pass"
            else ("fail" if idx % 4 == 0 else "pass")
        )
        grnd = "fail" if (idx == 1 and flip_first_row) else ("fail" if idx % 6 == 0 else "pass")
        row["human_behavior"] = beh
        row["human_correctness"] = corr
        row["human_groundedness"] = grnd
        row["human_note"] = f"reviewer note row {idx} (flip={flip_first_row})"
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def test_two_reviewers_do_not_overwrite_and_raw_agreement_is_preserved(tmp_path: Path) -> None:
    corpus_path = ROOT / "corpus" / "passages.json"
    run_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=corpus_path,
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=60,
        max_retries=0,
        timeout_s=10.0,
        limit=None,
        run_id="two_reviewer_test",
    )
    run_judge(run_dir=run_dir, corpus_path=corpus_path, dry_run=True, max_requests=60)

    # Export 30-output slice (verifies scaling beyond 18 + full passage text + zero version leakage).
    key_path, csv_path = export_blind_artifacts(
        run_dir=run_dir, corpus_path=corpus_path, seed=42, slice_size=30
    )
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    assert key_data["slice_size"] == 30
    assert key_data["run_id"] == "two_reviewer_test"

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "v1_baseline" not in csv_text
    assert "v2_candidate" not in csv_text
    assert "retrieved_passages_full" in csv_text

    csv_ashraf = _fill_csv(csv_path, tmp_path / "ashraf.csv", flip_first_row=False)
    csv_taher = _fill_csv(csv_path, tmp_path / "taher.csv", flip_first_row=True)

    assert import_csv_labels(run_dir=run_dir, csv_path=csv_ashraf, reviewer="Md Ashraf") == 30
    assert import_csv_labels(run_dir=run_dir, csv_path=csv_taher, reviewer="Md Taher") == 30

    # Both reviewers' 30 labels must survive independently (60 total rows, zero overwrites).
    all_labels = load_existing_labels(run_dir / "human_labels.jsonl")
    assert len(all_labels) == 60
    assert sum(1 for (_, rev) in all_labels if rev == "Md Ashraf") == 30
    assert sum(1 for (_, rev) in all_labels if rev == "Md Taher") == 30

    agreement = compute_human_agreement(run_dir)
    assert agreement["overlap_count"] == 30
    assert agreement["reviewers"] == ["Md Ashraf", "Md Taher"]
    assert agreement["disagreements_count"] >= 1
    assert (run_dir / "human_agreement.json").exists()

    # Calibration must preserve raw human-human agreement AND avoid double-counting denominator.
    report_path = run_calibration(
        run_dir=run_dir,
        corpus_path=corpus_path,
        report_out=tmp_path / "evidence.md",
    )
    cal = json.loads((run_dir / "calibration_report.json").read_text(encoding="utf-8"))
    assert cal["human_labeled_count"] == 30
    assert cal["raw_human_label_rows_total"] == 60
    assert cal["inter_annotator_agreement"]["overlap_count"] == 30
    assert "Raw Human-Human Agreement Before Adjudication" in report_path.read_text(encoding="utf-8")


def test_case_inspector_prioritizes_issues_and_tracks_decision_history_and_staleness(
    tmp_path: Path,
) -> None:
    corpus_path = ROOT / "corpus" / "passages.json"
    # 5 cases x 2 versions = 10 records; cap at 7 -> 7 completed, 3 skipped (incomplete cases at top!)
    run_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=corpus_path,
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=7,
        max_retries=0,
        timeout_s=10.0,
        limit=5,
        run_id="inspector_ux_test",
    )
    run_judge(run_dir=run_dir, corpus_path=corpus_path, dry_run=True, max_requests=10)

    views = build_case_views(run_dir=run_dir, corpus_path=corpus_path)
    assert len(views) == 5
    # Missing target outputs MUST appear at the top before substantive regressions/passing cases.
    assert views[0]["issue_type"] == "MISSING_TARGET_OUTPUT"
    assert views[0]["review_status"] == "UNRESOLVED"

    # pilot_003 should be a substantive regression with full passage text for p002 included.
    p003 = [v for v in views if v["case_id"] == "pilot_003"][0]
    assert p003["issue_type"] in ("SUBSTANTIVE_REGRESSION", "DISPUTED_OR_UNCERTAIN")
    assert "p002" in p003["passages_full"]
    assert p003["passages_full"]["p002"]["is_supporting"] is True
    assert p003["passages_full"]["p002"]["baseline_rank"] is not None
    assert p003["passages_full"]["p002"]["candidate_rank"] is None
    assert len(p003["passages_full"]["p002"]["text"]) > 250  # full passage, not clipped snippet

    # Record explicit decision #1 -> status becomes RESOLVED, preserving original judge snapshot.
    d1 = record_explicit_decision(
        run_dir=run_dir,
        case_id="pilot_003",
        reviewer="Md Taher",
        decision="confirm_regression",
        action_owner="retrieval",
        reason="Candidate top_k=2 dropped supporting passage p002 from rank 3.",
        corpus_path=corpus_path,
    )
    assert d1["decision_id"] == "dec_0001"
    assert d1["supersedes_decision_id"] is None
    assert "v2_candidate" in d1["original_judge_snapshot"]

    # Record explicit decision #2 -> append-only history retains both decisions.
    d2 = record_explicit_decision(
        run_dir=run_dir,
        case_id="pilot_003",
        reviewer="Md Ashraf",
        decision="override_fail",
        action_owner="retrieval",
        reason="Confirmed after inspecting full p002 text; increase top_k.",
        corpus_path=corpus_path,
    )
    assert d2["decision_id"] == "dec_0002"
    assert d2["supersedes_decision_id"] == "dec_0001"
    assert len(load_decisions(run_dir)) == 2

    views_after_dec = build_case_views(run_dir=run_dir, corpus_path=corpus_path)
    p003_resolved = [v for v in views_after_dec if v["case_id"] == "pilot_003"][0]
    assert p003_resolved["review_status"] == "RESOLVED"
    assert len(p003_resolved["decision_history"]) == 2

    # Format single-case CLI view and export compact local HTML page.
    text_view = format_case_text(p003_resolved)
    assert "FULL PASSAGE TEXT" in text_view
    assert "dec_0001" in text_view and "dec_0002" in text_view
    assert "TrustLens Review Queue" in format_queue_text(views_after_dec)

    html_path = export_html_review_view(run_dir=run_dir, corpus_path=corpus_path)
    assert html_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    assert "pilot_003" in html_text
    assert "MISSING_TARGET_OUTPUT" in html_text
    assert "dec_0002" in html_text

    # Simulate a rerun that changes pilot_003's candidate answer -> decision becomes STALE/UNRESOLVED!
    recs = load_jsonl(run_dir / "records.jsonl")
    for r in recs:
        if r["case_id"] == "pilot_003" and r["target_version"] == "v2_candidate":
            r["answer"] = "Updated candidate answer after rerun."
    (run_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in recs) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    views_after_rerun = build_case_views(run_dir=run_dir, corpus_path=corpus_path)
    p003_stale = [v for v in views_after_rerun if v["case_id"] == "pilot_003"][0]
    assert p003_stale["review_status"] == "STALE_DECISION_NEEDS_REVIEW"
    assert len(p003_stale["decision_history"]) == 2  # prior decisions preserved!
