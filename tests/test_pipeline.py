"""Unit and end-to-end offline tests for TrustLens Step 4 pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustlens.checks import extract_citations, run_deterministic_checks
from trustlens.pricing import estimate_cost_usd
from trustlens.retriever import BM25Retriever
from trustlens.runner import replay_records, run_evaluation


def test_bm25_retriever_is_deterministic_and_finds_expected_passages() -> None:
    retriever = BM25Retriever.from_json(ROOT / "corpus" / "passages.json")
    q = "What is the difference between Git and GitHub?"
    r1 = retriever.retrieve(q, top_k=5)
    r2 = retriever.retrieve(q, top_k=5)
    assert [x.passage.id for x in r1] == [x.passage.id for x in r2]
    assert "p003" in [x.passage.id for x in r1]


def test_deterministic_checks_catch_invalid_citation_and_retrieval_miss() -> None:
    assert extract_citations("See [p009] and [p015] and again [p009].") == ["p009", "p015"]

    res = run_deterministic_checks(
        attempt_status="completed",
        answer="Use a fork [p999].",
        expected_behavior="answer",
        supporting_passage_ids=["p009", "p010"],
        retrieved_ids=["p009", "p001"],
    )
    assert not res["deterministic_pass"]
    assert "INVALID_CITATION_ID" in res["reason_codes"]
    assert "RETRIEVAL_MISS" in res["reason_codes"]
    assert res["invalid_citations"] == ["p999"]
    assert res["missing_supporting_ids"] == ["p010"]
    assert res["retrieval_recall"] == 0.5


def test_cost_estimation_handles_cache_and_missing_usage() -> None:
    assert estimate_cost_usd("deepseek-chat", None, 100) is None
    cost = estimate_cost_usd("deepseek-chat", 1000, 500, cached_tokens=500)
    assert cost is not None and cost > 0


def test_dry_run_end_to_end_and_deterministic_replay(tmp_path: Path) -> None:
    out_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=ROOT / "corpus" / "passages.json",
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=60,
        max_retries=1,
        timeout_s=10.0,
        limit=None,
        run_id="test_dryrun",
    )
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_expected_records"] == 60
    assert manifest["total_completed_records"] == 60
    assert manifest["incomplete"] is False
    assert (out_dir / "comparison_summary.md").exists()
    assert replay_records(out_dir / "records.jsonl") is True


def test_budget_cap_marks_run_incomplete(tmp_path: Path) -> None:
    out_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=ROOT / "corpus" / "passages.json",
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=4,
        max_retries=0,
        timeout_s=10.0,
        limit=5,
        run_id="test_budget",
    )
    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["incomplete"] is True
    assert manifest["budget"]["budget_exceeded"] is True
    assert manifest["total_completed_records"] == 4
    assert manifest["total_expected_records"] == 10
