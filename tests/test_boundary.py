"""Tests for TrustLens Phase A — Step 1 split-boundary enforcement & line-ending policy."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustlens.boundary import (
    BoundaryViolationError,
    resolve_split_policy,
    sha256_lf_file,
    sha256_raw_file,
)
from trustlens.judge import run_judge
from trustlens.retriever import BM25Retriever
from trustlens.runner import load_jsonl, main as runner_main, run_evaluation


def test_frozen_inputs_use_lf_and_match_corpus_manifest_hash() -> None:
    passages_path = ROOT / "corpus" / "passages.json"
    manifest_path = ROOT / "corpus" / "corpus_manifest.json"
    pilot_path = ROOT / "data" / "pilot_v1.jsonl"

    assert b"\r\n" not in passages_path.read_bytes()
    assert b"\r\n" not in manifest_path.read_bytes()
    assert b"\r\n" not in pilot_path.read_bytes()
    for raw_md in sorted((ROOT / "corpus" / "raw").glob("*.md")):
        assert b"\r\n" not in raw_md.read_bytes(), f"CRLF found in {raw_md.name}"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha = manifest["chunking"]["passages_sha256"]
    assert sha256_raw_file(passages_path) == expected_sha
    assert sha256_lf_file(passages_path) == expected_sha


def test_pilot_only_retriever_never_returns_held_out_passages() -> None:
    corpus_path = ROOT / "corpus" / "passages.json"
    pilot_retriever = BM25Retriever.from_json(corpus_path, allowed_splits=["pilot"])
    held_out_retriever = BM25Retriever.from_json(corpus_path, allowed_splits=["held_out"])

    assert len(pilot_retriever.passages) == 32
    assert len(held_out_retriever.passages) == 56
    assert set(pilot_retriever.active_passage_ids).isdisjoint(
        set(held_out_retriever.active_passage_ids)
    )

    # Query directly targeting reserved Issues & Projects terminology.
    hits = pilot_retriever.retrieve(
        "How do I create a GitHub issue, add sub-issues, and copy a GitHub project?",
        top_k=5,
    )
    assert len(hits) == 5
    for hit in hits:
        assert hit.passage.split == "pilot"
        assert hit.passage.id not in set(held_out_retriever.active_passage_ids)


def test_reserved_supporting_passage_fails_validation_before_any_model_call(
    tmp_path: Path,
) -> None:
    bad_dataset = tmp_path / "pilot_bad_passage.jsonl"
    bad_case = {
        "case_id": "pilot_leak_001",
        "topic": "github_basics",
        "question": "Can I use a reserved issue passage?",
        "expected_behavior": "answer",
        "supporting_passage_ids": ["p050"],  # reserved held_out passage
        "required_facts": ["Fact from reserved passage."],
    }
    bad_dataset.write_text(json.dumps(bad_case) + "\n", encoding="utf-8", newline="\n")

    with patch("trustlens.runner.TargetAdapter") as mock_adapter:
        with pytest.raises(BoundaryViolationError) as exc_info:
            run_evaluation(
                dataset_path=bad_dataset,
                corpus_path=ROOT / "corpus" / "passages.json",
                runs_dir=tmp_path / "runs",
                versions=["v1_baseline", "v2_candidate"],
                dry_run=True,
                model=None,
                max_requests=10,
                max_retries=0,
                timeout_s=10.0,
                limit=None,
                run_id="should_not_exist",
                split="pilot",
            )
        mock_adapter.assert_not_called()

    assert "p050" in str(exc_info.value)
    assert "held_out" in str(exc_info.value)
    assert not (tmp_path / "runs" / "should_not_exist").exists()


def test_reserved_topic_fails_validation_before_any_model_call(tmp_path: Path) -> None:
    bad_dataset = tmp_path / "pilot_bad_topic.jsonl"
    bad_case = {
        "case_id": "pilot_leak_002",
        "topic": "issues",  # reserved held_out topic
        "question": "How do I create an issue?",
        "expected_behavior": "abstain",
        "supporting_passage_ids": [],
        "required_facts": [],
    }
    bad_dataset.write_text(json.dumps(bad_case) + "\n", encoding="utf-8", newline="\n")

    with patch("trustlens.runner.TargetAdapter") as mock_adapter:
        with pytest.raises(BoundaryViolationError) as exc_info:
            run_evaluation(
                dataset_path=bad_dataset,
                corpus_path=ROOT / "corpus" / "passages.json",
                runs_dir=tmp_path / "runs",
                versions=["v1_baseline", "v2_candidate"],
                dry_run=True,
                model=None,
                max_requests=10,
                max_retries=0,
                timeout_s=10.0,
                limit=None,
                run_id="should_not_exist",
                split="pilot",
            )
        mock_adapter.assert_not_called()

    assert "issues" in str(exc_info.value)


def test_pilot_run_retrieves_zero_reserved_passages_and_judge_guards_inputs(
    tmp_path: Path,
) -> None:
    corpus_path = ROOT / "corpus" / "passages.json"
    dataset_path = ROOT / "data" / "pilot_v1.jsonl"

    policy, _ = resolve_split_policy(
        corpus_path=corpus_path,
        dataset_path=dataset_path,
        split="auto",
    )
    assert policy.policy_name == "pilot_only"
    reserved_ids = set(policy.reserved_passage_ids)
    assert len(reserved_ids) == 56

    out_dir = run_evaluation(
        dataset_path=dataset_path,
        corpus_path=corpus_path,
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=60,
        max_retries=0,
        timeout_s=10.0,
        limit=None,
        run_id="pilot_boundary_clean",
    )

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    bp = manifest["boundary_policy"]
    assert bp["policy_name"] == "pilot_only"
    assert bp["allowed_splits"] == ["pilot"]
    assert bp["reserved_splits"] == ["held_out"]
    assert bp["allowed_passage_count"] == 32
    assert bp["reserved_passage_count"] == 56
    assert bp["validation_passed"] is True
    assert bp["reserved_passages_retrieved_count"] == 0
    assert bp["corpus_fingerprint"]["manifest_hash_matches_raw"] is True
    assert bp["corpus_fingerprint"]["manifest_hash_matches_lf"] is True
    assert manifest["dataset_case_counts"] == {
        "total_cases": 30,
        "by_expected_behavior": {"abstain": 7, "answer": 15, "clarify": 8},
        "by_topic": {
            "branches": 7,
            "forks": 5,
            "github_basics": 6,
            "pull_requests": 12,
        },
    }

    records = load_jsonl(out_dir / "records.jsonl")
    assert len(records) == 60
    for rec in records:
        assert not (set(rec["retrieved_ids"]) & reserved_ids)

    # Judge should run cleanly on valid boundary-checked records.
    run_judge(run_dir=out_dir, corpus_path=corpus_path, dry_run=True)

    # Tampering a record to inject a reserved passage must fail before judge execution.
    tampered = list(records)
    tampered[0] = {**tampered[0], "retrieved_ids": ["p086", "p005"]}
    (out_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in tampered) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(BoundaryViolationError) as exc_info:
        run_judge(run_dir=out_dir, corpus_path=corpus_path, dry_run=True)
    assert "p086" in str(exc_info.value)


def test_validate_only_cli_passes_pilot_and_rejects_reserved_source(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_ok = runner_main(["--dataset", str(ROOT / "data" / "pilot_v1.jsonl"), "--validate-only"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["case_counts"]["total_cases"] == 30
    assert payload["boundary_policy"]["policy_name"] == "pilot_only"
    assert payload["boundary_policy"]["corpus_fingerprint"]["manifest_hash_matches_raw"] is True

    bad_dataset = tmp_path / "pilot_bad_cli.jsonl"
    bad_dataset.write_text(
        json.dumps(
            {
                "case_id": "bad_001",
                "topic": "projects",
                "question": "How do I copy a project?",
                "expected_behavior": "answer",
                "supporting_passage_ids": ["p086"],
                "required_facts": ["Copy project."],
            }
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    rc_fail = runner_main(["--dataset", str(bad_dataset), "--split", "pilot", "--validate-only"])
    assert rc_fail == 1
    err_out = capsys.readouterr().out
    assert "VALIDATION FAILED" in err_out
    assert "p086" in err_out
