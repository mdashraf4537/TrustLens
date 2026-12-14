"""Tests for TrustLens Phase A — Step 2 reliability, budget/retry accounting,
resume without mutating prior evidence, incomplete-pair handling, and
manifest-driven Evidence Reports.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustlens.accounting import BudgetTracker
from trustlens.assistant import TargetAdapter
from trustlens.calibrate import run_calibration
from trustlens.configs import TARGET_CONFIGS
from trustlens.judge import make_cache_key, run_judge
from trustlens.retriever import BM25Retriever
from trustlens.runner import load_jsonl, replay_records, run_evaluation


def _fake_completion(
    *,
    content: str,
    model: str | None = "deepseek-flash",
    finish_reason: str = "stop",
    prompt_tokens: int | None = 100,
    completion_tokens: int | None = 50,
    cached_tokens: int = 0,
    reasoning_tokens: int | None = None,
) -> SimpleNamespace:
    usage = None
    if prompt_tokens is not None or completion_tokens is not None:
        comp_details = (
            SimpleNamespace(reasoning_tokens=reasoning_tokens)
            if reasoning_tokens is not None
            else None
        )
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_cache_hit_tokens=cached_tokens,
            completion_tokens_details=comp_details,
        )
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                finish_reason=finish_reason,
                message=SimpleNamespace(content=content),
            )
        ],
        usage=usage,
    )


def test_budget_cap_counts_retries_and_preserves_failed_attempt_usage_target() -> None:
    retriever = BM25Retriever.from_json(ROOT / "corpus" / "passages.json", allowed_splits=["pilot"])
    adapter = TargetAdapter(
        retriever=retriever,
        dry_run=True,
        max_retries=2,
    )
    # Switch adapter to live path with a mocked client.
    adapter.dry_run = False
    adapter.model = "deepseek-chat"

    responses = [
        _fake_completion(
            content="",
            model="deepseek-flash",
            finish_reason="length",
            prompt_tokens=100,
            completion_tokens=50,
            reasoning_tokens=40,
        ),
        _fake_completion(
            content="Git tracks changes and GitHub hosts repositories [p003].",
            model="deepseek-flash",
            finish_reason="stop",
            prompt_tokens=100,
            completion_tokens=60,
        ),
    ]
    call_count = 0

    def fake_create(**kwargs):
        nonlocal call_count
        call_count += 1
        return responses[call_count - 1]

    adapter._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    budget = BudgetTracker(max_attempts=5)
    with patch("trustlens.assistant.time.sleep", return_value=None):
        resp = adapter.ask(
            "What is the difference between Git and GitHub?",
            TARGET_CONFIGS["v1_baseline"],
            budget=budget,
        )

    assert call_count == 2
    assert budget.attempts_used == 2
    assert resp.attempt_status == "completed"
    assert resp.retries == 1
    assert resp.provider_attempts == 2
    assert resp.unpriced_attempts == 0
    assert resp.requested_model == "deepseek-chat"
    assert resp.observed_model == "deepseek-flash"
    assert resp.finish_reason == "stop"
    assert resp.prompt_tokens == 200
    assert resp.completion_tokens == 110
    assert resp.reasoning_tokens == 40
    assert resp.cost_estimate_usd is not None and resp.cost_estimate_usd > 0
    assert len(resp.attempt_log) == 2
    assert resp.attempt_log[0]["status"] == "invalid_response"
    assert resp.attempt_log[0]["finish_reason"] == "length"
    assert resp.attempt_log[0]["cost_estimate_usd"] is not None


def test_judge_budget_counts_retries_preserves_failed_usage_and_reports_unpriced(
    tmp_path: Path,
) -> None:
    run_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=ROOT / "corpus" / "passages.json",
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=10,
        max_retries=0,
        timeout_s=10.0,
        limit=1,
        run_id="judge_retry_budget",
    )

    calls = 0

    def fake_create(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return _fake_completion(
                content="",
                model="deepseek-flash",
                finish_reason="length",
                prompt_tokens=200,
                completion_tokens=120,
                reasoning_tokens=120,
            )
        raise TimeoutError("Simulated provider timeout")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    with (
        patch.dict("os.environ", {"DEEPSEEK_API_KEY": "test-key"}),
        patch("openai.OpenAI", return_value=fake_client),
        patch("trustlens.judge.time.sleep", return_value=None),
    ):
        run_judge(
            run_dir=run_dir,
            corpus_path=ROOT / "corpus" / "passages.json",
            dry_run=False,
            judge_model="deepseek-reasoner",
            max_requests=2,
            max_retries=2,
            use_cache=False,
        )

    # Hard cap of 2 provider attempts stopped mid-retry and skipped record 2.
    assert calls == 2

    j_results = load_jsonl(run_dir / "judge_results.jsonl")
    assert len(j_results) == 2
    first, second = j_results[0], j_results[1]

    assert first["attempt_status"] == "timeout"
    assert first["provider_attempts"] == 2
    assert first["unpriced_attempts"] == 1
    assert first["judge_model_requested"] == "deepseek-reasoner"
    assert first["observed_judge_model"] == "deepseek-flash"
    assert first["finish_reason"] == "length"
    assert first["reasoning_tokens"] == 120
    assert first["judge_usage"]["prompt_tokens"] == 200
    assert first["judge_usage"]["completion_tokens"] == 120
    assert first["cost_estimate_usd"] is not None and first["cost_estimate_usd"] > 0

    assert second["attempt_status"] == "skipped"
    assert second["provider_attempts"] == 0
    assert second["observed_judge_model"] is None

    jm = json.loads((run_dir / "judge_manifest.json").read_text(encoding="utf-8"))
    assert jm["budget"]["provider_attempts_made"] == 2
    assert jm["budget"]["budget_exceeded"] is True
    assert jm["unpriced_attempts_count"] == 1
    assert jm["judge_model_requested"] == "deepseek-reasoner"
    assert jm["observed_judge_models"] == ["deepseek-flash"]
    assert jm["judge_usage_new_calls"]["prompt_tokens"] == 200
    assert jm["judge_usage_new_calls"]["reasoning_tokens"] == 120
    assert jm["judge_estimated_cost_usd"] > 0
    assert jm["incomplete"] is True


def test_small_budget_skipped_cases_never_regress_and_resume_preserves_prior_records(
    tmp_path: Path,
) -> None:
    # 3 cases x 2 versions = 6 expected records; cap at 3 attempts -> 3 completed, 3 skipped.
    run_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=ROOT / "corpus" / "passages.json",
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=3,
        max_retries=0,
        timeout_s=10.0,
        limit=3,
        run_id="budget_resume_trial",
    )

    m1 = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert m1["incomplete"] is True
    assert m1["total_completed_records"] == 3
    assert m1["total_expected_records"] == 6
    assert m1["budget"]["provider_attempts_made"] == 3
    assert m1["paired_comparison"]["incomplete_pairs"] == 2
    assert m1["paired_comparison"]["completed_pair_count"] == 1

    records_before = load_jsonl(run_dir / "records.jsonl")
    completed_before = {
        (r["case_id"], r["target_version"]): r
        for r in records_before
        if r["attempt_status"] == "completed"
    }
    assert len(completed_before) == 3

    # Judge must SKIP the 3 incomplete target records and only judge the 3 completed ones.
    run_judge(
        run_dir=run_dir,
        corpus_path=ROOT / "corpus" / "passages.json",
        dry_run=True,
        max_requests=10,
    )
    jm1 = json.loads((run_dir / "judge_manifest.json").read_text(encoding="utf-8"))
    assert jm1["eligible_target_records"] == 3
    assert jm1["skipped_incomplete_target_count"] == 3
    assert jm1["total_completed"] == 3
    assert jm1["budget"]["provider_attempts_made"] == 3
    assert jm1["incomplete"] is True

    j_rows_1 = load_jsonl(run_dir / "judge_results.jsonl")
    assert sum(1 for r in j_rows_1 if r["attempt_status"] == "skipped_incomplete_target") == 3

    # Calibration must NOT produce regression flags for incomplete/skipped pairs.
    report_partial = run_calibration(
        run_dir=run_dir,
        corpus_path=ROOT / "corpus" / "passages.json",
        report_out=tmp_path / "partial_report.md",
    )
    cal1 = json.loads((run_dir / "calibration_report.json").read_text(encoding="utf-8"))
    assert cal1["incomplete_pairs_count"] == 2
    incomplete_ids = {p["case_id"] for p in cal1["incomplete_pairs"]}
    caught_ids = {r["case_id"] for r in cal1["caught_regressions"]}
    assert caught_ids.isdisjoint(incomplete_ids)
    assert "INCOMPLETE (3/6)" in report_partial.read_text(encoding="utf-8")

    # Resume target evaluation: completes the 3 missing records without changing prior 3.
    run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=ROOT / "corpus" / "passages.json",
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=10,
        max_retries=0,
        timeout_s=10.0,
        limit=3,
        run_id="budget_resume_trial",
        resume=True,
    )
    m2 = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert m2["incomplete"] is False
    assert m2["total_completed_records"] == 6
    assert m2["budget"]["provider_attempts_made"] == 3
    assert m2["budget"]["cumulative_provider_attempts"] == 6
    assert len(m2["resume_history"]) == 1
    assert m2["resume_history"][0]["reused_completed_records"] == 3
    assert m2["resume_history"][0]["newly_completed_records"] == 3

    records_after = load_jsonl(run_dir / "records.jsonl")
    for key, prior_rec in completed_before.items():
        matching = [r for r in records_after if (r["case_id"], r["target_version"]) == key][0]
        assert matching == prior_rec

    assert replay_records(run_dir / "records.jsonl") is True

    # Resume judge: reuses the 3 completed judgments and scores only the 3 new records.
    run_judge(
        run_dir=run_dir,
        corpus_path=ROOT / "corpus" / "passages.json",
        dry_run=True,
        max_requests=10,
        resume=True,
    )
    jm2 = json.loads((run_dir / "judge_manifest.json").read_text(encoding="utf-8"))
    assert jm2["incomplete"] is False
    assert jm2["total_completed"] == 6
    assert jm2["reused_completed_on_resume"] == 3
    assert jm2["budget"]["provider_attempts_made"] == 3
    assert jm2["budget"]["cumulative_provider_attempts"] == 6


def test_evidence_report_is_dynamic_and_clears_stale_overrides(tmp_path: Path) -> None:
    run_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=ROOT / "corpus" / "passages.json",
        runs_dir=tmp_path,
        versions=["v1_baseline", "v2_candidate"],
        dry_run=True,
        model=None,
        max_requests=20,
        max_retries=0,
        timeout_s=10.0,
        limit=4,
        run_id="dynamic_report_4cases",
    )
    run_judge(
        run_dir=run_dir,
        corpus_path=ROOT / "corpus" / "passages.json",
        dry_run=True,
        max_requests=20,
    )

    # Plant a stale override file and confirm regeneration with 0 disagreements clears it.
    stale_overrides = run_dir / "reviewer_overrides.jsonl"
    stale_overrides.write_text('{"stale": true}\n', encoding="utf-8", newline="\n")

    report_path = run_calibration(
        run_dir=run_dir,
        corpus_path=ROOT / "corpus" / "passages.json",
        report_out=tmp_path / "report_4cases.md",
    )

    assert stale_overrides.read_text(encoding="utf-8") == ""

    text = report_path.read_text(encoding="utf-8")
    assert "COMPLETE (8/8)" in text
    assert "(4 cases:" in text
    assert "/4 |" in text or "4/4" in text
    assert "Data Handling, Provider Privacy & Limitations" in text
    # Verify none of the old hardcoded pilot numbers appear.
    assert "37,141" not in text
    assert "1556 ms" not in text
    assert "60/60" not in text
    assert "/30" not in text


def test_judge_cache_key_binds_full_input_fingerprint() -> None:
    base_kwargs = dict(
        judge_model="deepseek-reasoner",
        rubric_version="rubric_v1",
        case_id="pilot_001",
        target_version="v1_baseline",
        retrieved_ids=["p005"],
        answer="Yes [p005].",
        expected_behavior="answer",
        required_facts=["Fact A"],
        supporting_passage_ids=["p005"],
        passage_texts={"p005": "Original passage text."},
    )
    k_base = make_cache_key(**base_kwargs)
    k_diff_fact = make_cache_key(**{**base_kwargs, "required_facts": ["Fact B"]})
    k_diff_passage = make_cache_key(
        **{**base_kwargs, "passage_texts": {"p005": "Modified passage text."}}
    )
    k_diff_behavior = make_cache_key(**{**base_kwargs, "expected_behavior": "clarify"})

    assert k_base != k_diff_fact
    assert k_base != k_diff_passage
    assert k_base != k_diff_behavior
