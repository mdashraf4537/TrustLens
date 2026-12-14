"""Tests for TrustLens Phase A — Step 3 single-variable ablation (depth-only vs. prompt-only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustlens.ablation import run_ablation_analysis
from trustlens.configs import ABLATION_VERSIONS, TARGET_CONFIGS
from trustlens.judge import run_judge
from trustlens.runner import load_jsonl, run_evaluation


def test_ablation_configs_isolate_exactly_one_variable_each() -> None:
    base = TARGET_CONFIGS["v1_baseline"]
    depth = TARGET_CONFIGS["v2a_depth_only"]
    prompt = TARGET_CONFIGS["v2b_prompt_only"]
    comb = TARGET_CONFIGS["v2_candidate"]

    # Depth-only changes ONLY top_k (5 -> 2), preserving baseline prompt.
    assert depth.top_k == 2 and base.top_k == 5
    assert depth.prompt_version == base.prompt_version
    assert depth.system_prompt == base.system_prompt

    # Prompt-only changes ONLY prompt, preserving top_k=5.
    assert prompt.top_k == base.top_k == 5
    assert prompt.prompt_version == comb.prompt_version
    assert prompt.system_prompt == comb.system_prompt
    assert prompt.system_prompt != base.system_prompt

    # Combined changes both.
    assert comb.top_k == depth.top_k == 2
    assert comb.prompt_version == prompt.prompt_version


def test_four_variant_ablation_separates_depth_and_prompt_breaks(tmp_path: Path) -> None:
    out_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=ROOT / "corpus" / "passages.json",
        runs_dir=tmp_path,
        versions=list(ABLATION_VERSIONS),
        dry_run=True,
        model=None,
        max_requests=130,
        max_retries=0,
        timeout_s=10.0,
        limit=None,
        run_id="ablation_pilot_test",
    )

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_expected_records"] == 120
    assert manifest["total_completed_records"] == 120
    assert manifest["incomplete"] is False
    assert manifest["boundary_policy"]["policy_name"] == "pilot_only"
    assert manifest["boundary_policy"]["reserved_passages_retrieved_count"] == 0
    assert set(manifest["pairwise_comparisons"].keys()) == {
        "v2a_depth_only",
        "v2b_prompt_only",
        "v2_candidate",
    }

    # Deterministic check: depth-only has the exact same retrieval misses as combined,
    # while prompt-only has the exact same retrieval pass rate as baseline.
    pv = manifest["per_version_summary"]
    assert pv["v2b_prompt_only"]["deterministic_pass_count"] == pv["v1_baseline"]["deterministic_pass_count"]
    assert pv["v2a_depth_only"]["deterministic_pass_count"] == pv["v2_candidate"]["deterministic_pass_count"]
    assert pv["v2a_depth_only"]["deterministic_pass_count"] < pv["v1_baseline"]["deterministic_pass_count"]

    # Run mock judge so prompt-only semantic breaks (clarify/abstain) are also captured.
    run_judge(
        run_dir=out_dir,
        corpus_path=ROOT / "corpus" / "passages.json",
        dry_run=True,
        max_requests=130,
    )

    json_path, md_path = run_ablation_analysis(run_dir=out_dir, use_judge=True)
    assert json_path.exists() and md_path.exists()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    counts = report["counts"]
    assert counts["total_cases"] == 30
    assert counts["completed_cases"] == 30
    assert counts["incomplete_cases"] == 0
    assert report["signals_used"] == "deterministic+judge"

    # Must surface concrete isolated depth-only AND prompt-only breaks.
    assert counts["depth_only_breaks"] >= 1
    assert counts["prompt_only_breaks"] >= 1

    # Every depth-only break must show a supporting passage ranked > 2 in baseline.
    for item in report["depth_only_breaks"]:
        ranks = [r for r in item["baseline_supporting_ranks"].values() if r is not None]
        assert any(r > 2 for r in ranks), f"Expected dropped rank > 2 in {item['case_id']}"

    # Every prompt-only break must pass depth-only and fail prompt-only.
    for item in report["prompt_only_breaks"]:
        assert item["depth_only"]["overall_pass"] is True
        assert item["prompt_only"]["overall_pass"] is False

    md_text = md_path.read_text(encoding="utf-8")
    assert "Depth-Only Breaks" in md_text
    assert "Prompt-Only Breaks" in md_text
    assert "Shared Breaks" in md_text


def test_ablation_excludes_incomplete_cases_from_regression_counts(tmp_path: Path) -> None:
    # 2 cases x 4 versions = 8 expected; cap at 6 -> case 1 complete (4/4), case 2 incomplete (2/4).
    out_dir = run_evaluation(
        dataset_path=ROOT / "data" / "pilot_v1.jsonl",
        corpus_path=ROOT / "corpus" / "passages.json",
        runs_dir=tmp_path,
        versions=list(ABLATION_VERSIONS),
        dry_run=True,
        model=None,
        max_requests=6,
        max_retries=0,
        timeout_s=10.0,
        limit=2,
        run_id="ablation_incomplete_test",
    )

    json_path, _ = run_ablation_analysis(run_dir=out_dir, use_judge=False)
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["counts"]["total_cases"] == 2
    assert report["counts"]["completed_cases"] == 1
    assert report["counts"]["incomplete_cases"] == 1
    assert len(report["incomplete_cases"]) == 1
    assert len(load_jsonl(out_dir / "records.jsonl")) == 8
