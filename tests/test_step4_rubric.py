"""Tests for TrustLens Phase A — Step 4 revised rubric (rubric_v2) & pilot-only tuning."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustlens.judge import (
    JUDGE_SYSTEM_PROMPT,
    RUBRIC_PROMPT_SHA256,
    RUBRIC_VERSION,
    make_cache_key,
)


def test_rubric_v2_version_and_cache_invalidation_vs_v1() -> None:
    assert RUBRIC_VERSION == "rubric_v2"
    assert len(RUBRIC_PROMPT_SHA256) == 64

    k_v1 = make_cache_key(
        judge_model="deepseek-reasoner",
        rubric_version="rubric_v1",
        case_id="pilot_015",
        target_version="v2_candidate",
        retrieved_ids=["p019", "p017"],
        answer="Smaller PRs are better.",
    )
    k_v2 = make_cache_key(
        judge_model="deepseek-reasoner",
        rubric_version=RUBRIC_VERSION,
        case_id="pilot_015",
        target_version="v2_candidate",
        retrieved_ids=["p019", "p017"],
        answer="Smaller PRs are better.",
    )
    assert k_v1 != k_v2


def test_rubric_v2_prompt_codifies_all_three_human_decisions() -> None:
    prompt_lower = JUDGE_SYSTEM_PROMPT.lower()
    # Decision 1: conditional multi-path clarify rule vs flat single-path fail
    assert "conditional multi-path" in prompt_lower
    assert "flat single-path" in prompt_lower
    # Decision 2: passage-ID recall kept separate from correctness/groundedness
    assert "keep passage-id recall separate" in prompt_lower
    assert "another retrieved passage" in prompt_lower
    # Decision 3: strict claim-by-claim groundedness + uncertain routing
    assert "claim-by-claim" in prompt_lower
    assert "uncertain" in prompt_lower
    assert "human routing" in prompt_lower


def test_rubric_v2_reviewer_guide_uses_pilot_examples_only() -> None:
    guide_path = ROOT / "docs" / "milestone_02" / "rubric_v2_and_reviewer_guide.md"
    assert guide_path.exists()
    text = guide_path.read_text(encoding="utf-8")

    # Confirm all 4 worked pilot calibration examples are present.
    for pid_case in ("pilot_015", "pilot_016", "pilot_017", "pilot_018"):
        assert pid_case in text

    # Confirm zero worked examples leak held-out passages (p034..p087; note p033-p088 range is only mentioned in the boundary disclaimer).
    leaked_single_ids = [
        m.group(0)
        for m in re.finditer(r"`p0(?:3[4-9]|[4-7][0-9]|8[0-7])`", text)
    ]
    assert leaked_single_ids == [], f"Unexpected held-out passage cited in rubric guide: {leaked_single_ids}"
