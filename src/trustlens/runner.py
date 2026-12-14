"""Thin CLI runner for TrustLens V1 offline paired regression evaluation.

Runs Baseline (v1_baseline) and Candidate (v2_candidate) on the same frozen
dataset and corpus, preserves paired case IDs, enforces split boundaries and
attempt-level request/retry budgets, supports --resume without modifying prior
completed outputs, runs deterministic checks, and exports:
  - runs/<run_id>/records.jsonl
  - runs/<run_id>/run_manifest.json
  - runs/<run_id>/comparison_summary.md
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from trustlens.accounting import BudgetTracker, aggregate_attempt_log
from trustlens.assistant import TargetAdapter
from trustlens.boundary import (
    BoundaryViolationError,
    assert_no_reserved_passages,
    resolve_split_policy,
    sha256_lf_file,
    sha256_raw_file,
    validate_dataset_boundary,
)
from trustlens.checks import run_deterministic_checks
from trustlens.configs import ABLATION_VERSIONS, TARGET_CONFIGS, TargetConfig
from trustlens.pricing import PRICING_VERSION
from trustlens.retriever import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CORPUS = ROOT / "corpus" / "passages.json"
DEFAULT_DATASET = ROOT / "data" / "pilot_v1.jsonl"
DEFAULT_RUNS_DIR = ROOT / "runs"


def sha256_file(path: Path) -> str:
    """Return LF-normalized SHA-256 for consistent cross-OS fingerprinting."""
    return sha256_lf_file(path)


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            rows.append(json.loads(stripped))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return rows


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = k - lo
    return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 2)


def build_paired_comparison(
    records: list[dict],
    baseline_version: str,
    candidate_version: str,
) -> dict:
    """Pair Baseline and Candidate records by case_id and classify diffs.

    Incomplete/skipped pairs stay visible in incomplete_pair_ids and NEVER
    produce regression or improvement flags.
    """
    by_pair: dict[str, dict[str, dict]] = {}
    for rec in records:
        by_pair.setdefault(rec["case_id"], {})[rec["target_version"]] = rec

    regressions: list[dict] = []
    improvements: list[dict] = []
    incomplete_pair_ids: list[str] = []
    both_pass = 0
    both_fail = 0

    for case_id in sorted(by_pair):
        pair = by_pair[case_id]
        base = pair.get(baseline_version)
        cand = pair.get(candidate_version)
        if not base or not cand:
            incomplete_pair_ids.append(case_id)
            continue
        if base["attempt_status"] != "completed" or cand["attempt_status"] != "completed":
            incomplete_pair_ids.append(case_id)
            continue

        b_pass = base["deterministic"]["deterministic_pass"]
        c_pass = cand["deterministic"]["deterministic_pass"]

        if b_pass and not c_pass:
            regressions.append(
                {
                    "case_id": case_id,
                    "topic": base["topic"],
                    "expected_behavior": base["expected_behavior"],
                    "baseline_retrieved_ids": base["retrieved_ids"],
                    "candidate_retrieved_ids": cand["retrieved_ids"],
                    "supporting_passage_ids": base["supporting_passage_ids"],
                    "candidate_reason_codes": cand["deterministic"]["reason_codes"],
                }
            )
        elif not b_pass and c_pass:
            improvements.append(
                {
                    "case_id": case_id,
                    "topic": base["topic"],
                    "expected_behavior": base["expected_behavior"],
                    "baseline_reason_codes": base["deterministic"]["reason_codes"],
                }
            )
        elif b_pass and c_pass:
            both_pass += 1
        else:
            both_fail += 1

    return {
        "baseline_version": baseline_version,
        "candidate_version": candidate_version,
        "paired_case_count": len(by_pair),
        "completed_pair_count": len(by_pair) - len(incomplete_pair_ids),
        "both_pass": both_pass,
        "both_fail": both_fail,
        "candidate_regressions_count": len(regressions),
        "candidate_improvements_count": len(improvements),
        "incomplete_pairs": len(incomplete_pair_ids),
        "incomplete_pair_ids": incomplete_pair_ids,
        "candidate_regressions": regressions,
        "candidate_improvements": improvements,
    }


def summarize_version(records: list[dict], version: str) -> dict:
    subset = [r for r in records if r["target_version"] == version]
    latencies = [r["latency_ms"] for r in subset if r["attempt_status"] == "completed"]
    status_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    finish_reason_counts: dict[str, int] = {}
    prompt_total = 0
    completion_total = 0
    cached_total = 0
    reasoning_total = 0
    has_reasoning = False
    missing_usage_count = 0
    cost_total = 0.0
    cost_missing_count = 0
    retries_total = 0
    provider_attempts_total = 0
    unpriced_attempts_total = 0
    requested_models: set[str] = set()
    observed_models: set[str] = set()
    det_pass = 0

    for r in subset:
        st = r["attempt_status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        retries_total += r.get("retries", 0)
        provider_attempts_total += r.get(
            "provider_attempts",
            0 if st == "skipped" else (1 + r.get("retries", 0)),
        )
        unpriced_attempts_total += r.get("unpriced_attempts", 0)

        if r.get("requested_model"):
            requested_models.add(r["requested_model"])
        if r.get("observed_model"):
            observed_models.add(r["observed_model"])
        fr = r.get("finish_reason")
        if fr is not None:
            finish_reason_counts[str(fr)] = finish_reason_counts.get(str(fr), 0) + 1

        usage = r["target_usage"]
        if usage.get("missing_usage"):
            missing_usage_count += 1
        else:
            prompt_total += usage.get("prompt_tokens") or 0
            completion_total += usage.get("completion_tokens") or 0
            cached_total += usage.get("cached_tokens") or 0
        if usage.get("reasoning_tokens") is not None:
            has_reasoning = True
            reasoning_total += usage["reasoning_tokens"]

        if r["cost_estimate_usd"] is None:
            cost_missing_count += 1
        else:
            cost_total += r["cost_estimate_usd"]

        if r["deterministic"]["deterministic_pass"]:
            det_pass += 1
        for code in r["deterministic"]["reason_codes"]:
            reason_counts[code] = reason_counts.get(code, 0) + 1

    return {
        "target_version": version,
        "total_cases": len(subset),
        "deterministic_pass_count": det_pass,
        "deterministic_pass_rate": round(det_pass / len(subset), 4) if subset else 0.0,
        "status_counts": status_counts,
        "reason_code_counts": reason_counts,
        "finish_reason_counts": finish_reason_counts,
        "provider_attempts_total": provider_attempts_total,
        "retries_total": retries_total,
        "unpriced_attempts_count": unpriced_attempts_total,
        "requested_models": sorted(requested_models),
        "observed_models": sorted(observed_models),
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
        "target_usage": {
            "prompt_tokens": prompt_total,
            "completion_tokens": completion_total,
            "cached_tokens": cached_total,
            "reasoning_tokens": reasoning_total if has_reasoning else None,
            "missing_usage_cases": missing_usage_count,
        },
        "estimated_cost_usd": round(cost_total, 6),
        "cost_is_estimate": True,
        "cost_missing_cases": cost_missing_count,
    }


def render_comparison_markdown(manifest: dict) -> str:
    comp = manifest["paired_comparison"]
    b_ver = comp["baseline_version"]
    c_ver = comp["candidate_version"]
    b_sum = manifest["per_version_summary"][b_ver]
    c_sum = manifest["per_version_summary"][c_ver]

    bp = manifest.get("boundary_policy") or {}
    fp = bp.get("corpus_fingerprint") or {}
    boundary_line = ""
    if bp:
        boundary_line = (
            f"- **Boundary Policy:** `{bp.get('policy_name')}` "
            f"(allowed splits=`{bp.get('allowed_splits')}`, "
            f"allowed passages=`{bp.get('allowed_passage_count')}`, "
            f"reserved passages=`{bp.get('reserved_passage_count')}`, "
            f"reserved retrieved=`{bp.get('reserved_passages_retrieved_count', 0)}`, "
            f"active index SHA-256=`{str(fp.get('active_index_sha256', ''))[:12]}`)"
        )

    budget = manifest["budget"]
    lines = [
        f"# TrustLens Paired Run Summary (`{manifest['run_id']}`)",
        "",
        f"- **Status:** {'INCOMPLETE (human review required)' if manifest['incomplete'] else 'COMPLETE'} ({manifest['total_completed_records']}/{manifest['total_expected_records']} completed)",
        f"- **Dataset:** `{manifest['dataset_version']}` (`{manifest['dataset_sha256'][:12]}`)",
        f"- **Corpus:** `{manifest['corpus_version']}` (`{manifest['corpus_sha256'][:12]}`)",
        *([boundary_line] if boundary_line else []),
        f"- **Budget (Provider Attempts):** `{budget.get('provider_attempts_made', budget['requests_made'])}` this pass / `{budget.get('cumulative_provider_attempts', budget['requests_made'])}` cumulative (cap=`{budget['max_requests']}`, exceeded=`{budget['budget_exceeded']}`)",
        f"- **Mode:** `{manifest['mode']}` | **Pricing version:** `{manifest['pricing_version']}` (all costs are estimates)",
        "",
        "## Version Overview (Deterministic Checks Only — Before LLM Judge)",
        "",
        f"| Metric | Baseline (`{b_ver}`) | Candidate (`{c_ver}`) |",
        "| :--- | :---: | :---: |",
        f"| Deterministic Pass | {b_sum['deterministic_pass_count']}/{b_sum['total_cases']} ({b_sum['deterministic_pass_rate']*100:.1f}%) | {c_sum['deterministic_pass_count']}/{c_sum['total_cases']} ({c_sum['deterministic_pass_rate']*100:.1f}%) |",
        f"| Completed / Total | {b_sum['status_counts'].get('completed', 0)}/{b_sum['total_cases']} | {c_sum['status_counts'].get('completed', 0)}/{c_sum['total_cases']} |",
        f"| Status Counts | `{b_sum['status_counts']}` | `{c_sum['status_counts']}` |",
        f"| Provider Attempts (Retries / Unpriced) | {b_sum['provider_attempts_total']} ({b_sum['retries_total']} / {b_sum['unpriced_attempts_count']}) | {c_sum['provider_attempts_total']} ({c_sum['retries_total']} / {c_sum['unpriced_attempts_count']}) |",
        f"| Requested / Observed Model | `{b_sum['requested_models']}` / `{b_sum['observed_models']}` | `{c_sum['requested_models']}` / `{c_sum['observed_models']}` |",
        f"| Latency p50 / p95 (ms) | {b_sum['latency_ms']['p50']} / {b_sum['latency_ms']['p95']} | {c_sum['latency_ms']['p50']} / {c_sum['latency_ms']['p95']} |",
        f"| Target Tokens (in / out / cached) | {b_sum['target_usage']['prompt_tokens']} / {b_sum['target_usage']['completion_tokens']} / {b_sum['target_usage']['cached_tokens']} | {c_sum['target_usage']['prompt_tokens']} / {c_sum['target_usage']['completion_tokens']} / {c_sum['target_usage']['cached_tokens']} |",
        f"| Estimated Cost (USD) | ${b_sum['estimated_cost_usd']:.6f} | ${c_sum['estimated_cost_usd']:.6f} |",
        f"| Reason Codes | `{b_sum['reason_code_counts']}` | `{c_sum['reason_code_counts']}` |",
        "",
        "## Paired Comparison",
        "",
        f"- **Completed Pairs:** {comp.get('completed_pair_count', comp['paired_case_count'] - comp['incomplete_pairs'])}/{comp['paired_case_count']}",
        f"- **Both Pass:** {comp['both_pass']}",
        f"- **Both Fail:** {comp['both_fail']}",
        f"- **Candidate Regressions (Baseline PASS -> Candidate FAIL):** {comp['candidate_regressions_count']}",
        f"- **Candidate Improvements (Baseline FAIL -> Candidate PASS):** {comp['candidate_improvements_count']}",
        f"- **Incomplete Pairs (excluded from regressions):** {comp['incomplete_pairs']}",
        "",
    ]

    if comp["candidate_regressions"]:
        lines.extend(
            [
                "### Candidate Regressions Detected by Deterministic Checks",
                "",
                "| Case ID | Topic | Expected | Supporting IDs | Baseline Retrieved | Candidate Retrieved | Candidate Reason Codes |",
                "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for reg in comp["candidate_regressions"]:
            lines.append(
                f"| `{reg['case_id']}` | {reg['topic']} | `{reg['expected_behavior']}` | "
                f"`{reg['supporting_passage_ids']}` | `{reg['baseline_retrieved_ids']}` | "
                f"`{reg['candidate_retrieved_ids']}` | `{reg['candidate_reason_codes']}` |"
            )
        lines.append("")

    if len(manifest["per_version_summary"]) > 2:
        lines.extend(
            [
                "## All Evaluated Variants",
                "",
                "| Variant | Prompt | top_k | Completed | Deterministic Pass | Provider Attempts | Est. Cost (USD) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for v_name, v_sum in manifest["per_version_summary"].items():
            v_cfg = (manifest.get("configs") or {}).get(v_name, {})
            lines.append(
                f"| `{v_name}` | `{v_cfg.get('prompt_version', '?')}` | {v_cfg.get('top_k', '?')} | "
                f"{v_sum['status_counts'].get('completed', 0)}/{v_sum['total_cases']} | "
                f"{v_sum['deterministic_pass_count']}/{v_sum['total_cases']} ({v_sum['deterministic_pass_rate']*100:.1f}%) | "
                f"{v_sum['provider_attempts_total']} | ${v_sum['estimated_cost_usd']:.6f} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def replay_records(records_path: Path) -> bool:
    """Re-run deterministic checks on stored outputs and verify identical verdicts."""
    stored = load_jsonl(records_path)
    mismatches = 0
    for rec in stored:
        recomputed = run_deterministic_checks(
            attempt_status=rec["attempt_status"],
            answer=rec["answer"],
            expected_behavior=rec["expected_behavior"],
            supporting_passage_ids=rec["supporting_passage_ids"],
            retrieved_ids=rec["retrieved_ids"],
        )
        if recomputed != rec["deterministic"]:
            mismatches += 1
            print(
                f"MISMATCH {rec['case_id']} ({rec['target_version']}): "
                f"stored={rec['deterministic']} vs recomputed={recomputed}"
            )
    print(
        f"Replay check on {records_path}: {len(stored)} records verified, "
        f"{mismatches} mismatches."
    )
    return mismatches == 0


def validate_inputs(
    *,
    dataset_path: Path,
    corpus_path: Path,
    split: str = "auto",
    limit: int | None = None,
) -> dict:
    """Validate dataset & corpus split boundary without making any model calls."""
    cases = load_jsonl(dataset_path)
    if limit is not None:
        cases = cases[:limit]

    policy, all_passages_by_id = resolve_split_policy(
        corpus_path=corpus_path,
        dataset_path=dataset_path,
        split=split,
    )
    validation = validate_dataset_boundary(cases, policy, all_passages_by_id)
    return {
        "dataset_version": dataset_path.stem,
        "dataset_path": str(dataset_path),
        "dataset_lf_sha256": sha256_lf_file(dataset_path),
        "dataset_raw_sha256": sha256_raw_file(dataset_path),
        "case_counts": validation["case_counts"],
        "boundary_policy": {
            **policy.to_dict(),
            "validation_passed": validation["validation_passed"],
            "violation_count": validation["violation_count"],
        },
    }


def run_evaluation(
    *,
    dataset_path: Path,
    corpus_path: Path,
    runs_dir: Path,
    versions: list[str],
    dry_run: bool,
    model: str | None,
    max_requests: int,
    max_retries: int,
    timeout_s: float,
    limit: int | None,
    run_id: str | None,
    split: str = "auto",
    resume: bool = False,
) -> Path:
    load_dotenv(ROOT / ".env")

    cases = load_jsonl(dataset_path)
    if limit is not None:
        cases = cases[:limit]

    # Pre-run boundary validation MUST happen before any adapter setup or API calls.
    policy, all_passages_by_id = resolve_split_policy(
        corpus_path=corpus_path,
        dataset_path=dataset_path,
        split=split,
    )
    validation = validate_dataset_boundary(cases, policy, all_passages_by_id)

    dataset_sha = sha256_lf_file(dataset_path)
    dataset_raw_sha = sha256_raw_file(dataset_path)
    corpus_sha = sha256_lf_file(corpus_path)
    corpus_raw_sha = sha256_raw_file(corpus_path)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    mode_tag = "dryrun" if dry_run else "live"
    resolved_run_id = run_id or f"{dataset_path.stem}_{mode_tag}_{timestamp}"
    out_dir = runs_dir / resolved_run_id

    existing_records_map: dict[tuple[str, str], dict] = {}
    prior_resume_history: list[dict] = []
    prior_cumulative_attempts = 0
    prior_created_at: str | None = None

    if resume:
        if not run_id:
            raise ValueError("--resume requires an explicit --run-id pointing to an existing run.")
        prior_records_path = out_dir / "records.jsonl"
        prior_manifest_path = out_dir / "run_manifest.json"
        if not prior_records_path.exists() or not prior_manifest_path.exists():
            raise FileNotFoundError(
                f"Cannot resume run '{run_id}': missing records.jsonl or run_manifest.json in {out_dir}"
            )
        prior_manifest = json.loads(prior_manifest_path.read_text(encoding="utf-8"))
        if prior_manifest.get("dataset_sha256") != dataset_sha:
            raise ValueError(
                f"Cannot resume '{run_id}': dataset SHA-256 mismatch "
                f"(prior={prior_manifest.get('dataset_sha256')}, current={dataset_sha})."
            )
        if prior_manifest.get("corpus_sha256") != corpus_sha:
            raise ValueError(
                f"Cannot resume '{run_id}': corpus SHA-256 mismatch "
                f"(prior={prior_manifest.get('corpus_sha256')}, current={corpus_sha})."
            )
        prior_bp = prior_manifest.get("boundary_policy") or {}
        if prior_bp and prior_bp.get("policy_name") != policy.policy_name:
            raise ValueError(
                f"Cannot resume '{run_id}': boundary policy mismatch "
                f"(prior={prior_bp.get('policy_name')}, current={policy.policy_name})."
            )
        for rec in load_jsonl(prior_records_path):
            existing_records_map[(rec["case_id"], rec["target_version"])] = rec
        prior_resume_history = list(prior_manifest.get("resume_history", []))
        prior_budget = prior_manifest.get("budget") or {}
        prior_cumulative_attempts = int(
            prior_budget.get(
                "cumulative_provider_attempts",
                prior_budget.get("provider_attempts_made", prior_budget.get("requests_made", 0)),
            )
        )
        prior_created_at = prior_manifest.get("created_at_utc")

    retriever = BM25Retriever.from_json(
        corpus_path,
        allowed_splits=policy.allowed_splits,
    )
    adapter = TargetAdapter(
        retriever=retriever,
        dry_run=dry_run,
        model=model,
        timeout_s=timeout_s,
        max_retries=max_retries,
    )

    configs: list[TargetConfig] = [TARGET_CONFIGS[v] for v in versions]
    out_dir.mkdir(parents=True, exist_ok=True)

    budget = BudgetTracker(max_attempts=max_requests)
    records: list[dict] = []
    reserved_passages_retrieved_count = 0
    reused_completed_count = 0
    newly_attempted_count = 0
    newly_completed_count = 0

    for case in cases:
        for cfg in configs:
            pair_key = (case["case_id"], cfg.version)
            prior_rec = existing_records_map.get(pair_key)

            # On --resume, preserve previously completed records verbatim without modifying them.
            if resume and prior_rec is not None and prior_rec.get("attempt_status") == "completed":
                assert_no_reserved_passages(
                    prior_rec.get("retrieved_ids", []),
                    policy.reserved_passage_ids,
                    context=f"resumed target record for {case['case_id']} ({cfg.version})",
                )
                records.append(prior_rec)
                reused_completed_count += 1
                continue

            prior_attempt_log = (
                list(prior_rec.get("attempt_log", [])) if (resume and prior_rec) else []
            )
            prior_retries = int(prior_rec.get("retries", 0)) if (resume and prior_rec) else 0

            resp = adapter.ask(case["question"], cfg, budget=budget)
            if resp.provider_attempts > 0:
                newly_attempted_count += 1
            if resp.attempt_status == "completed":
                newly_completed_count += 1

            assert_no_reserved_passages(
                resp.retrieved_ids,
                policy.reserved_passage_ids,
                context=f"target retrieval for {case['case_id']} ({cfg.version})",
            )

            combined_attempt_log = prior_attempt_log + list(resp.attempt_log)
            if combined_attempt_log:
                agg = aggregate_attempt_log(combined_attempt_log)
                target_usage = {
                    "prompt_tokens": agg["prompt_tokens"],
                    "completion_tokens": agg["completion_tokens"],
                    "cached_tokens": agg["cached_tokens"],
                    "reasoning_tokens": agg["reasoning_tokens"],
                    "missing_usage": agg["missing_usage"],
                }
                cost_usd = agg["cost_estimate_usd"]
                provider_attempts = agg["provider_attempts"]
                unpriced_attempts = agg["unpriced_attempts"]
                observed_model = agg["observed_model"]
                finish_reason = agg["finish_reason"]
                reasoning_tokens = agg["reasoning_tokens"]
            else:
                target_usage = {
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "cached_tokens": resp.cached_tokens,
                    "reasoning_tokens": resp.reasoning_tokens,
                    "missing_usage": resp.missing_usage,
                }
                cost_usd = resp.cost_estimate_usd
                provider_attempts = resp.provider_attempts
                unpriced_attempts = resp.unpriced_attempts
                observed_model = resp.observed_model
                finish_reason = resp.finish_reason
                reasoning_tokens = resp.reasoning_tokens

            det = run_deterministic_checks(
                attempt_status=resp.attempt_status,
                answer=resp.answer,
                expected_behavior=case["expected_behavior"],
                supporting_passage_ids=case["supporting_passage_ids"],
                retrieved_ids=resp.retrieved_ids,
            )

            records.append(
                {
                    "run_id": resolved_run_id,
                    "case_id": case["case_id"],
                    "dataset_version": dataset_path.stem,
                    "corpus_version": retriever.corpus_version,
                    "topic": case["topic"],
                    "question": case["question"],
                    "expected_behavior": case["expected_behavior"],
                    "supporting_passage_ids": case["supporting_passage_ids"],
                    "required_facts": case["required_facts"],
                    "target_version": cfg.version,
                    "target_config": {
                        "top_k": cfg.top_k,
                        "temperature": cfg.temperature,
                        "max_tokens": cfg.max_tokens,
                        "prompt_version": cfg.prompt_version,
                    },
                    "requested_model": resp.requested_model,
                    "observed_model": observed_model,
                    "finish_reason": finish_reason,
                    "reasoning_tokens": reasoning_tokens,
                    "retrieved_ids": resp.retrieved_ids,
                    "retrieved_scores": resp.retrieved_scores,
                    "answer": resp.answer,
                    "deterministic": det,
                    "judge_version": None,
                    "judge_rubric_version": None,
                    "judge_verdict": None,
                    "judge_usage": None,
                    "reviewer_override": None,
                    "latency_ms": resp.latency_ms,
                    "target_usage": target_usage,
                    "cost_estimate_usd": cost_usd,
                    "cost_is_estimate": True,
                    "pricing_version": PRICING_VERSION,
                    "retries": prior_retries + resp.retries,
                    "provider_attempts": provider_attempts,
                    "unpriced_attempts": unpriced_attempts,
                    "attempt_log": combined_attempt_log,
                    "attempt_status": resp.attempt_status,
                    "error_message": resp.error_message,
                }
            )

    records_path = out_dir / "records.jsonl"
    records_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    per_version = {v: summarize_version(records, v) for v in versions}
    total_expected = len(cases) * len(configs)
    total_completed = sum(1 for r in records if r["attempt_status"] == "completed")
    incomplete = (total_completed < total_expected) or budget.budget_exceeded

    paired = (
        build_paired_comparison(records, versions[0], versions[1])
        if len(versions) >= 2
        else None
    )
    pairwise_comparisons = (
        {
            v: build_paired_comparison(records, versions[0], v)
            for v in versions[1:]
        }
        if len(versions) >= 2
        else {}
    )

    now_utc = datetime.now(timezone.utc).isoformat()
    cumulative_attempts = prior_cumulative_attempts + budget.attempts_used
    resume_history = list(prior_resume_history)
    if resume:
        resume_history.append(
            {
                "resumed_at_utc": now_utc,
                "reused_completed_records": reused_completed_count,
                "newly_attempted_records": newly_attempted_count,
                "newly_completed_records": newly_completed_count,
                "provider_attempts_this_pass": budget.attempts_used,
                "max_requests_this_pass": max_requests,
                "budget_exceeded_this_pass": budget.budget_exceeded,
            }
        )

    manifest = {
        "run_id": resolved_run_id,
        "created_at_utc": prior_created_at or now_utc,
        "updated_at_utc": now_utc,
        "mode": "dry_run" if dry_run else "live",
        "dataset_version": dataset_path.stem,
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha,
        "dataset_raw_sha256": dataset_raw_sha,
        "dataset_case_counts": validation["case_counts"],
        "corpus_version": retriever.corpus_version,
        "corpus_path": str(corpus_path),
        "corpus_sha256": corpus_sha,
        "corpus_raw_sha256": corpus_raw_sha,
        "boundary_policy": {
            **policy.to_dict(),
            "validation_passed": validation["validation_passed"],
            "violation_count": validation["violation_count"],
            "reserved_passages_retrieved_count": reserved_passages_retrieved_count,
        },
        "pricing_version": PRICING_VERSION,
        "budget": {
            "max_requests": max_requests,
            "requests_made": budget.attempts_used,
            "provider_attempts_made": budget.attempts_used,
            "cumulative_provider_attempts": cumulative_attempts,
            "max_retries_per_call": max_retries,
            "budget_exceeded": budget.budget_exceeded,
        },
        "resume_history": resume_history,
        "total_expected_records": total_expected,
        "total_completed_records": total_completed,
        "incomplete": incomplete,
        "configs": {v: TARGET_CONFIGS[v].to_dict() for v in versions},
        "per_version_summary": per_version,
        "paired_comparison": paired,
        "pairwise_comparisons": pairwise_comparisons,
        "artifacts": {
            "records_jsonl": str(records_path),
            "comparison_summary_md": str(out_dir / "comparison_summary.md"),
        },
    }

    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    if paired is not None:
        (out_dir / "comparison_summary.md").write_text(
            render_comparison_markdown(manifest),
            encoding="utf-8",
            newline="\n",
        )

    print(
        f"Run '{resolved_run_id}' finished | completed={total_completed}/{total_expected} "
        f"| provider_attempts={budget.attempts_used} (cumulative={cumulative_attempts}) "
        f"| incomplete={incomplete}"
    )
    if resume:
        print(
            f"  Resume summary: reused_completed={reused_completed_count} "
            f"| newly_attempted={newly_attempted_count} | newly_completed={newly_completed_count}"
        )
    for v in versions:
        s = per_version[v]
        print(
            f"  {v}: det_pass={s['deterministic_pass_count']}/{s['total_cases']} "
            f"| attempts={s['provider_attempts_total']} (retries={s['retries_total']}, unpriced={s['unpriced_attempts_count']}) "
            f"| tokens={s['target_usage']['prompt_tokens']}in/{s['target_usage']['completion_tokens']}out "
            f"| est_cost=${s['estimated_cost_usd']:.6f} | p50={s['latency_ms']['p50']}ms "
            f"| reasons={s['reason_code_counts']}"
        )
    if paired is not None:
        print(
            f"  Paired diff: regressions={paired['candidate_regressions_count']} "
            f"| improvements={paired['candidate_improvements_count']} "
            f"| incomplete_pairs={paired['incomplete_pairs']} "
            f"| both_pass={paired['both_pass']} | both_fail={paired['both_fail']}"
        )
    print(f"Outputs written to: {out_dir}")
    return out_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TrustLens V1 headless CLI runner for paired Baseline vs. Candidate evaluation."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument(
        "--versions",
        nargs="+",
        default=["v1_baseline", "v2_candidate"],
        choices=list(TARGET_CONFIGS.keys()),
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Shortcut to run all 4 ablation variants (v1_baseline, v2a_depth_only, v2b_prompt_only, v2_candidate).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Run offline mock without API calls.")
    parser.add_argument("--model", type=str, default=None, help="Override DEEPSEEK_MODEL from .env.")
    parser.add_argument(
        "--max-requests",
        type=int,
        default=65,
        help="Hard cap on target provider attempts (including retries) for this pass.",
    )
    parser.add_argument("--max-retries", type=int, default=2, help="Max retries per failed API call.")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-request timeout in seconds.")
    parser.add_argument("--limit", type=int, default=None, help="Optional: run only first N cases.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional custom run folder name.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an incomplete run (--run-id required), keeping completed records untouched.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="auto",
        choices=["auto", "pilot", "held_out", "all"],
        help="Corpus split boundary policy (default 'auto' infers pilot vs held_out from dataset name).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate dataset/corpus split boundary and print fingerprints without making any model calls.",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Re-run deterministic checks on an existing records.jsonl to prove reproducibility.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.replay is not None:
        ok = replay_records(args.replay)
        return 0 if ok else 1

    if args.validate_only:
        try:
            summary = validate_inputs(
                dataset_path=args.dataset,
                corpus_path=args.corpus,
                split=args.split,
                limit=args.limit,
            )
        except BoundaryViolationError as exc:
            print(f"VALIDATION FAILED: {exc}")
            return 1
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    selected_versions = list(ABLATION_VERSIONS) if args.ablation else args.versions
    try:
        run_evaluation(
            dataset_path=args.dataset,
            corpus_path=args.corpus,
            runs_dir=args.runs_dir,
            versions=selected_versions,
            dry_run=args.dry_run,
            model=args.model,
            max_requests=args.max_requests,
            max_retries=args.max_retries,
            timeout_s=args.timeout,
            limit=args.limit,
            run_id=args.run_id,
            split=args.split,
            resume=args.resume,
        )
    except (BoundaryViolationError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
