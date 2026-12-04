"""Thin CLI runner for TrustLens V1 offline paired regression evaluation.

Runs Baseline (v1_baseline) and Candidate (v2_candidate) on the same frozen
dataset and corpus, preserves paired case IDs, enforces request/retry budgets,
runs deterministic checks, and exports:
  - runs/<run_id>/records.jsonl
  - runs/<run_id>/run_manifest.json
  - runs/<run_id>/comparison_summary.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from trustlens.assistant import TargetAdapter
from trustlens.checks import run_deterministic_checks
from trustlens.configs import TARGET_CONFIGS, TargetConfig
from trustlens.pricing import PRICING_VERSION
from trustlens.retriever import BM25Retriever

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CORPUS = ROOT / "corpus" / "passages.json"
DEFAULT_DATASET = ROOT / "data" / "pilot_v1.jsonl"
DEFAULT_RUNS_DIR = ROOT / "runs"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
    """Pair Baseline and Candidate records by case_id and classify diffs."""
    by_pair: dict[str, dict[str, dict]] = {}
    for rec in records:
        by_pair.setdefault(rec["case_id"], {})[rec["target_version"]] = rec

    regressions: list[dict] = []
    improvements: list[dict] = []
    both_pass = 0
    both_fail = 0
    incomplete_pairs = 0

    for case_id in sorted(by_pair):
        pair = by_pair[case_id]
        base = pair.get(baseline_version)
        cand = pair.get(candidate_version)
        if not base or not cand:
            incomplete_pairs += 1
            continue
        if base["attempt_status"] != "completed" or cand["attempt_status"] != "completed":
            incomplete_pairs += 1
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
        "both_pass": both_pass,
        "both_fail": both_fail,
        "candidate_regressions_count": len(regressions),
        "candidate_improvements_count": len(improvements),
        "incomplete_pairs": incomplete_pairs,
        "candidate_regressions": regressions,
        "candidate_improvements": improvements,
    }


def summarize_version(records: list[dict], version: str) -> dict:
    subset = [r for r in records if r["target_version"] == version]
    latencies = [r["latency_ms"] for r in subset if r["attempt_status"] == "completed"]
    status_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    prompt_total = 0
    completion_total = 0
    cached_total = 0
    missing_usage_count = 0
    cost_total = 0.0
    cost_missing_count = 0
    retries_total = 0
    observed_models: set[str] = set()
    det_pass = 0

    for r in subset:
        st = r["attempt_status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        retries_total += r["retries"]
        if r["observed_model"]:
            observed_models.add(r["observed_model"])

        usage = r["target_usage"]
        if usage["missing_usage"]:
            missing_usage_count += 1
        else:
            prompt_total += usage["prompt_tokens"] or 0
            completion_total += usage["completion_tokens"] or 0
            cached_total += usage["cached_tokens"] or 0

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
        "retries_total": retries_total,
        "observed_models": sorted(observed_models),
        "latency_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
        "target_usage": {
            "prompt_tokens": prompt_total,
            "completion_tokens": completion_total,
            "cached_tokens": cached_total,
            "missing_usage_cases": missing_usage_count,
        },
        "estimated_cost_usd": round(cost_total, 6),
        "cost_is_estimate": True,
        "cost_missing_cases": cost_missing_count,
    }


def render_comparison_markdown(manifest: dict) -> str:
    comp = manifest["paired_comparison"]
    b_sum = manifest["per_version_summary"][comp["baseline_version"]]
    c_sum = manifest["per_version_summary"][comp["candidate_version"]]

    lines = [
        f"# TrustLens Paired Run Summary (`{manifest['run_id']}`)",
        "",
        f"- **Status:** {'INCOMPLETE (human review required)' if manifest['incomplete'] else 'COMPLETE'}",
        f"- **Dataset:** `{manifest['dataset_version']}` (`{manifest['dataset_sha256'][:12]}`)",
        f"- **Corpus:** `{manifest['corpus_version']}` (`{manifest['corpus_sha256'][:12]}`)",
        f"- **Mode:** `{manifest['mode']}` | **Pricing version:** `{manifest['pricing_version']}` (all costs are estimates)",
        "",
        "## Version Overview (Deterministic Checks Only — Before LLM Judge)",
        "",
        "| Metric | Baseline (`v1_baseline`) | Candidate (`v2_candidate`) |",
        "| :--- | :---: | :---: |",
        f"| Deterministic Pass | {b_sum['deterministic_pass_count']}/{b_sum['total_cases']} ({b_sum['deterministic_pass_rate']*100:.1f}%) | {c_sum['deterministic_pass_count']}/{c_sum['total_cases']} ({c_sum['deterministic_pass_rate']*100:.1f}%) |",
        f"| Completed / Total | {b_sum['status_counts'].get('completed', 0)}/{b_sum['total_cases']} | {c_sum['status_counts'].get('completed', 0)}/{c_sum['total_cases']} |",
        f"| Retries | {b_sum['retries_total']} | {c_sum['retries_total']} |",
        f"| Latency p50 / p95 (ms) | {b_sum['latency_ms']['p50']} / {b_sum['latency_ms']['p95']} | {c_sum['latency_ms']['p50']} / {c_sum['latency_ms']['p95']} |",
        f"| Target Tokens (in / out) | {b_sum['target_usage']['prompt_tokens']} / {b_sum['target_usage']['completion_tokens']} | {c_sum['target_usage']['prompt_tokens']} / {c_sum['target_usage']['completion_tokens']} |",
        f"| Estimated Cost (USD) | ${b_sum['estimated_cost_usd']:.6f} | ${c_sum['estimated_cost_usd']:.6f} |",
        f"| Reason Codes | `{b_sum['reason_code_counts']}` | `{c_sum['reason_code_counts']}` |",
        "",
        "## Paired Comparison",
        "",
        f"- **Both Pass:** {comp['both_pass']}",
        f"- **Both Fail:** {comp['both_fail']}",
        f"- **Candidate Regressions (Baseline PASS -> Candidate FAIL):** {comp['candidate_regressions_count']}",
        f"- **Candidate Improvements (Baseline FAIL -> Candidate PASS):** {comp['candidate_improvements_count']}",
        f"- **Incomplete Pairs:** {comp['incomplete_pairs']}",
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
) -> Path:
    load_dotenv(ROOT / ".env")

    cases = load_jsonl(dataset_path)
    if limit is not None:
        cases = cases[:limit]

    retriever = BM25Retriever.from_json(corpus_path)
    adapter = TargetAdapter(
        retriever=retriever,
        dry_run=dry_run,
        model=model,
        timeout_s=timeout_s,
        max_retries=max_retries,
    )

    configs: list[TargetConfig] = [TARGET_CONFIGS[v] for v in versions]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    mode_tag = "dryrun" if dry_run else "live"
    resolved_run_id = run_id or f"{dataset_path.stem}_{mode_tag}_{timestamp}"
    out_dir = runs_dir / resolved_run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_sha = sha256_file(dataset_path)
    corpus_sha = sha256_file(corpus_path)

    records: list[dict] = []
    requests_made = 0
    budget_exceeded = False

    for case in cases:
        for cfg in configs:
            if requests_made >= max_requests:
                budget_exceeded = True
                retrieved = retriever.retrieve(case["question"], top_k=cfg.top_k)
                retrieved_ids = [r.passage.id for r in retrieved]
                retrieved_scores = {r.passage.id: r.score for r in retrieved}
                attempt_status = "skipped"
                answer = ""
                observed_model = adapter.model
                latency_ms = 0.0
                target_usage = {
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "cached_tokens": 0,
                    "missing_usage": True,
                }
                cost_usd = None
                retries = 0
                error_msg = f"Skipped: reached --max-requests budget cap ({max_requests})."
            else:
                requests_made += 1
                resp = adapter.ask(case["question"], cfg)
                retrieved_ids = resp.retrieved_ids
                retrieved_scores = resp.retrieved_scores
                attempt_status = resp.attempt_status
                answer = resp.answer
                observed_model = resp.observed_model
                latency_ms = resp.latency_ms
                target_usage = {
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "cached_tokens": resp.cached_tokens,
                    "missing_usage": resp.missing_usage,
                }
                cost_usd = resp.cost_estimate_usd
                retries = resp.retries
                error_msg = resp.error_message

            det = run_deterministic_checks(
                attempt_status=attempt_status,
                answer=answer,
                expected_behavior=case["expected_behavior"],
                supporting_passage_ids=case["supporting_passage_ids"],
                retrieved_ids=retrieved_ids,
            )

            records.append(
                {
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
                    "observed_model": observed_model,
                    "retrieved_ids": retrieved_ids,
                    "retrieved_scores": retrieved_scores,
                    "answer": answer,
                    "deterministic": det,
                    "judge_version": None,
                    "judge_rubric_version": None,
                    "judge_verdict": None,
                    "judge_usage": None,
                    "reviewer_override": None,
                    "latency_ms": latency_ms,
                    "target_usage": target_usage,
                    "cost_estimate_usd": cost_usd,
                    "cost_is_estimate": True,
                    "pricing_version": PRICING_VERSION,
                    "retries": retries,
                    "attempt_status": attempt_status,
                    "error_message": error_msg,
                }
            )

    records_path = out_dir / "records.jsonl"
    records_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )

    per_version = {v: summarize_version(records, v) for v in versions}
    total_expected = len(cases) * len(configs)
    total_completed = sum(1 for r in records if r["attempt_status"] == "completed")
    incomplete = (total_completed < total_expected) or budget_exceeded

    paired = (
        build_paired_comparison(records, versions[0], versions[1])
        if len(versions) >= 2
        else None
    )

    manifest = {
        "run_id": resolved_run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "dry_run" if dry_run else "live",
        "dataset_version": dataset_path.stem,
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha,
        "corpus_version": retriever.corpus_version,
        "corpus_path": str(corpus_path),
        "corpus_sha256": corpus_sha,
        "pricing_version": PRICING_VERSION,
        "budget": {
            "max_requests": max_requests,
            "requests_made": requests_made,
            "max_retries_per_call": max_retries,
            "budget_exceeded": budget_exceeded,
        },
        "total_expected_records": total_expected,
        "total_completed_records": total_completed,
        "incomplete": incomplete,
        "configs": {v: TARGET_CONFIGS[v].to_dict() for v in versions},
        "per_version_summary": per_version,
        "paired_comparison": paired,
        "artifacts": {
            "records_jsonl": str(records_path),
            "comparison_summary_md": str(out_dir / "comparison_summary.md"),
        },
    }

    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if paired is not None:
        (out_dir / "comparison_summary.md").write_text(
            render_comparison_markdown(manifest),
            encoding="utf-8",
        )

    print(
        f"Run '{resolved_run_id}' finished | completed={total_completed}/{total_expected} "
        f"| incomplete={incomplete}"
    )
    for v in versions:
        s = per_version[v]
        print(
            f"  {v}: det_pass={s['deterministic_pass_count']}/{s['total_cases']} "
            f"| tokens={s['target_usage']['prompt_tokens']}in/{s['target_usage']['completion_tokens']}out "
            f"| est_cost=${s['estimated_cost_usd']:.6f} | p50={s['latency_ms']['p50']}ms "
            f"| reasons={s['reason_code_counts']}"
        )
    if paired is not None:
        print(
            f"  Paired diff: regressions={paired['candidate_regressions_count']} "
            f"| improvements={paired['candidate_improvements_count']} "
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
    parser.add_argument("--dry-run", action="store_true", help="Run offline mock without API calls.")
    parser.add_argument("--model", type=str, default=None, help="Override DEEPSEEK_MODEL from .env.")
    parser.add_argument("--max-requests", type=int, default=65, help="Hard cap on target API calls.")
    parser.add_argument("--max-retries", type=int, default=2, help="Max retries per failed API call.")
    parser.add_argument("--timeout", type=float, default=45.0, help="Per-request timeout in seconds.")
    parser.add_argument("--limit", type=int, default=None, help="Optional: run only first N cases.")
    parser.add_argument("--run-id", type=str, default=None, help="Optional custom run folder name.")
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

    run_evaluation(
        dataset_path=args.dataset,
        corpus_path=args.corpus,
        runs_dir=args.runs_dir,
        versions=args.versions,
        dry_run=args.dry_run,
        model=args.model,
        max_requests=args.max_requests,
        max_retries=args.max_retries,
        timeout_s=args.timeout,
        limit=args.limit,
        run_id=args.run_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
