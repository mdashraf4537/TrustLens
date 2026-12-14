"""Single-variable ablation diagnostics: separating retrieval-depth vs. prompt changes.

Compares `v2a_depth_only` (top_k=2, strict prompt) and `v2b_prompt_only`
(top_k=5, compact prompt) — plus optional combined `v2_candidate` — against
the same `v1_baseline` on the same frozen run, classifying every completed case
where baseline passed into:
  - depth_only_breaks:    broken ONLY by cutting retrieval depth (top_k 5 -> 2)
  - prompt_only_breaks:   broken ONLY by softening the grounding prompt
  - shared_breaks:        broken independently by BOTH interventions
  - combined_only_breaks: broken ONLY when both changes are applied together
  - no_regression:        all variants passed
  - baseline_already_failed: baseline itself failed (kept separate)
  - incomplete_cases:     excluded from regression counts (missing/skipped output)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from trustlens.runner import load_jsonl

ROOT = Path(__file__).resolve().parent.parent.parent


def _judge_overall_pass(judge_row: dict | None) -> bool | None:
    if not judge_row or judge_row.get("attempt_status") != "completed":
        return None
    verdict = judge_row.get("verdict")
    if not verdict:
        return None
    vals = [
        verdict.get("behavior_verdict"),
        verdict.get("correctness_verdict"),
        verdict.get("groundedness_verdict"),
    ]
    if "fail" in vals:
        return False
    if "uncertain" in vals:
        return None
    return True


def _variant_outcome(
    rec: dict,
    judge_row: dict | None,
    *,
    use_judge: bool,
) -> dict:
    """Compute pass/fail signal for one variant record (code checks + optional judge)."""
    det_pass = bool(rec["deterministic"]["deterministic_pass"])
    det_reasons = list(rec["deterministic"]["reason_codes"])
    j_pass = _judge_overall_pass(judge_row) if use_judge else None
    jv = judge_row.get("verdict") if (use_judge and judge_row and judge_row.get("attempt_status") == "completed") else None

    failed_by: list[str] = []
    if not det_pass:
        failed_by.append("deterministic")
    if use_judge and j_pass is False:
        failed_by.append("judge")

    overall_pass = len(failed_by) == 0
    return {
        "overall_pass": overall_pass,
        "failed_by": failed_by,
        "det_pass": det_pass,
        "det_reasons": det_reasons,
        "judge_pass": j_pass,
        "judge_verdict": jv,
        "retrieved_ids": list(rec.get("retrieved_ids", [])),
        "answer": rec.get("answer", ""),
    }


def _supporting_ranks(supporting_ids: list[str], retrieved_ids: list[str]) -> dict[str, int | None]:
    """Return 1-based retrieval rank for each supporting passage ID (or None if unretrieved)."""
    ranks: dict[str, int | None] = {}
    for pid in supporting_ids:
        ranks[pid] = retrieved_ids.index(pid) + 1 if pid in retrieved_ids else None
    return ranks


def run_ablation_analysis(
    *,
    run_dir: Path,
    baseline_version: str = "v1_baseline",
    depth_only_version: str = "v2a_depth_only",
    prompt_only_version: str = "v2b_prompt_only",
    combined_version: str = "v2_candidate",
    use_judge: bool = True,
) -> tuple[Path, Path]:
    """Analyze a multi-variant run and export ablation_report.json + ablation_report.md."""
    records_path = run_dir / "records.jsonl"
    manifest_path = run_dir / "run_manifest.json"
    if not records_path.exists() or not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing records.jsonl or run_manifest.json in {run_dir}"
        )

    records = load_jsonl(records_path)
    run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    judge_results_path = run_dir / "judge_results.jsonl"
    judge_map: dict[tuple[str, str], dict] = {}
    judge_available = False
    if use_judge and judge_results_path.exists():
        for row in load_jsonl(judge_results_path):
            judge_map[(row["case_id"], row["target_version"])] = row
        judge_available = len(judge_map) > 0

    by_case: dict[str, dict[str, dict]] = {}
    available_versions: set[str] = set()
    for rec in records:
        by_case.setdefault(rec["case_id"], {})[rec["target_version"]] = rec
        available_versions.add(rec["target_version"])

    required = [baseline_version, depth_only_version, prompt_only_version]
    missing_versions = [v for v in required if v not in available_versions]
    if missing_versions:
        raise ValueError(
            f"Run '{run_dir.name}' is missing required ablation variants: {missing_versions}. "
            f"Found versions: {sorted(available_versions)}. "
            "Run with: python run_eval.py --ablation"
        )

    has_combined = combined_version in available_versions
    compared_versions = required + ([combined_version] if has_combined else [])

    depth_only_breaks: list[dict] = []
    prompt_only_breaks: list[dict] = []
    shared_breaks: list[dict] = []
    combined_only_breaks: list[dict] = []
    no_regression: list[str] = []
    baseline_already_failed: list[str] = []
    incomplete_cases: list[dict] = []

    for cid in sorted(by_case):
        case_map = by_case[cid]
        statuses = {
            v: (case_map[v]["attempt_status"] if v in case_map else "missing")
            for v in compared_versions
        }
        if any(st != "completed" for st in statuses.values()):
            incomplete_cases.append({"case_id": cid, "statuses": statuses})
            continue

        base_rec = case_map[baseline_version]
        depth_rec = case_map[depth_only_version]
        prompt_rec = case_map[prompt_only_version]
        comb_rec = case_map[combined_version] if has_combined else None

        base_out = _variant_outcome(
            base_rec, judge_map.get((cid, baseline_version)), use_judge=judge_available
        )
        depth_out = _variant_outcome(
            depth_rec, judge_map.get((cid, depth_only_version)), use_judge=judge_available
        )
        prompt_out = _variant_outcome(
            prompt_rec, judge_map.get((cid, prompt_only_version)), use_judge=judge_available
        )
        comb_out = (
            _variant_outcome(
                comb_rec, judge_map.get((cid, combined_version)), use_judge=judge_available
            )
            if comb_rec is not None
            else None
        )

        if not base_out["overall_pass"]:
            baseline_already_failed.append(cid)
            continue

        depth_failed = not depth_out["overall_pass"]
        prompt_failed = not prompt_out["overall_pass"]
        comb_failed = (not comb_out["overall_pass"]) if comb_out is not None else False

        case_entry = {
            "case_id": cid,
            "topic": base_rec["topic"],
            "expected_behavior": base_rec["expected_behavior"],
            "question": base_rec["question"],
            "supporting_passage_ids": base_rec["supporting_passage_ids"],
            "baseline_supporting_ranks": _supporting_ranks(
                base_rec["supporting_passage_ids"], base_out["retrieved_ids"]
            ),
            "baseline": base_out,
            "depth_only": depth_out,
            "prompt_only": prompt_out,
            **({"combined": comb_out} if comb_out is not None else {}),
        }

        if depth_failed and prompt_failed:
            shared_breaks.append(case_entry)
        elif depth_failed:
            depth_only_breaks.append(case_entry)
        elif prompt_failed:
            prompt_only_breaks.append(case_entry)
        elif has_combined and comb_failed:
            combined_only_breaks.append(case_entry)
        else:
            no_regression.append(cid)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_manifest["run_id"],
        "dataset_version": run_manifest["dataset_version"],
        "corpus_version": run_manifest["corpus_version"],
        "boundary_policy_name": (run_manifest.get("boundary_policy") or {}).get("policy_name"),
        "signals_used": "deterministic+judge" if judge_available else "deterministic_only",
        "variants": {
            "baseline": baseline_version,
            "depth_only": depth_only_version,
            "prompt_only": prompt_only_version,
            "combined": combined_version if has_combined else None,
        },
        "counts": {
            "total_cases": len(by_case),
            "completed_cases": len(by_case) - len(incomplete_cases),
            "incomplete_cases": len(incomplete_cases),
            "baseline_passed": len(by_case) - len(incomplete_cases) - len(baseline_already_failed),
            "baseline_already_failed": len(baseline_already_failed),
            "depth_only_breaks": len(depth_only_breaks),
            "prompt_only_breaks": len(prompt_only_breaks),
            "shared_breaks": len(shared_breaks),
            "combined_only_breaks": len(combined_only_breaks),
            "no_regression": len(no_regression),
        },
        "depth_only_breaks": depth_only_breaks,
        "prompt_only_breaks": prompt_only_breaks,
        "shared_breaks": shared_breaks,
        "combined_only_breaks": combined_only_breaks,
        "incomplete_cases": incomplete_cases,
    }

    json_path = run_dir / "ablation_report.json"
    json_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    md_path = run_dir / "ablation_report.md"
    md_path.write_text(
        render_ablation_markdown(payload),
        encoding="utf-8",
        newline="\n",
    )

    c = payload["counts"]
    print(
        f"Ablation analysis complete ({payload['signals_used']}) -> {md_path}\n"
        f"  completed={c['completed_cases']}/{c['total_cases']} | baseline_passed={c['baseline_passed']} | "
        f"depth_only_breaks={c['depth_only_breaks']} | prompt_only_breaks={c['prompt_only_breaks']} | "
        f"shared_breaks={c['shared_breaks']} | combined_only_breaks={c['combined_only_breaks']} | "
        f"incomplete={c['incomplete_cases']}"
    )
    return json_path, md_path


def _format_example(title: str, item: dict) -> list[str]:
    lines = [
        f"### {title}: `{item['case_id']}` (`{item['topic']}`, expected: `{item['expected_behavior']}`)",
        "",
        f"- **Question:** {item['question']}",
        f"- **Supporting Passages & Baseline Ranks:** `{item['baseline_supporting_ranks']}`",
        f"- **Baseline (`v1_baseline`):** pass=`{item['baseline']['overall_pass']}` | retrieved=`{item['baseline']['retrieved_ids']}` | det=`{item['baseline']['det_reasons']}`",
        f"- **Depth-Only (`v2a_depth_only`, top_k=2, strict prompt):** pass=`{item['depth_only']['overall_pass']}` | failed_by=`{item['depth_only']['failed_by']}` | retrieved=`{item['depth_only']['retrieved_ids']}` | det=`{item['depth_only']['det_reasons']}`",
        f"- **Prompt-Only (`v2b_prompt_only`, top_k=5, compact prompt):** pass=`{item['prompt_only']['overall_pass']}` | failed_by=`{item['prompt_only']['failed_by']}` | retrieved=`{item['prompt_only']['retrieved_ids']}` | det=`{item['prompt_only']['det_reasons']}`",
    ]
    if item["prompt_only"].get("judge_verdict"):
        lines.append(
            f"  - Prompt-only judge evidence: _{item['prompt_only']['judge_verdict'].get('evidence_excerpt', '')}_"
        )
    if item["depth_only"].get("judge_verdict"):
        lines.append(
            f"  - Depth-only judge evidence: _{item['depth_only']['judge_verdict'].get('evidence_excerpt', '')}_"
        )
    if "combined" in item:
        lines.append(
            f"- **Combined (`v2_candidate`, top_k=2, compact prompt):** pass=`{item['combined']['overall_pass']}` | failed_by=`{item['combined']['failed_by']}` | retrieved=`{item['combined']['retrieved_ids']}`"
        )
    lines.append("")
    return lines


def render_ablation_markdown(payload: dict) -> str:
    c = payload["counts"]
    lines = [
        f"# TrustLens Single-Variable Ablation Report (`{payload['run_id']}`)",
        "",
        f"- **Dataset:** `{payload['dataset_version']}` | **Corpus:** `{payload['corpus_version']}` | **Boundary Policy:** `{payload['boundary_policy_name']}`",
        f"- **Signals Used:** `{payload['signals_used']}`",
        f"- **Variants Compared:** baseline=`{payload['variants']['baseline']}`, depth-only=`{payload['variants']['depth_only']}`, prompt-only=`{payload['variants']['prompt_only']}`, combined=`{payload['variants']['combined']}`",
        "",
        "## Attribution Breakdown (Among Completed Cases Where Baseline Passed)",
        "",
        "| Failure Category | Count | Meaning |",
        "| :--- | :---: | :--- |",
        f"| **Depth-Only Breaks** (`v2a_depth_only` fails, `v2b_prompt_only` passes) | {c['depth_only_breaks']} | Caused strictly by cutting retrieval `top_k` from 5 → 2 |",
        f"| **Prompt-Only Breaks** (`v2b_prompt_only` fails, `v2a_depth_only` passes) | {c['prompt_only_breaks']} | Caused strictly by softening the grounding/clarify/abstain prompt |",
        f"| **Shared Breaks** (both `v2a_depth_only` and `v2b_prompt_only` fail) | {c['shared_breaks']} | Both interventions independently break the case |",
        f"| **Combined-Only Breaks** (only `v2_candidate` fails) | {c['combined_only_breaks']} | Interaction effect when both changes occur together |",
        f"| **No Regression** | {c['no_regression']} | All compared variants passed |",
        f"| **Baseline Already Failed** | {c['baseline_already_failed']} | Excluded from regression attribution |",
        f"| **Incomplete Cases** | {c['incomplete_cases']} | Excluded from regression flags (missing/skipped output) |",
        "",
        "## Representative Diagnostic Examples",
        "",
    ]

    if payload["depth_only_breaks"]:
        lines.extend(_format_example("Depth-Only Break", payload["depth_only_breaks"][0]))
    else:
        lines.extend(["### Depth-Only Break", "", "_No depth-only regressions observed._", ""])

    if payload["prompt_only_breaks"]:
        lines.extend(_format_example("Prompt-Only Break", payload["prompt_only_breaks"][0]))
    else:
        lines.extend(
            [
                "### Prompt-Only Break",
                "",
                "_No prompt-only regressions observed with current signals (run `python run_judge.py` if only deterministic checks were run)._",
                "",
            ]
        )

    if payload["shared_breaks"]:
        lines.extend(_format_example("Shared Break", payload["shared_breaks"][0]))
    else:
        lines.extend(["### Shared Break", "", "_No shared breaks observed (retrieval-depth and prompt effects were cleanly separated)._", ""])

    if payload["combined_only_breaks"]:
        lines.extend(_format_example("Combined-Only Break", payload["combined_only_breaks"][0]))

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze single-variable ablation (depth-only vs. prompt-only vs. baseline)."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to runs/<run_id> folder.")
    parser.add_argument(
        "--deterministic-only",
        action="store_true",
        help="Ignore judge_results.jsonl and attribute only deterministic check regressions.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_ablation_analysis(
        run_dir=args.run_dir,
        use_judge=not args.deterministic_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
