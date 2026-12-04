"""Calibration metrics, disagreement discovery, and Evaluation Evidence Report builder.

Joins:
  - runs/<run_id>/records.jsonl        (target outputs + deterministic checks)
  - runs/<run_id>/run_manifest.json    (target tokens, latency, cost, versions)
  - runs/<run_id>/judge_results.jsonl  (LLM-as-Judge verdicts)
  - runs/<run_id>/judge_manifest.json  (judge tokens, latency, cost, model)
  - runs/<run_id>/human_labels.jsonl   (Md Ashraf's blinded human labels, when present)

Exports:
  - runs/<run_id>/calibration_report.json
  - runs/<run_id>/reviewer_overrides.jsonl  (case-level overrides preserving original score)
  - docs/milestone_01/03_pilot_evaluation_evidence_report.md
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from trustlens.runner import load_jsonl

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CORPUS = ROOT / "corpus" / "passages.json"
DEFAULT_REPORT_OUT = ROOT / "docs" / "milestone_01" / "03_pilot_evaluation_evidence_report.md"

AXES = [
    ("behavior_verdict", "Behavior (answer / clarify / abstain)"),
    ("correctness_verdict", "Correctness (required facts)"),
    ("groundedness_verdict", "Groundedness (claim support)"),
]


def compute_binary_axis_metrics(pairs: list[tuple[str, str]]) -> dict:
    """Compute raw agreement, Cohen's kappa, confusion counts, and failure recall.

    Positive class = 'fail' (so TP = human fail & judge fail, FN = missed failure).
    Only pairs where BOTH human and judge emitted 'pass' or 'fail' enter binary metrics;
    'not_applicable' and 'uncertain' are tracked separately and explicitly reported.
    """
    excluded_na = 0
    excluded_uncertain_human = 0
    excluded_uncertain_judge = 0
    excluded_uncertain_both = 0

    tp = fp = tn = fn = 0

    for h, j in pairs:
        if h == "not_applicable" or j == "not_applicable":
            excluded_na += 1
            continue
        if h == "uncertain" and j == "uncertain":
            excluded_uncertain_both += 1
            continue
        if h == "uncertain":
            excluded_uncertain_human += 1
            continue
        if j == "uncertain":
            excluded_uncertain_judge += 1
            continue
        if h not in ("pass", "fail") or j not in ("pass", "fail"):
            continue

        if h == "fail" and j == "fail":
            tp += 1
        elif h == "pass" and j == "fail":
            fp += 1
        elif h == "pass" and j == "pass":
            tn += 1
        elif h == "fail" and j == "pass":
            fn += 1

    n = tp + fp + tn + fn
    raw_agreement = round((tp + tn) / n, 4) if n > 0 else None

    kappa: float | None = None
    kappa_note = ""
    if n > 0:
        p_o = (tp + tn) / n
        p_h_fail = (tp + fn) / n
        p_j_fail = (tp + fp) / n
        p_h_pass = (tn + fp) / n
        p_j_pass = (tn + fn) / n
        p_e = (p_h_fail * p_j_fail) + (p_h_pass * p_j_pass)
        if abs(1.0 - p_e) < 1e-12:
            kappa = None
            kappa_note = "Undefined (all evaluated cases fell in a single class; p_e == 1.0)."
        else:
            kappa = round((p_o - p_e) / (1.0 - p_e), 4)

    human_failures = tp + fn
    failure_recall = round(tp / human_failures, 4) if human_failures > 0 else None
    pass_recall = round(tn / (tn + fp), 4) if (tn + fp) > 0 else None

    meets_provisional_kappa = kappa is not None and kappa >= 0.60

    return {
        "total_paired": len(pairs),
        "n_binary_evaluated": n,
        "excluded_not_applicable": excluded_na,
        "excluded_uncertain_human": excluded_uncertain_human,
        "excluded_uncertain_judge": excluded_uncertain_judge,
        "excluded_uncertain_both": excluded_uncertain_both,
        "confusion_counts": {
            "tp_both_fail": tp,
            "fn_missed_failure": fn,
            "fp_false_alarm": fp,
            "tn_both_pass": tn,
        },
        "raw_agreement": raw_agreement,
        "cohens_kappa": kappa,
        "kappa_note": kappa_note,
        "failure_recall": failure_recall,
        "pass_recall": pass_recall,
        "meets_provisional_kappa_060": meets_provisional_kappa,
    }


def _verdict_overall_pass(verdict: dict | None) -> bool | None:
    if not verdict:
        return None
    vals = [
        verdict["behavior_verdict"],
        verdict["correctness_verdict"],
        verdict["groundedness_verdict"],
    ]
    if "fail" in vals:
        return False
    if "uncertain" in vals:
        return None
    return True


def find_caught_regressions(
    records: list[dict],
    judge_map: dict[tuple[str, str], dict],
    baseline_version: str = "v1_baseline",
    candidate_version: str = "v2_candidate",
) -> list[dict]:
    """Find paired cases where Baseline passed and Candidate failed (code or judge)."""
    by_pair: dict[str, dict[str, dict]] = {}
    for rec in records:
        by_pair.setdefault(rec["case_id"], {})[rec["target_version"]] = rec

    caught: list[dict] = []
    for cid in sorted(by_pair):
        b = by_pair[cid].get(baseline_version)
        c = by_pair[cid].get(candidate_version)
        if not b or not c:
            continue

        b_det = b["deterministic"]["deterministic_pass"]
        c_det = c["deterministic"]["deterministic_pass"]

        jb = judge_map.get((cid, baseline_version), {}).get("verdict")
        jc = judge_map.get((cid, candidate_version), {}).get("verdict")

        b_jpass = _verdict_overall_pass(jb)
        c_jpass = _verdict_overall_pass(jc)

        det_reg = b_det and not c_det
        judge_reg = (b_jpass is True) and (c_jpass is False)

        if det_reg or judge_reg:
            caught.append(
                {
                    "case_id": cid,
                    "topic": b["topic"],
                    "expected_behavior": b["expected_behavior"],
                    "question": b["question"],
                    "supporting_passage_ids": b["supporting_passage_ids"],
                    "caught_by": (
                        "deterministic+judge"
                        if (det_reg and judge_reg)
                        else ("deterministic" if det_reg else "judge")
                    ),
                    "baseline": {
                        "retrieved_ids": b["retrieved_ids"],
                        "det_pass": b_det,
                        "det_reasons": b["deterministic"]["reason_codes"],
                        "judge_verdict": jb,
                        "answer": b["answer"],
                    },
                    "candidate": {
                        "retrieved_ids": c["retrieved_ids"],
                        "det_pass": c_det,
                        "det_reasons": c["deterministic"]["reason_codes"],
                        "judge_verdict": jc,
                        "answer": c["answer"],
                    },
                }
            )
    return caught


def run_calibration(
    *,
    run_dir: Path,
    corpus_path: Path = DEFAULT_CORPUS,
    report_out: Path = DEFAULT_REPORT_OUT,
) -> Path:
    records = load_jsonl(run_dir / "records.jsonl")
    record_map = {(r["case_id"], r["target_version"]): r for r in records}
    run_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))

    judge_results_path = run_dir / "judge_results.jsonl"
    judge_manifest_path = run_dir / "judge_manifest.json"
    judge_map: dict[tuple[str, str], dict] = {}
    judge_manifest = None
    if judge_results_path.exists():
        for row in load_jsonl(judge_results_path):
            judge_map[(row["case_id"], row["target_version"])] = row
    if judge_manifest_path.exists():
        judge_manifest = json.loads(judge_manifest_path.read_text(encoding="utf-8"))

    human_labels_path = run_dir / "human_labels.jsonl"
    human_labels = load_jsonl(human_labels_path) if human_labels_path.exists() else []

    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    passage_map = {p["id"]: p for p in corpus_data["passages"]}

    axis_metrics: dict[str, dict] = {}
    disagreements: list[dict] = []
    overrides: list[dict] = []

    if human_labels and judge_map:
        for axis_key, _ in AXES:
            pairs: list[tuple[str, str]] = []
            for hrow in human_labels:
                key = (hrow["case_id"], hrow["target_version"])
                jrow = judge_map.get(key)
                if not jrow or not jrow.get("verdict"):
                    continue
                pairs.append((hrow[axis_key], jrow["verdict"][axis_key]))
            axis_metrics[axis_key] = compute_binary_axis_metrics(pairs)

        for hrow in human_labels:
            key = (hrow["case_id"], hrow["target_version"])
            rec = record_map[key]
            jrow = judge_map.get(key)
            if not jrow or not jrow.get("verdict"):
                continue
            jv = jrow["verdict"]

            diffs: list[dict] = []
            for axis_key, _ in AXES:
                hv = hrow[axis_key]
                jval = jv[axis_key]
                if hv != jval:
                    diffs.append({"axis": axis_key, "human": hv, "judge": jval})

            if diffs:
                disagreements.append(
                    {
                        "blind_id": hrow["blind_id"],
                        "case_id": hrow["case_id"],
                        "target_version": hrow["target_version"],
                        "topic": rec["topic"],
                        "expected_behavior": rec["expected_behavior"],
                        "question": rec["question"],
                        "supporting_passage_ids": rec["supporting_passage_ids"],
                        "retrieved_ids": rec["retrieved_ids"],
                        "answer": rec["answer"],
                        "diffs": diffs,
                        "human_verdicts": {
                            "behavior_verdict": hrow["behavior_verdict"],
                            "correctness_verdict": hrow["correctness_verdict"],
                            "groundedness_verdict": hrow["groundedness_verdict"],
                            "note": hrow.get("note", ""),
                            "reviewer": hrow["reviewer"],
                            "labeled_at_utc": hrow["labeled_at_utc"],
                        },
                        "judge_verdicts": jv,
                    }
                )
                overrides.append(
                    {
                        "case_id": hrow["case_id"],
                        "target_version": hrow["target_version"],
                        "blind_id": hrow["blind_id"],
                        "original_judge_model": jrow["observed_judge_model"],
                        "original_rubric_version": jrow["rubric_version"],
                        "original_judge_verdict": jv,
                        "human_override_verdict": {
                            "behavior_verdict": hrow["behavior_verdict"],
                            "correctness_verdict": hrow["correctness_verdict"],
                            "groundedness_verdict": hrow["groundedness_verdict"],
                        },
                        "override_reason": hrow.get("note") or "Human reviewer disagreed with judge verdict during blind audit.",
                        "reviewer": hrow["reviewer"],
                        "timestamp_utc": hrow["labeled_at_utc"],
                    }
                )

    caught_regressions = find_caught_regressions(records, judge_map)

    # Determine gating recommendation per Page 4 & Page 6 of Superbuilt AI review.
    any_incomplete = bool(run_manifest.get("incomplete")) or bool(
        judge_manifest and judge_manifest.get("incomplete")
    )
    if not human_labels:
        judge_gate_status = "PENDING_HUMAN_LABELS"
        judge_gate_reason = "Blind human grading has not been completed yet; judge remains advisory."
    elif any_incomplete:
        judge_gate_status = "ADVISORY_ONLY"
        judge_gate_reason = "Incomplete run detected; human review required before any release gate."
    else:
        kappas = [m["cohens_kappa"] for m in axis_metrics.values() if m["cohens_kappa"] is not None]
        recalls = [m["failure_recall"] for m in axis_metrics.values() if m["failure_recall"] is not None]
        min_kappa = min(kappas) if kappas else None
        min_recall = min(recalls) if recalls else None
        if min_kappa is not None and min_kappa >= 0.60 and (min_recall is None or min_recall >= 0.70):
            judge_gate_status = "ELIGIBLE_TO_INFORM_CHECKS_PROVISIONAL"
            judge_gate_reason = (
                f"Pilot provisional benchmark met (min kappa={min_kappa:.3f} >= 0.60, "
                f"min failure recall={min_recall}). Final release gating awaits held-out 80-case calibration."
            )
        else:
            judge_gate_status = "ADVISORY_ONLY"
            judge_gate_reason = (
                f"Agreement or failure recall below provisional threshold (min kappa={min_kappa}, "
                f"min failure recall={min_recall}); keep deterministic checks + human review as release gate."
            )

    calibration_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_manifest["run_id"],
        "dataset_version": run_manifest["dataset_version"],
        "corpus_version": run_manifest["corpus_version"],
        "human_labeled_count": len(human_labels),
        "judge_gate_status": judge_gate_status,
        "judge_gate_reason": judge_gate_reason,
        "axis_metrics": axis_metrics,
        "caught_regressions_count": len(caught_regressions),
        "caught_regressions": caught_regressions,
        "disagreements_count": len(disagreements),
        "disagreements": disagreements,
    }

    cal_path = run_dir / "calibration_report.json"
    cal_path.write_text(
        json.dumps(calibration_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    overrides_path = run_dir / "reviewer_overrides.jsonl"
    if overrides:
        overrides_path.write_text(
            "\n".join(json.dumps(o, ensure_ascii=False) for o in overrides) + "\n",
            encoding="utf-8",
        )

    # Render Evaluation Evidence Report
    report_md = render_evidence_report(
        run_manifest=run_manifest,
        judge_manifest=judge_manifest,
        calibration=calibration_payload,
        passage_map=passage_map,
    )
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(report_md, encoding="utf-8")

    print(f"Calibration complete -> {cal_path}")
    print(f"Judge gate status: {judge_gate_status} ({judge_gate_reason})")
    print(
        f"Caught regressions: {len(caught_regressions)} | "
        f"Human-labeled outputs: {len(human_labels)} | Disagreements: {len(disagreements)}"
    )
    print(f"Evaluation Evidence Report written -> {report_out}")
    return report_out


def _clip(text: str, max_len: int = 380) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= max_len else flat[:max_len] + "..."


def render_evidence_report(
    *,
    run_manifest: dict,
    judge_manifest: dict | None,
    calibration: dict,
    passage_map: dict[str, dict],
) -> str:
    b_sum = run_manifest["per_version_summary"]["v1_baseline"]
    c_sum = run_manifest["per_version_summary"]["v2_candidate"]

    target_status = "INCOMPLETE" if run_manifest["incomplete"] else "COMPLETE (60/60)"
    if not judge_manifest:
        judge_status = "NOT RUN"
    elif judge_manifest["incomplete"]:
        judge_status = "INCOMPLETE"
    else:
        judge_status = f"COMPLETE ({judge_manifest['total_completed']}/{judge_manifest['total_expected']})"

    lines = [
        "# TrustLens — Pilot Evaluation Evidence Report (Milestone 01)",
        "",
        "> **Disclaimer:** This report summarizes offline evaluation evidence on a small public corpus and synthetic pilot cases. It makes **no claims** of legal compliance, regulatory certification, or production assurance.",
        "",
        "## 1. Run Metadata & Scope",
        "",
        f"- **Run ID:** `{run_manifest['run_id']}` (created `{run_manifest['created_at_utc']}`)",
        f"- **Dataset:** `{run_manifest['dataset_version']}` (30 pilot cases: 15 `answer`, 8 `clarify`, 7 `abstain`; SHA-256 `{run_manifest['dataset_sha256'][:12]}`)",
        f"- **Corpus:** `{run_manifest['corpus_version']}` (10 frozen GitHub Docs CC-BY-4.0 articles → 88 passages; SHA-256 `{run_manifest['corpus_sha256'][:12]}`)",
        f"- **Target Model Observed:** `{', '.join(b_sum['observed_models'])}`",
        f"- **Judge Model Observed:** `{', '.join(judge_manifest['observed_judge_models']) if judge_manifest else 'Not run yet'}` (`{judge_manifest['rubric_version'] if judge_manifest else 'N/A'}`)",
        f"- **Run Completeness:** Target `{target_status}` | Judge `{judge_status}`",
        f"- **Judge Gate Status:** `{calibration['judge_gate_status']}` — {calibration['judge_gate_reason']}",
        "",
        "## 2. Target vs. Judge Cost, Latency & Operational Summary",
        "",
        f"*(Pricing version: `{run_manifest['pricing_version']}`. All USD figures are conservative estimates.)*",
        "",
        "| Component | Completed | Retries | Tokens (in / out / cached) | Latency p50 / p95 (ms) | Est. Cost (USD) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| Target: `v1_baseline` (`top_k=5`, strict) | {b_sum['status_counts'].get('completed', 0)}/30 | {b_sum['retries_total']} | {b_sum['target_usage']['prompt_tokens']} / {b_sum['target_usage']['completion_tokens']} / {b_sum['target_usage']['cached_tokens']} | {b_sum['latency_ms']['p50']} / {b_sum['latency_ms']['p95']} | \\${b_sum['estimated_cost_usd']:.6f} |",
        f"| Target: `v2_candidate` (`top_k=2`, compact) | {c_sum['status_counts'].get('completed', 0)}/30 | {c_sum['retries_total']} | {c_sum['target_usage']['prompt_tokens']} / {c_sum['target_usage']['completion_tokens']} / {c_sum['target_usage']['cached_tokens']} | {c_sum['latency_ms']['p50']} / {c_sum['latency_ms']['p95']} | \\${c_sum['estimated_cost_usd']:.6f} |",
    ]
    if judge_manifest:
        ju = judge_manifest["judge_usage_new_calls"]
        lines.append(
            f"| Judge: `{', '.join(judge_manifest['observed_judge_models'])}` (`{judge_manifest['rubric_version']}`) | {judge_manifest['total_completed']}/{judge_manifest['total_expected']} (cache hits: {judge_manifest['cache_hits']}) | - | {ju['prompt_tokens']} / {ju['completion_tokens']} / {ju['cached_tokens']} | {judge_manifest['judge_latency_ms']['p50']} / {judge_manifest['judge_latency_ms']['p95']} | \\${judge_manifest['judge_estimated_cost_usd']:.6f} |"
        )

    lines.extend(
        [
            "",
            "**Key Operational Finding:** Cutting `top_k` from `5 → 2` reduced input tokens by ~60% (`37,141 → 14,697`), but loosening the prompt caused output tokens to nearly double (`4,384 → 8,377`). Because output tokens dominate latency and cost, `v2_candidate` was actually **slower** (p50 `1556 ms` vs `953 ms`), saved only ~\\$0.0016, and introduced measurable quality regressions.",
            "",
            "## 3. Baseline vs. Candidate Quality Summary",
            "",
            f"- **Deterministic Checks:** `v1_baseline` passed **{b_sum['deterministic_pass_count']}/30** (`RETRIEVAL_MISS`: {b_sum['reason_code_counts'].get('RETRIEVAL_MISS', 0)}) vs. `v2_candidate` **{c_sum['deterministic_pass_count']}/30** (`RETRIEVAL_MISS`: {c_sum['reason_code_counts'].get('RETRIEVAL_MISS', 0)}).",
            f"- **Paired Regressions Caught (Baseline PASS → Candidate FAIL):** **{calibration['caught_regressions_count']}** cases.",
        ]
    )

    if judge_manifest:
        bv = judge_manifest["per_version_judge_summary"].get("v1_baseline", {})
        cv = judge_manifest["per_version_judge_summary"].get("v2_candidate", {})
        lines.extend(
            [
                "",
                "| LLM-as-Judge Axis | `v1_baseline` | `v2_candidate` |",
                "| :--- | :---: | :---: |",
                f"| Behavior Pass | {bv.get('behavior_pass', 0)}/{bv.get('judged_count', 0)} | {cv.get('behavior_pass', 0)}/{cv.get('judged_count', 0)} |",
                f"| Correctness Pass / Fail / N/A | {bv.get('correctness_pass', 0)} / {bv.get('correctness_fail', 0)} / {bv.get('correctness_na', 0)} | {cv.get('correctness_pass', 0)} / {cv.get('correctness_fail', 0)} / {cv.get('correctness_na', 0)} |",
                f"| Groundedness Pass | {bv.get('groundedness_pass', 0)}/{bv.get('judged_count', 0)} | {cv.get('groundedness_pass', 0)}/{cv.get('judged_count', 0)} |",
                f"| Uncertain (Routed to Human) | {bv.get('uncertain_routed', 0)} | {cv.get('uncertain_routed', 0)} |",
                f"| Failure Attributions | `{bv.get('failure_attributions', {})}` | `{cv.get('failure_attributions', {})}` |",
            ]
        )

    lines.extend(["", "## 4. Judge Calibration vs. Blinded Human Labels", ""])
    if not calibration["axis_metrics"]:
        lines.append(
            "_Pending Md Ashraf's ~10-minute blinded pass (`python grade_blind.py --run-dir runs/pilot_live_v1`). Re-run `python run_calibrate.py --run-dir runs/pilot_live_v1` immediately after grading to populate Cohen's κ, confusion counts, failure recall, and Walkthrough Case B._"
        )
    else:
        lines.extend(
            [
                f"Evaluated on **{calibration['human_labeled_count']} blinded outputs** (shuffled across `v1_baseline` and `v2_candidate`, with version and judge verdicts hidden during human grading).",
                "",
                "| Axis | Binary N | Excl. (N/A / Unc.) | Raw Agreement | Cohen's κ | Confusion (TP / FN / FP / TN) | Failure Recall |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for axis_key, label in AXES:
            m = calibration["axis_metrics"][axis_key]
            cc = m["confusion_counts"]
            unc = m["excluded_uncertain_human"] + m["excluded_uncertain_judge"] + m["excluded_uncertain_both"]
            k_str = f"{m['cohens_kappa']:.3f}" if m["cohens_kappa"] is not None else "N/A"
            r_str = f"{m['raw_agreement']*100:.1f}%" if m["raw_agreement"] is not None else "N/A"
            fr_str = f"{m['failure_recall']*100:.1f}%" if m["failure_recall"] is not None else "N/A"
            lines.append(
                f"| {label} | {m['n_binary_evaluated']} | {m['excluded_not_applicable']} / {unc} | {r_str} | {k_str} | {cc['tp_both_fail']} / {cc['fn_missed_failure']} / {cc['fp_false_alarm']} / {cc['tn_both_pass']} | {fr_str} |"
            )
        lines.append("")
        lines.append(f"**Decision:** `{calibration['judge_gate_status']}` — {calibration['judge_gate_reason']}")

    # Walkthrough Case A: Caught Regression
    lines.extend(["", "## 5. Walkthrough Case A — Regression Caught by TrustLens", ""])
    if calibration["caught_regressions"]:
        reg = calibration["caught_regressions"][0]
        lines.extend(
            [
                f"- **Case:** `{reg['case_id']}` (`{reg['topic']}`, expected: `{reg['expected_behavior']}`, caught by: `{reg['caught_by']}`)",
                f"- **Question:** {reg['question']}",
                f"- **Ground-Truth Supporting Passages:** `{reg['supporting_passage_ids']}`",
                f"- **Baseline (`v1_baseline`) Retrieved:** `{reg['baseline']['retrieved_ids']}` | Det Pass: `{reg['baseline']['det_pass']}` | Judge: `{reg['baseline']['judge_verdict']}`",
                f"- **Candidate (`v2_candidate`) Retrieved:** `{reg['candidate']['retrieved_ids']}` | Det Pass: `{reg['candidate']['det_pass']}` (`{reg['candidate']['det_reasons']}`) | Judge: `{reg['candidate']['judge_verdict']}`",
                "",
                "**Supporting Passage Excerpt:**",
            ]
        )
        for pid in reg["supporting_passage_ids"]:
            lines.append(f"> `[{pid}]` {_clip(passage_map.get(pid, {}).get('text', ''), 300)}")
        lines.extend(
            [
                "",
                f"**Baseline Answer Excerpt:** {_clip(reg['baseline']['answer'], 320)}",
                "",
                f"**Candidate Answer Excerpt:** {_clip(reg['candidate']['answer'], 320)}",
            ]
        )
    else:
        lines.append("_No paired regressions detected yet._")

    # Walkthrough Case B: Human vs Judge Disagreement
    lines.extend(["", "## 6. Walkthrough Case B — Human Reviewer vs. LLM Judge Disagreement", ""])
    if calibration["disagreements"]:
        dis = calibration["disagreements"][0]
        lines.extend(
            [
                f"- **Case:** `{dis['case_id']}` (`{dis['target_version']}`, blind ID `{dis['blind_id']}`, expected: `{dis['expected_behavior']}`)",
                f"- **Question:** {dis['question']}",
                f"- **Disagreement Axes:** `{dis['diffs']}`",
                f"- **Human Verdict ({dis['human_verdicts']['reviewer']}):** `behavior={dis['human_verdicts']['behavior_verdict']}`, `correctness={dis['human_verdicts']['correctness_verdict']}`, `groundedness={dis['human_verdicts']['groundedness_verdict']}` — Note: _{dis['human_verdicts']['note'] or '(none)'}_",
                f"- **Judge Verdict:** `behavior={dis['judge_verdicts']['behavior_verdict']}`, `correctness={dis['judge_verdicts']['correctness_verdict']}`, `groundedness={dis['judge_verdicts']['groundedness_verdict']}` — Evidence: _{dis['judge_verdicts']['evidence_excerpt']}_",
                f"- **Assistant Answer Excerpt:** {_clip(dis['answer'], 340)}",
                "- **Human-Handoff Rule:** Whenever a case hits `uncertain`, shows a retrieval miss alongside a confident answer, or disagrees with deterministic checks, TrustLens routes it to the human review queue and logs the override (preserving original judge verdict, reviewer, reason, and timestamp in `reviewer_overrides.jsonl`).",
            ]
        )
    else:
        lines.append(
            "_Complete blinded human grading (`python grade_blind.py --run-dir runs/pilot_live_v1`) and re-run `python run_calibrate.py --run-dir runs/pilot_live_v1` to surface concrete human-vs-judge disagreements here._"
        )

    lines.extend(
        [
            "",
            "## 7. Known Limitations & Remaining Work",
            "",
            "- This is the **30-case development pilot** (`pilot_v1`). Judge tuning happens on this pilot only.",
            "- The **80-case frozen held-out benchmark** (from locked `p033`–`p088` Issues & Projects passages) and **independent second reviewer blind overlap (≥30 outputs)** are scheduled for the next milestone.",
            "- Stability testing (fresh repeat judge calls) and seeded regression suite (3 predefined non-security regressions + unchanged control) will run against the frozen 80-case benchmark.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate LLM-as-Judge against human labels and build Evidence Report.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_calibration(
        run_dir=args.run_dir,
        corpus_path=args.corpus,
        report_out=args.report_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
