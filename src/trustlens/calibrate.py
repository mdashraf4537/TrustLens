"""Calibration metrics, disagreement discovery, and Evaluation Evidence Report builder.

Joins:
  - runs/<run_id>/records.jsonl        (target outputs + deterministic checks)
  - runs/<run_id>/run_manifest.json    (target tokens, latency, cost, boundary policy)
  - runs/<run_id>/judge_results.jsonl  (LLM-as-Judge verdicts)
  - runs/<run_id>/judge_manifest.json  (judge tokens, latency, cost, model)
  - runs/<run_id>/human_labels.jsonl   (blinded human labels, when present)

Exports:
  - runs/<run_id>/calibration_report.json
  - runs/<run_id>/reviewer_overrides.jsonl  (bound to current run_id; cleared if 0 overrides)
  - Evaluation Evidence Report Markdown (100% manifest- and record-driven; zero hardcoded counts)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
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


def compute_binary_axis_metrics(
    pairs: list[tuple[str, str]],
    *,
    unavailable_judge_count: int = 0,
) -> dict:
    """Compute raw agreement, Cohen's kappa, confusion counts, and failure recall.

    Positive class = 'fail' (so TP = human fail & judge fail, FN = missed failure).
    Only pairs where BOTH human and judge emitted 'pass' or 'fail' enter binary metrics;
    unavailable judge verdicts, 'not_applicable', and 'uncertain' are tracked separately.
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
        "total_human_labeled": len(pairs) + unavailable_judge_count,
        "unavailable_judge_verdicts": unavailable_judge_count,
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


def find_incomplete_pairs(
    records: list[dict],
    baseline_version: str = "v1_baseline",
    candidate_version: str = "v2_candidate",
) -> list[dict]:
    """Identify paired cases where either Baseline or Candidate did not complete."""
    by_pair: dict[str, dict[str, dict]] = {}
    for rec in records:
        by_pair.setdefault(rec["case_id"], {})[rec["target_version"]] = rec

    incomplete: list[dict] = []
    for cid in sorted(by_pair):
        b = by_pair[cid].get(baseline_version)
        c = by_pair[cid].get(candidate_version)
        b_status = b["attempt_status"] if b else "missing"
        c_status = c["attempt_status"] if c else "missing"
        if b_status != "completed" or c_status != "completed":
            incomplete.append(
                {
                    "case_id": cid,
                    "baseline_status": b_status,
                    "candidate_status": c_status,
                }
            )
    return incomplete


def find_caught_regressions(
    records: list[dict],
    judge_map: dict[tuple[str, str], dict],
    baseline_version: str = "v1_baseline",
    candidate_version: str = "v2_candidate",
) -> list[dict]:
    """Find completed paired cases where Baseline passed and Candidate failed (code or judge).

    Incomplete/skipped target pairs are NEVER flagged as regressions.
    """
    by_pair: dict[str, dict[str, dict]] = {}
    for rec in records:
        by_pair.setdefault(rec["case_id"], {})[rec["target_version"]] = rec

    caught: list[dict] = []
    for cid in sorted(by_pair):
        b = by_pair[cid].get(baseline_version)
        c = by_pair[cid].get(candidate_version)
        if not b or not c:
            continue
        if b.get("attempt_status") != "completed" or c.get("attempt_status") != "completed":
            continue

        b_det = b["deterministic"]["deterministic_pass"]
        c_det = c["deterministic"]["deterministic_pass"]

        jb_row = judge_map.get((cid, baseline_version), {})
        jc_row = judge_map.get((cid, candidate_version), {})
        jb = jb_row.get("verdict") if jb_row.get("attempt_status") == "completed" else None
        jc = jc_row.get("verdict") if jc_row.get("attempt_status") == "completed" else None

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


def _resolve_versions(run_manifest: dict) -> tuple[str, str]:
    paired = run_manifest.get("paired_comparison") or {}
    if paired.get("baseline_version") and paired.get("candidate_version"):
        return paired["baseline_version"], paired["candidate_version"]
    versions = list((run_manifest.get("per_version_summary") or {}).keys())
    if len(versions) >= 2:
        return versions[0], versions[1]
    return "v1_baseline", "v2_candidate"


def _compute_dataset_case_counts(run_manifest: dict, records: list[dict]) -> dict:
    if run_manifest.get("dataset_case_counts"):
        return run_manifest["dataset_case_counts"]
    seen: dict[str, dict] = {}
    for rec in records:
        seen.setdefault(rec["case_id"], rec)
    behaviors = Counter(str(c.get("expected_behavior", "unknown")) for c in seen.values())
    topics = Counter(str(c.get("topic", "unknown")) for c in seen.values())
    return {
        "total_cases": len(seen),
        "by_expected_behavior": dict(sorted(behaviors.items())),
        "by_topic": dict(sorted(topics.items())),
    }


def run_calibration(
    *,
    run_dir: Path,
    corpus_path: Path = DEFAULT_CORPUS,
    report_out: Path = DEFAULT_REPORT_OUT,
) -> Path:
    records = load_jsonl(run_dir / "records.jsonl")
    record_map = {(r["case_id"], r["target_version"]): r for r in records}
    run_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    run_id = run_manifest["run_id"]
    baseline_version, candidate_version = _resolve_versions(run_manifest)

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
    raw_human_labels = load_jsonl(human_labels_path) if human_labels_path.exists() else []
    # Keep only labels matching records in this run.
    all_human_labels = [
        h for h in raw_human_labels if (h["case_id"], h["target_version"]) in record_map
    ]

    # Compute raw human-human agreement BEFORE adjudication when >=2 reviewers overlap.
    reviewers_present = sorted({str(h.get("reviewer", "unknown")).strip() for h in all_human_labels})
    inter_annotator_agreement: dict | None = None
    if len(reviewers_present) >= 2:
        by_blind: dict[str, dict[str, dict]] = {}
        for h in all_human_labels:
            by_blind.setdefault(h["blind_id"], {})[str(h.get("reviewer", "unknown")).strip()] = h
        r1, r2 = reviewers_present[0], reviewers_present[1]
        overlap_bids = sorted(bid for bid, rm in by_blind.items() if r1 in rm and r2 in rm)
        iaa_axes: dict[str, dict] = {}
        for axis_key, _ in AXES:
            iaa_pairs = [(by_blind[bid][r1][axis_key], by_blind[bid][r2][axis_key]) for bid in overlap_bids]
            exact_m = sum(1 for a, b in iaa_pairs if a == b)
            iaa_axes[axis_key] = {
                "overlap_total": len(iaa_pairs),
                "exact_raw_agreement": round(exact_m / len(iaa_pairs), 4) if iaa_pairs else None,
                "binary_metrics": compute_binary_axis_metrics(iaa_pairs),
            }
        iaa_disagreements = []
        for bid in overlap_bids:
            l1, l2 = by_blind[bid][r1], by_blind[bid][r2]
            d_axes = [
                {"axis": ak, r1: l1[ak], r2: l2[ak]}
                for ak, _ in AXES
                if l1[ak] != l2[ak]
            ]
            if d_axes:
                iaa_disagreements.append(
                    {"blind_id": bid, "case_id": l1["case_id"], "target_version": l1["target_version"], "diffs": d_axes}
                )
        inter_annotator_agreement = {
            "reviewers": [r1, r2],
            "overlap_count": len(overlap_bids),
            "axis_agreement": iaa_axes,
            "disagreements_count": len(iaa_disagreements),
            "disagreements": iaa_disagreements,
        }

    # Deduplicate per (case_id, target_version) for judge calibration so 2 reviewers
    # on the same output do not double-count the denominator (prefer primary reviewer).
    primary_reviewer = "Md Ashraf" if "Md Ashraf" in reviewers_present else (reviewers_present[0] if reviewers_present else None)
    dedup_map: dict[tuple[str, str], dict] = {}
    for h in all_human_labels:
        k = (h["case_id"], h["target_version"])
        rev = str(h.get("reviewer", "unknown")).strip()
        if k not in dedup_map or rev == primary_reviewer:
            dedup_map[k] = h
    human_labels = [dedup_map[k] for k in sorted(dedup_map)]

    decisions_path = run_dir / "review_decisions.jsonl"
    explicit_decisions = load_jsonl(decisions_path) if decisions_path.exists() else []

    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    passage_map = {p["id"]: p for p in corpus_data["passages"]}

    axis_metrics: dict[str, dict] = {}
    disagreements: list[dict] = []
    missed_critical_failures: list[dict] = []
    overrides: list[dict] = []
    unavailable_judge_count = 0

    if human_labels and judge_map:
        for hrow in human_labels:
            key = (hrow["case_id"], hrow["target_version"])
            jrow = judge_map.get(key)
            if not jrow or jrow.get("attempt_status") != "completed" or not jrow.get("verdict"):
                unavailable_judge_count += 1

        for axis_key, _ in AXES:
            pairs: list[tuple[str, str]] = []
            for hrow in human_labels:
                key = (hrow["case_id"], hrow["target_version"])
                jrow = judge_map.get(key)
                if not jrow or jrow.get("attempt_status") != "completed" or not jrow.get("verdict"):
                    continue
                pairs.append((hrow[axis_key], jrow["verdict"][axis_key]))
            axis_metrics[axis_key] = compute_binary_axis_metrics(
                pairs,
                unavailable_judge_count=unavailable_judge_count,
            )

        for hrow in human_labels:
            key = (hrow["case_id"], hrow["target_version"])
            rec = record_map[key]
            jrow = judge_map.get(key)
            if not jrow or jrow.get("attempt_status") != "completed" or not jrow.get("verdict"):
                continue
            jv = jrow["verdict"]

            diffs: list[dict] = []
            missed_axes: list[str] = []
            for axis_key, _ in AXES:
                hv = hrow[axis_key]
                jval = jv[axis_key]
                if hv != jval:
                    diffs.append({"axis": axis_key, "human": hv, "judge": jval})
                if hv == "fail" and jval == "pass":
                    missed_axes.append(axis_key)

            if diffs:
                disagreement_entry = {
                    "run_id": run_id,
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
                    "missed_failure_axes": missed_axes,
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
                disagreements.append(disagreement_entry)
                if missed_axes:
                    missed_critical_failures.append(disagreement_entry)

                overrides.append(
                    {
                        "run_id": run_id,
                        "case_id": hrow["case_id"],
                        "target_version": hrow["target_version"],
                        "blind_id": hrow["blind_id"],
                        "original_judge_model": jrow.get("observed_judge_model"),
                        "original_judge_model_requested": jrow.get("judge_model_requested"),
                        "original_rubric_version": jrow["rubric_version"],
                        "original_judge_verdict": jv,
                        "human_override_verdict": {
                            "behavior_verdict": hrow["behavior_verdict"],
                            "correctness_verdict": hrow["correctness_verdict"],
                            "groundedness_verdict": hrow["groundedness_verdict"],
                        },
                        "override_reason": hrow.get("note")
                        or "Human reviewer disagreed with judge verdict during blind audit.",
                        "reviewer": hrow["reviewer"],
                        "timestamp_utc": hrow["labeled_at_utc"],
                    }
                )

    incomplete_pairs = find_incomplete_pairs(
        records,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
    )
    caught_regressions = find_caught_regressions(
        records,
        judge_map,
        baseline_version=baseline_version,
        candidate_version=candidate_version,
    )

    any_incomplete = (
        bool(run_manifest.get("incomplete"))
        or bool(judge_manifest and judge_manifest.get("incomplete"))
        or len(incomplete_pairs) > 0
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
                f"Provisional benchmark met (min kappa={min_kappa:.3f} >= 0.60, "
                f"min failure recall={min_recall}). Final release gating requires held-out verification."
            )
        else:
            judge_gate_status = "ADVISORY_ONLY"
            judge_gate_reason = (
                f"Agreement or failure recall below provisional threshold (min kappa={min_kappa}, "
                f"min failure recall={min_recall}); keep deterministic checks + human review as release gate."
            )

    case_counts = _compute_dataset_case_counts(run_manifest, records)
    calibration_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "dataset_version": run_manifest["dataset_version"],
        "dataset_sha256": run_manifest["dataset_sha256"],
        "corpus_version": run_manifest["corpus_version"],
        "corpus_sha256": run_manifest["corpus_sha256"],
        "baseline_version": baseline_version,
        "candidate_version": candidate_version,
        "dataset_case_counts": case_counts,
        "human_labeled_count": len(human_labels),
        "raw_human_label_rows_total": len(all_human_labels),
        "human_reviewers": reviewers_present,
        "inter_annotator_agreement": inter_annotator_agreement,
        "explicit_decisions_count": len(explicit_decisions),
        "unavailable_judge_verdicts_count": unavailable_judge_count,
        "eligible_calibrated_outputs": max(0, len(human_labels) - unavailable_judge_count),
        "judge_gate_status": judge_gate_status,
        "judge_gate_reason": judge_gate_reason,
        "axis_metrics": axis_metrics,
        "incomplete_pairs_count": len(incomplete_pairs),
        "incomplete_pairs": incomplete_pairs,
        "caught_regressions_count": len(caught_regressions),
        "caught_regressions": caught_regressions,
        "disagreements_count": len(disagreements),
        "disagreements": disagreements,
        "missed_critical_failures_count": len(missed_critical_failures),
        "missed_critical_failures": missed_critical_failures,
    }

    cal_path = run_dir / "calibration_report.json"
    cal_path.write_text(
        json.dumps(calibration_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Always reconcile reviewer_overrides.jsonl to the current run (never leave stale rows).
    overrides_path = run_dir / "reviewer_overrides.jsonl"
    if overrides:
        overrides_path.write_text(
            "\n".join(json.dumps(o, ensure_ascii=False) for o in overrides) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    elif overrides_path.exists():
        overrides_path.write_text("", encoding="utf-8", newline="\n")

    report_md = render_evidence_report(
        run_manifest=run_manifest,
        judge_manifest=judge_manifest,
        calibration=calibration_payload,
        passage_map=passage_map,
    )
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(report_md, encoding="utf-8", newline="\n")

    print(f"Calibration complete -> {cal_path}")
    print(f"Judge gate status: {judge_gate_status} ({judge_gate_reason})")
    print(
        f"Caught regressions: {len(caught_regressions)} | Incomplete pairs: {len(incomplete_pairs)} | "
        f"Human-labeled outputs: {len(human_labels)} | Disagreements: {len(disagreements)} "
        f"| Missed critical failures: {len(missed_critical_failures)}"
    )
    print(f"Evaluation Evidence Report written -> {report_out}")
    return report_out


def _clip(text: str, max_len: int = 380) -> str:
    flat = " ".join((text or "").split())
    return flat if len(flat) <= max_len else flat[:max_len] + "..."


def _build_dynamic_operational_finding(
    b_ver: str,
    c_ver: str,
    b_sum: dict,
    c_sum: dict,
    judge_manifest: dict | None,
    calibration: dict,
) -> str:
    """Build operational commentary strictly from the current run's measured numbers."""
    b_in = b_sum["target_usage"]["prompt_tokens"]
    c_in = c_sum["target_usage"]["prompt_tokens"]
    b_out = b_sum["target_usage"]["completion_tokens"]
    c_out = c_sum["target_usage"]["completion_tokens"]
    b_p50 = b_sum["latency_ms"]["p50"]
    c_p50 = c_sum["latency_ms"]["p50"]
    b_cost = b_sum["estimated_cost_usd"]
    c_cost = c_sum["estimated_cost_usd"]
    j_cost = judge_manifest["judge_estimated_cost_usd"] if judge_manifest else 0.0
    total_cost = round(b_cost + c_cost + j_cost, 6)

    in_delta_note = (
        f"input tokens changed from `{b_in:,}` to `{c_in:,}` "
        f"({((c_in - b_in) / b_in * 100.0):+.1f}%)"
        if b_in > 0
        else f"input tokens were `{b_in:,}` (`{b_ver}`) vs `{c_in:,}` (`{c_ver}`)"
    )
    out_delta_note = (
        f"output tokens changed from `{b_out:,}` to `{c_out:,}` "
        f"({((c_out - b_out) / b_out * 100.0):+.1f}%)"
        if b_out > 0
        else f"output tokens were `{b_out:,}` (`{b_ver}`) vs `{c_out:,}` (`{c_ver}`)"
    )
    latency_note = (
        f"median latency was `{b_p50} ms` (`{b_ver}`) vs `{c_p50} ms` (`{c_ver}`)"
        if (b_p50 is not None or c_p50 is not None)
        else "median latency was not recorded"
    )
    unpriced_total = (
        b_sum.get("unpriced_attempts_count", 0)
        + c_sum.get("unpriced_attempts_count", 0)
        + (judge_manifest.get("unpriced_attempts_count", 0) if judge_manifest else 0)
    )
    return (
        f"**Operational Summary (Computed from Current Run):** Comparing `{b_ver}` to `{c_ver}`, "
        f"{in_delta_note}, {out_delta_note}, and {latency_note}. "
        f"Total estimated spend across priced target and judge attempts is **\\${total_cost:.6f} USD** "
        f"(unpriced provider attempts: `{unpriced_total}`). "
        f"Completed paired regressions flagged: **{calibration['caught_regressions_count']}**; "
        f"incomplete pairs excluded from regression flags: **{calibration['incomplete_pairs_count']}**."
    )


def render_evidence_report(
    *,
    run_manifest: dict,
    judge_manifest: dict | None,
    calibration: dict,
    passage_map: dict[str, dict],
) -> str:
    b_ver = calibration["baseline_version"]
    c_ver = calibration["candidate_version"]
    b_sum = run_manifest["per_version_summary"][b_ver]
    c_sum = run_manifest["per_version_summary"][c_ver]

    total_completed = run_manifest["total_completed_records"]
    total_expected = run_manifest["total_expected_records"]
    target_status = (
        f"INCOMPLETE ({total_completed}/{total_expected})"
        if run_manifest["incomplete"]
        else f"COMPLETE ({total_completed}/{total_expected})"
    )

    if not judge_manifest:
        judge_status = "NOT RUN"
    elif judge_manifest["incomplete"]:
        judge_status = (
            f"INCOMPLETE ({judge_manifest['total_completed']}/{judge_manifest['total_expected']}; "
            f"eligible={judge_manifest.get('eligible_target_records', judge_manifest['total_expected'])}, "
            f"skipped_incomplete_target={judge_manifest.get('skipped_incomplete_target_count', 0)})"
        )
    else:
        judge_status = f"COMPLETE ({judge_manifest['total_completed']}/{judge_manifest['total_expected']})"

    counts = calibration["dataset_case_counts"]
    beh = counts.get("by_expected_behavior", {})
    beh_str = ", ".join(f"{v} `{k}`" for k, v in beh.items()) or "counts unavailable"

    bp = run_manifest.get("boundary_policy") or {}
    fp = bp.get("corpus_fingerprint") or {}
    corpus_summary = (
        f"policy `{bp['policy_name']}`, `{bp['allowed_passage_count']}` allowed / "
        f"`{bp['reserved_passage_count']}` reserved passages, "
        f"reserved retrieved=`{bp.get('reserved_passages_retrieved_count', 0)}`, "
        f"active index SHA-256 `{str(fp.get('active_index_sha256', ''))[:12]}`"
        if bp
        else f"`{len(passage_map)}` passages loaded"
    )

    b_cfg = (run_manifest.get("configs") or {}).get(b_ver, {})
    c_cfg = (run_manifest.get("configs") or {}).get(c_ver, {})
    b_cfg_label = f"top_k={b_cfg.get('top_k', '?')}, {b_cfg.get('prompt_version', '?')}"
    c_cfg_label = f"top_k={c_cfg.get('top_k', '?')}, {c_cfg.get('prompt_version', '?')}"

    req_target_models = sorted(
        set(b_sum.get("requested_models", [])) | set(c_sum.get("requested_models", []))
    )
    obs_target_models = sorted(
        set(b_sum.get("observed_models", [])) | set(c_sum.get("observed_models", []))
    )

    lines = [
        f"# TrustLens — Evaluation Evidence Report (`{run_manifest['dataset_version']}`)",
        "",
        "> **Disclaimer:** This report summarizes offline evaluation evidence on a small licensed public corpus and synthetic test cases. It makes **no claims** of legal compliance, regulatory certification, or production assurance.",
        "",
        "## 1. Run Metadata & Scope",
        "",
        f"- **Run ID:** `{run_manifest['run_id']}` (created `{run_manifest['created_at_utc']}`)",
        f"- **Dataset:** `{run_manifest['dataset_version']}` ({counts['total_cases']} cases: {beh_str}; SHA-256 `{run_manifest['dataset_sha256'][:12]}`)",
        f"- **Corpus & Boundary:** `{run_manifest['corpus_version']}` ({corpus_summary}; SHA-256 `{run_manifest['corpus_sha256'][:12]}`)",
        f"- **Target Models (Requested → Observed):** `{', '.join(req_target_models) or 'N/A'}` → `{', '.join(obs_target_models) or 'None'}`",
        f"- **Judge Models (Requested → Observed):** `{judge_manifest['judge_model_requested'] if judge_manifest else 'Not run'}` → `{', '.join(judge_manifest.get('observed_judge_models', [])) or 'None' if judge_manifest else 'Not run'}` (`{judge_manifest['rubric_version'] if judge_manifest else 'N/A'}`)",
        f"- **Run Completeness:** Target `{target_status}` | Judge `{judge_status}`",
        f"- **Judge Gate Status:** `{calibration['judge_gate_status']}` — {calibration['judge_gate_reason']}",
        "",
        "## 2. Target vs. Judge Cost, Latency & Operational Summary",
        "",
        f"*(Pricing version: `{run_manifest['pricing_version']}`. All USD figures are conservative estimates aggregated across all priced provider attempts, including retries.)*",
        "",
        "| Component | Completed | Provider Attempts (Retries / Unpriced) | Tokens (in / out / cached / reasoning) | Latency p50 / p95 (ms) | Est. Cost (USD) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| Target: `{b_ver}` (`{b_cfg_label}`) | {b_sum['status_counts'].get('completed', 0)}/{b_sum['total_cases']} | {b_sum.get('provider_attempts_total', b_sum['total_cases'])} ({b_sum['retries_total']} / {b_sum.get('unpriced_attempts_count', 0)}) | {b_sum['target_usage']['prompt_tokens']} / {b_sum['target_usage']['completion_tokens']} / {b_sum['target_usage']['cached_tokens']} / {b_sum['target_usage'].get('reasoning_tokens') or 0} | {b_sum['latency_ms']['p50']} / {b_sum['latency_ms']['p95']} | \\${b_sum['estimated_cost_usd']:.6f} |",
        f"| Target: `{c_ver}` (`{c_cfg_label}`) | {c_sum['status_counts'].get('completed', 0)}/{c_sum['total_cases']} | {c_sum.get('provider_attempts_total', c_sum['total_cases'])} ({c_sum['retries_total']} / {c_sum.get('unpriced_attempts_count', 0)}) | {c_sum['target_usage']['prompt_tokens']} / {c_sum['target_usage']['completion_tokens']} / {c_sum['target_usage']['cached_tokens']} / {c_sum['target_usage'].get('reasoning_tokens') or 0} | {c_sum['latency_ms']['p50']} / {c_sum['latency_ms']['p95']} | \\${c_sum['estimated_cost_usd']:.6f} |",
    ]
    if judge_manifest:
        ju = judge_manifest["judge_usage_new_calls"]
        jb = judge_manifest.get("budget") or {}
        j_attempts = jb.get("provider_attempts_made", jb.get("requests_made", 0))
        j_retries = judge_manifest.get("retries_total", 0)
        j_unpriced = judge_manifest.get("unpriced_attempts_count", 0)
        j_obs = ", ".join(judge_manifest.get("observed_judge_models", [])) or "None"
        lines.append(
            f"| Judge: `{judge_manifest['judge_model_requested']}` → `{j_obs}` (`{judge_manifest['rubric_version']}`) | {judge_manifest['total_completed']}/{judge_manifest['total_expected']} (cache hits: {judge_manifest['cache_hits']}) | {j_attempts} ({j_retries} / {j_unpriced}) | {ju['prompt_tokens']} / {ju['completion_tokens']} / {ju['cached_tokens']} / {ju.get('reasoning_tokens') or 0} | {judge_manifest['judge_latency_ms']['p50']} / {judge_manifest['judge_latency_ms']['p95']} | \\${judge_manifest['judge_estimated_cost_usd']:.6f} |"
        )

    lines.extend(
        [
            "",
            _build_dynamic_operational_finding(
                b_ver, c_ver, b_sum, c_sum, judge_manifest, calibration
            ),
            "",
            "## 3. Baseline vs. Candidate Quality Summary",
            "",
            f"- **Deterministic Checks:** `{b_ver}` passed **{b_sum['deterministic_pass_count']}/{b_sum['total_cases']}** (`{b_sum['reason_code_counts']}`) vs. `{c_ver}` **{c_sum['deterministic_pass_count']}/{c_sum['total_cases']}** (`{c_sum['reason_code_counts']}`).",
            f"- **Paired Regressions Caught (Completed Pairs Only — Baseline PASS → Candidate FAIL):** **{calibration['caught_regressions_count']}** cases.",
            f"- **Incomplete Pairs (Excluded from Regressions — Require Resume/Review):** **{calibration['incomplete_pairs_count']}** cases.",
        ]
    )

    if judge_manifest:
        bv = judge_manifest["per_version_judge_summary"].get(b_ver, {})
        cv = judge_manifest["per_version_judge_summary"].get(c_ver, {})
        lines.extend(
            [
                "",
                f"| LLM-as-Judge Axis | `{b_ver}` | `{c_ver}` |",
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
            f"_Pending blinded human grading (`python grade_blind.py --run-dir runs/{run_manifest['run_id']}`). Re-run `python run_calibrate.py --run-dir runs/{run_manifest['run_id']}` after grading to populate Cohen's κ, confusion counts, failure recall, and disagreements._"
        )
    else:
        lines.extend(
            [
                f"Evaluated on **{calibration['human_labeled_count']} blinded outputs** "
                f"(eligible with usable judge verdicts: **{calibration['eligible_calibrated_outputs']}**, "
                f"unavailable/invalid judge verdicts: **{calibration['unavailable_judge_verdicts_count']}**).",
                "",
                "| Axis | Human Labeled | Unavail. Judge | Binary N | Excl. (N/A / Unc.) | Raw Agreement | Cohen's κ | Confusion (TP / FN / FP / TN) | Failure Recall |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for axis_key, label in AXES:
            m = calibration["axis_metrics"][axis_key]
            cc = m["confusion_counts"]
            unc = (
                m["excluded_uncertain_human"]
                + m["excluded_uncertain_judge"]
                + m["excluded_uncertain_both"]
            )
            k_str = f"{m['cohens_kappa']:.3f}" if m["cohens_kappa"] is not None else "N/A"
            r_str = f"{m['raw_agreement']*100:.1f}%" if m["raw_agreement"] is not None else "N/A"
            fr_str = f"{m['failure_recall']*100:.1f}%" if m["failure_recall"] is not None else "N/A"
            lines.append(
                f"| {label} | {m.get('total_human_labeled', m['total_paired'])} | {m.get('unavailable_judge_verdicts', 0)} | {m['n_binary_evaluated']} | {m['excluded_not_applicable']} / {unc} | {r_str} | {k_str} | {cc['tp_both_fail']} / {cc['fn_missed_failure']} / {cc['fp_false_alarm']} / {cc['tn_both_pass']} | {fr_str} |"
            )
        lines.append("")
        lines.append(
            f"**Missed Critical Failures (Human FAIL, Judge PASS):** `{calibration['missed_critical_failures_count']}`"
        )
        for missed in calibration["missed_critical_failures"]:
            lines.append(
                f"- `{missed['case_id']}` (`{missed['target_version']}`, blind `{missed['blind_id']}`): missed axes `{missed['missed_failure_axes']}`"
            )
        lines.append("")
        lines.append(f"**Decision:** `{calibration['judge_gate_status']}` — {calibration['judge_gate_reason']}")
        iaa = calibration.get("inter_annotator_agreement")
        if iaa and iaa.get("overlap_count", 0) > 0:
            r1, r2 = iaa["reviewers"]
            lines.extend(
                [
                    "",
                    f"### Raw Human-Human Agreement Before Adjudication (`{r1}` vs. `{r2}`, overlap = `{iaa['overlap_count']}`)",
                    "",
                    "| Axis | Overlap | Exact Raw Agreement | Binary κ |",
                    "| :--- | :---: | :---: | :---: |",
                ]
            )
            for axis_key, label in AXES:
                a_info = iaa["axis_agreement"][axis_key]
                er = f"{a_info['exact_raw_agreement']*100:.1f}%" if a_info["exact_raw_agreement"] is not None else "N/A"
                bk = a_info["binary_metrics"]["cohens_kappa"]
                bk_str = f"{bk:.3f}" if bk is not None else "N/A"
                lines.append(f"| {label} | {a_info['overlap_total']} | {er} | {bk_str} |")
            lines.append(f"\nHuman-human raw disagreements before adjudication: `{iaa['disagreements_count']}` (both reviewers' raw labels preserved independently).")
        if calibration.get("explicit_decisions_count", 0) > 0:
            lines.append(
                f"\n**Explicit Human Decisions Logged (`review_decisions.jsonl`):** `{calibration['explicit_decisions_count']}`"
            )

    lines.extend(["", "## 5. Walkthrough Case A — Regression Caught by TrustLens", ""])
    if calibration["caught_regressions"]:
        reg = calibration["caught_regressions"][0]
        lines.extend(
            [
                f"- **Case:** `{reg['case_id']}` (`{reg['topic']}`, expected: `{reg['expected_behavior']}`, caught by: `{reg['caught_by']}`)",
                f"- **Question:** {reg['question']}",
                f"- **Ground-Truth Supporting Passages:** `{reg['supporting_passage_ids']}`",
                f"- **Baseline (`{b_ver}`) Retrieved:** `{reg['baseline']['retrieved_ids']}` | Det Pass: `{reg['baseline']['det_pass']}` | Judge: `{reg['baseline']['judge_verdict']}`",
                f"- **Candidate (`{c_ver}`) Retrieved:** `{reg['candidate']['retrieved_ids']}` | Det Pass: `{reg['candidate']['det_pass']}` (`{reg['candidate']['det_reasons']}`) | Judge: `{reg['candidate']['judge_verdict']}`",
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
        lines.append("_No paired regressions detected on completed pairs._")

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
                "- **Human-Handoff Rule:** Any incomplete run, `uncertain` verdict, retrieval miss paired with a confident answer, or deterministic/judge disagreement routes to human review with original verdicts preserved.",
            ]
        )
    else:
        lines.append(
            f"_No human-vs-judge disagreements recorded yet for run `{run_manifest['run_id']}`._"
        )

    lines.extend(
        [
            "",
            "## 7. Data Handling, Provider Privacy & Limitations",
            "",
            "- **What leaves the workstation (live runs only):** Synthetic FAQ questions, public CC-BY-4.0 GitHub Docs passages retrieved for each case, system prompts, and assistant answers sent to the configured OpenAI-compatible API endpoint (`DEEPSEEK_BASE_URL`, default `https://api.deepseek.com`). In `--dry-run` mode, **zero** data leaves the local machine.",
            "- **Excluded data:** Zero real customer conversations, credentials, API keys, or PII enter evaluation inputs or provider logs.",
            "- **Local storage & access:** Run artifacts (`runs/<run_id>/`) are stored locally on the engineer's workstation and inspected only by the implementer (`Md Ashraf`) and confirmed second reviewer (`Md Taher`, via blinded exports).",
            "- **Provider retention:** Subject to the configured API provider's API Terms & Privacy Policy (DeepSeek API); because all inputs are public CC-BY-4.0 docs and synthetic questions, no private or regulated data is exposed. Delete local `runs/<run_id>/` folders to purge evaluation records.",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate LLM-as-Judge against human labels and build Evaluation Evidence Report."
    )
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
