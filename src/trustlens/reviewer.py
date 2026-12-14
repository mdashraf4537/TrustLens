"""Compact case inspector, explicit human decision log, and local HTML review view.

Designed around one core workflow (per Superbuilt AI Checkpoint Review):
  - Give the engineer ONE place to inspect a case: baseline vs. candidate answers,
    expected behavior, retrieval ranks, missing passages, FULL passage text,
    judge evidence, raw human labels (preserving multiple reviewers), and
    explicit decision history.
  - Put cases needing human attention at the TOP of the queue and clearly
    distinguish missing target output, missing judge output, disputed/uncertain
    verdicts, and substantive regressions.
  - Record explicit human decisions in an append-only local history
    (runs/<run_id>/review_decisions.jsonl) preserving original judge verdicts
    and prior decisions, and flag stale decisions as UNRESOLVED after a rerun.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path

from trustlens.runner import load_jsonl

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CORPUS = ROOT / "corpus" / "passages.json"

ALLOWED_DECISIONS = (
    "confirm_regression",
    "override_pass",
    "override_fail",
    "accept_baseline",
    "needs_rerun",
    "adjudicated",
)

ALLOWED_OWNERS = (
    "retrieval",
    "generation",
    "evaluator",
    "rerun",
    "none",
)

ISSUE_PRIORITY = {
    "MISSING_TARGET_OUTPUT": 1,
    "MISSING_JUDGE_OUTPUT": 2,
    "DISPUTED_OR_UNCERTAIN": 3,
    "SUBSTANTIVE_REGRESSION": 4,
    "SUBSTANTIVE_FAILURE_BOTH": 5,
    "PASSING": 6,
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def _case_evidence_fingerprint(
    base_rec: dict | None,
    cand_rec: dict | None,
    base_judge: dict | None,
    cand_judge: dict | None,
) -> str:
    """Stable fingerprint of the current target outputs + judge verdicts for a case.

    If a rerun changes either answer or judge verdict, any older decision's
    fingerprint no longer matches -> status clearly becomes STALE_DECISION_NEEDS_REVIEW.
    """
    payload = {
        "base_status": base_rec.get("attempt_status") if base_rec else "missing",
        "cand_status": cand_rec.get("attempt_status") if cand_rec else "missing",
        "base_answer_sha": _sha256_text(base_rec.get("answer", "")) if base_rec else None,
        "cand_answer_sha": _sha256_text(cand_rec.get("answer", "")) if cand_rec else None,
        "base_retrieved": base_rec.get("retrieved_ids", []) if base_rec else [],
        "cand_retrieved": cand_rec.get("retrieved_ids", []) if cand_rec else [],
        "base_judge_fp": base_judge.get("input_fingerprint") or base_judge.get("cache_key") if base_judge else None,
        "cand_judge_fp": cand_judge.get("input_fingerprint") or cand_judge.get("cache_key") if cand_judge else None,
        "base_judge_verdict": base_judge.get("verdict") if base_judge else None,
        "cand_judge_verdict": cand_judge.get("verdict") if cand_judge else None,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _supporting_ranks(supporting_ids: list[str], retrieved_ids: list[str]) -> dict[str, int | None]:
    return {
        pid: (retrieved_ids.index(pid) + 1 if pid in retrieved_ids else None)
        for pid in supporting_ids
    }


def _judge_overall_pass(jrow: dict | None) -> bool | None:
    if not jrow or jrow.get("attempt_status") != "completed" or not jrow.get("verdict"):
        return None
    v = jrow["verdict"]
    vals = [v.get("behavior_verdict"), v.get("correctness_verdict"), v.get("groundedness_verdict")]
    if "fail" in vals:
        return False
    if "uncertain" in vals:
        return None
    return True


def _judge_has_uncertain(jrow: dict | None) -> bool:
    if not jrow or not jrow.get("verdict"):
        return False
    return bool(jrow["verdict"].get("uncertain_flag"))


def load_decisions(run_dir: Path) -> list[dict]:
    path = run_dir / "review_decisions.jsonl"
    if not path.exists():
        return []
    return load_jsonl(path)


def record_explicit_decision(
    *,
    run_dir: Path,
    case_id: str,
    reviewer: str,
    decision: str,
    action_owner: str,
    reason: str,
    target_version: str | None = None,
    adjudicated_verdict: dict | None = None,
    corpus_path: Path = DEFAULT_CORPUS,
) -> dict:
    """Append an explicit timestamped human decision, preserving original verdicts & history."""
    if decision not in ALLOWED_DECISIONS:
        raise ValueError(f"Invalid decision {decision!r}. Allowed: {ALLOWED_DECISIONS}")
    if action_owner not in ALLOWED_OWNERS:
        raise ValueError(f"Invalid action_owner {action_owner!r}. Allowed: {ALLOWED_OWNERS}")
    clean_reason = reason.strip()
    if not clean_reason:
        raise ValueError("An explicit reviewer decision requires a non-empty --reason.")

    views = build_case_views(run_dir=run_dir, corpus_path=corpus_path)
    view_map = {v["case_id"]: v for v in views}
    if case_id not in view_map:
        raise ValueError(f"Case '{case_id}' not found in {run_dir / 'records.jsonl'}.")

    cv = view_map[case_id]
    prior_history = cv["decision_history"]

    entry = {
        "decision_id": f"dec_{len(load_decisions(run_dir)) + 1:04d}",
        "run_id": cv["run_id"],
        "case_id": case_id,
        "target_version": target_version or cv["candidate_version"],
        "evidence_fingerprint": cv["evidence_fingerprint"],
        "reviewer": reviewer.strip(),
        "decision": decision,
        "action_owner": action_owner,
        "reason": clean_reason,
        "adjudicated_verdict": adjudicated_verdict,
        "original_judge_snapshot": {
            cv["baseline_version"]: {
                "status": cv["baseline"]["judge_status"],
                "model": cv["baseline"]["judge_model_observed"],
                "rubric_version": cv["baseline"]["rubric_version"],
                "verdict": cv["baseline"]["judge_verdict"],
            },
            cv["candidate_version"]: {
                "status": cv["candidate"]["judge_status"],
                "model": cv["candidate"]["judge_model_observed"],
                "rubric_version": cv["candidate"]["rubric_version"],
                "verdict": cv["candidate"]["judge_verdict"],
            },
        },
        "supersedes_decision_id": prior_history[-1]["decision_id"] if prior_history else None,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    decisions_path = run_dir / "review_decisions.jsonl"
    existing = load_decisions(run_dir)
    existing.append(entry)
    decisions_path.write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in existing) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return entry


def build_case_views(
    *,
    run_dir: Path,
    corpus_path: Path = DEFAULT_CORPUS,
) -> list[dict]:
    """Build prioritized per-case inspection views joining records, judge, labels, decisions & full passages."""
    records = load_jsonl(run_dir / "records.jsonl")
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    run_id = manifest.get("run_id", run_dir.name)

    paired = manifest.get("paired_comparison") or {}
    versions = list((manifest.get("per_version_summary") or {}).keys())
    base_ver = paired.get("baseline_version") or (versions[0] if versions else "v1_baseline")
    cand_ver = paired.get("candidate_version") or (versions[1] if len(versions) > 1 else "v2_candidate")

    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    passage_map = {p["id"]: p for p in corpus_data["passages"]}

    judge_path = run_dir / "judge_results.jsonl"
    judge_map: dict[tuple[str, str], dict] = {}
    has_judge_file = judge_path.exists()
    if has_judge_file:
        for row in load_jsonl(judge_path):
            judge_map[(row["case_id"], row["target_version"])] = row

    labels_path = run_dir / "human_labels.jsonl"
    labels_by_case: dict[str, list[dict]] = {}
    if labels_path.exists():
        for row in load_jsonl(labels_path):
            labels_by_case.setdefault(row["case_id"], []).append(row)

    decisions_by_case: dict[str, list[dict]] = {}
    for dec in load_decisions(run_dir):
        decisions_by_case.setdefault(dec["case_id"], []).append(dec)

    by_case: dict[str, dict[str, dict]] = {}
    for rec in records:
        by_case.setdefault(rec["case_id"], {})[rec["target_version"]] = rec

    views: list[dict] = []
    for cid in sorted(by_case):
        b_rec = by_case[cid].get(base_ver)
        c_rec = by_case[cid].get(cand_ver)
        ref = b_rec or c_rec
        assert ref is not None

        b_j = judge_map.get((cid, base_ver))
        c_j = judge_map.get((cid, cand_ver))
        case_labels = labels_by_case.get(cid, [])
        case_decisions = decisions_by_case.get(cid, [])

        b_status = b_rec["attempt_status"] if b_rec else "missing"
        c_status = c_rec["attempt_status"] if c_rec else "missing"
        b_j_status = b_j["attempt_status"] if b_j else ("not_run" if not has_judge_file else "missing")
        c_j_status = c_j["attempt_status"] if c_j else ("not_run" if not has_judge_file else "missing")

        # Detect human-vs-judge or human-vs-human disagreements.
        disagreement_reasons: list[str] = []
        by_blind: dict[str, list[dict]] = {}
        for lbl in case_labels:
            by_blind.setdefault(lbl["blind_id"], []).append(lbl)
            jrow = judge_map.get((cid, lbl["target_version"]))
            if jrow and jrow.get("attempt_status") == "completed" and jrow.get("verdict"):
                jv = jrow["verdict"]
                for axis in ("behavior_verdict", "correctness_verdict", "groundedness_verdict"):
                    if lbl.get(axis) != jv.get(axis):
                        disagreement_reasons.append(
                            f"Human ({lbl['reviewer']}) vs Judge on {lbl['target_version']}.{axis}: "
                            f"{lbl.get(axis)} vs {jv.get(axis)}"
                        )
        for bid, lbls in by_blind.items():
            if len(lbls) >= 2:
                for axis in ("behavior_verdict", "correctness_verdict", "groundedness_verdict"):
                    vals = {l.get(axis) for l in lbls}
                    if len(vals) > 1:
                        disagreement_reasons.append(
                            f"Human-Human disagreement on {bid}.{axis}: {sorted(vals)}"
                        )

        uncertain_flag = _judge_has_uncertain(b_j) or _judge_has_uncertain(c_j)
        if uncertain_flag:
            disagreement_reasons.append("Judge returned uncertain verdict (routed to human)")

        # Classify primary issue type (explicitly separating missing calls vs substantive failures).
        if b_status != "completed" or c_status != "completed":
            issue_type = "MISSING_TARGET_OUTPUT"
            recommended_action = "Rerun incomplete target call(s) with --resume before making a release judgment."
        elif has_judge_file and (b_j_status != "completed" or c_j_status != "completed"):
            issue_type = "MISSING_JUDGE_OUTPUT"
            recommended_action = "Judge output is missing/invalid; rerun judge with --resume or inspect full passages manually."
        elif disagreement_reasons:
            issue_type = "DISPUTED_OR_UNCERTAIN"
            recommended_action = "Inspect full retrieved & supporting passages and record an explicit human decision."
        else:
            b_det = b_rec["deterministic"]["deterministic_pass"] if b_rec else False
            c_det = c_rec["deterministic"]["deterministic_pass"] if c_rec else False
            b_jp = _judge_overall_pass(b_j)
            c_jp = _judge_overall_pass(c_j)
            det_reg = b_det and not c_det
            judge_reg = (b_jp is True) and (c_jp is False)
            if det_reg or judge_reg:
                issue_type = "SUBSTANTIVE_REGRESSION"
                c_miss = c_rec["deterministic"]["missing_supporting_ids"] if c_rec else []
                recommended_action = (
                    "Investigate retrieval (supporting passage dropped in candidate)."
                    if c_miss
                    else "Investigate answer generation / prompt grounding."
                )
            elif (not b_det and not c_det) or (b_jp is False and c_jp is False):
                issue_type = "SUBSTANTIVE_FAILURE_BOTH"
                recommended_action = "Both versions failed; inspect whether retrieval or corpus coverage needs work."
            else:
                issue_type = "PASSING"
                recommended_action = "No action needed."

        ev_fp = _case_evidence_fingerprint(b_rec, c_rec, b_j, c_j)
        needs_attention = issue_type != "PASSING"

        if case_decisions:
            latest_dec = case_decisions[-1]
            if latest_dec.get("evidence_fingerprint") == ev_fp:
                review_status = "RESOLVED"
            else:
                review_status = "STALE_DECISION_NEEDS_REVIEW"
                needs_attention = True
        else:
            review_status = "UNRESOLVED" if needs_attention else "NO_REVIEW_NEEDED"

        # Gather FULL passage text for every supporting + retrieved passage across both versions.
        supporting_ids = list(ref.get("supporting_passage_ids", []))
        all_pids: list[str] = []
        for pid in (
            supporting_ids
            + (b_rec.get("retrieved_ids", []) if b_rec else [])
            + (c_rec.get("retrieved_ids", []) if c_rec else [])
        ):
            if pid not in all_pids:
                all_pids.append(pid)

        passages_full = {
            pid: {
                "id": pid,
                "source_file": passage_map.get(pid, {}).get("source_file", "unknown"),
                "section": passage_map.get(pid, {}).get("section", "unknown"),
                "split": passage_map.get(pid, {}).get("split", "unknown"),
                "text": passage_map.get(pid, {}).get("text", "[PASSAGE NOT FOUND]"),
                "is_supporting": pid in supporting_ids,
                "baseline_rank": (
                    b_rec["retrieved_ids"].index(pid) + 1
                    if (b_rec and pid in b_rec["retrieved_ids"])
                    else None
                ),
                "candidate_rank": (
                    c_rec["retrieved_ids"].index(pid) + 1
                    if (c_rec and pid in c_rec["retrieved_ids"])
                    else None
                ),
            }
            for pid in all_pids
        }

        def _side(rec: dict | None, jrow: dict | None, st: str, jst: str) -> dict:
            return {
                "attempt_status": st,
                "error_message": rec.get("error_message") if rec else "Record missing",
                "retrieved_ids": rec.get("retrieved_ids", []) if rec else [],
                "supporting_ranks": _supporting_ranks(
                    supporting_ids, rec.get("retrieved_ids", []) if rec else []
                ),
                "missing_supporting_ids": (
                    rec["deterministic"]["missing_supporting_ids"] if rec else supporting_ids
                ),
                "det_pass": rec["deterministic"]["deterministic_pass"] if rec else False,
                "det_reasons": rec["deterministic"]["reason_codes"] if rec else ["MISSING_RECORD"],
                "answer": rec.get("answer", "") if rec else "",
                "judge_status": jst,
                "judge_error": jrow.get("error_message") if jrow else None,
                "judge_model_observed": jrow.get("observed_judge_model") if jrow else None,
                "rubric_version": jrow.get("rubric_version") if jrow else None,
                "judge_verdict": jrow.get("verdict") if jrow else None,
            }

        views.append(
            {
                "run_id": run_id,
                "case_id": cid,
                "topic": ref["topic"],
                "expected_behavior": ref["expected_behavior"],
                "question": ref["question"],
                "required_facts": ref.get("required_facts", []),
                "supporting_passage_ids": supporting_ids,
                "baseline_version": base_ver,
                "candidate_version": cand_ver,
                "issue_type": issue_type,
                "priority_rank": ISSUE_PRIORITY[issue_type],
                "needs_attention": needs_attention,
                "review_status": review_status,
                "recommended_action": recommended_action,
                "disagreement_reasons": disagreement_reasons,
                "evidence_fingerprint": ev_fp,
                "baseline": _side(b_rec, b_j, b_status, b_j_status),
                "candidate": _side(c_rec, c_j, c_status, c_j_status),
                "passages_full": passages_full,
                "human_labels": case_labels,
                "decision_history": case_decisions,
            }
        )

    # Sort cases needing unresolved human attention strictly to the TOP.
    views.sort(
        key=lambda v: (
            0 if v["review_status"] in ("UNRESOLVED", "STALE_DECISION_NEEDS_REVIEW") else 1,
            v["priority_rank"],
            v["case_id"],
        )
    )
    return views


def format_queue_text(views: list[dict]) -> str:
    lines = [
        f"TrustLens Review Queue ({views[0]['run_id'] if views else 'empty'}) — Cases needing attention listed FIRST",
        "=" * 108,
        f"{'CASE ID':<12} {'STATUS':<27} {'ISSUE TYPE':<25} {'BEHAVIOR':<9} {'DECISIONS':<9} ACTION",
        "-" * 108,
    ]
    for v in views:
        lines.append(
            f"{v['case_id']:<12} {v['review_status']:<27} {v['issue_type']:<25} "
            f"{v['expected_behavior']:<9} {len(v['decision_history']):<9} {v['recommended_action']}"
        )
    return "\n".join(lines)


def format_case_text(v: dict) -> str:
    b, c = v["baseline"], v["candidate"]
    lines = [
        "=" * 92,
        f"CASE {v['case_id']} | Topic: {v['topic']} | Expected: {v['expected_behavior'].upper()}",
        f"Review Status: {v['review_status']} | Issue Type: {v['issue_type']} | Fingerprint: {v['evidence_fingerprint']}",
        f"Next Action:   {v['recommended_action']}",
        "=" * 92,
        f"QUESTION:\n  {v['question']}",
        "",
        "REQUIRED FACTS / CRITERIA:",
        *(
            [f"  - {f}" for f in v["required_facts"]]
            if v["required_facts"]
            else ["  (none — abstain case)"]
        ),
        "",
        f"SUPPORTING PASSAGE IDS: {v['supporting_passage_ids']}",
    ]

    if v["disagreement_reasons"]:
        lines.append("\nDISPUTED / UNCERTAIN SIGNALS:")
        for reason in v["disagreement_reasons"]:
            lines.append(f"  * {reason}")

    for label, ver_name, side in [
        ("BASELINE", v["baseline_version"], b),
        ("CANDIDATE", v["candidate_version"], c),
    ]:
        lines.extend(
            [
                "",
                f"--- {label} ({ver_name}) ---",
                f"  Target Status:  {side['attempt_status']}"
                + (f" ({side['error_message']})" if side["error_message"] else ""),
                f"  Retrieved IDs:  {side['retrieved_ids']}",
                f"  Support Ranks:  {side['supporting_ranks']} | Missing: {side['missing_supporting_ids']}",
                f"  Code Checks:    pass={side['det_pass']} | reasons={side['det_reasons']}",
                f"  Judge Status:   {side['judge_status']} (model={side['judge_model_observed']}, rubric={side['rubric_version']})",
                f"  Judge Verdict:  {side['judge_verdict']}",
                f"  Answer:\n    {side['answer'] or '(empty / not completed)'}",
            ]
        )

    lines.append("\n--- FULL PASSAGE TEXT (SUPPORTING + RETRIEVED) ---")
    for pid, p in v["passages_full"].items():
        tag = "SUPPORTING" if p["is_supporting"] else "RETRIEVED"
        lines.append(
            f"\n[{pid}] ({tag} | source={p['source_file']} | "
            f"baseline_rank={p['baseline_rank']} | candidate_rank={p['candidate_rank']})"
        )
        lines.append(p["text"])

    lines.append("\n--- RAW HUMAN LABELS (INDEPENDENT PER REVIEWER) ---")
    if v["human_labels"]:
        for lbl in v["human_labels"]:
            lines.append(
                f"  - {lbl['reviewer']} ({lbl['blind_id']}, {lbl['target_version']}): "
                f"B={lbl['behavior_verdict']} C={lbl['correctness_verdict']} G={lbl['groundedness_verdict']} "
                f"| note={lbl.get('note') or '(none)'}"
            )
    else:
        lines.append("  (none recorded)")

    lines.append("\n--- EXPLICIT REVIEWER DECISION HISTORY ---")
    if v["decision_history"]:
        for dec in v["decision_history"]:
            stale_tag = (
                " [CURRENT]"
                if dec.get("evidence_fingerprint") == v["evidence_fingerprint"]
                else " [PRIOR RUN / STALE]"
            )
            lines.append(
                f"  - {dec['decision_id']}{stale_tag} @ {dec['timestamp_utc']} by {dec['reviewer']}: "
                f"decision={dec['decision']} | owner={dec['action_owner']} | reason={dec['reason']}"
            )
    else:
        lines.append("  (no explicit decision recorded yet)")

    lines.append("")
    return "\n".join(lines)


def export_html_review_view(
    *,
    run_dir: Path,
    corpus_path: Path = DEFAULT_CORPUS,
    out_path: Path | None = None,
) -> Path:
    """Generate a compact, self-contained local HTML comparison & review page."""
    views = build_case_views(run_dir=run_dir, corpus_path=corpus_path)
    target_path = out_path or (run_dir / "review_view.html")
    run_id = views[0]["run_id"] if views else run_dir.name

    counts = {
        "total": len(views),
        "needs_attention": sum(1 for v in views if v["review_status"] in ("UNRESOLVED", "STALE_DECISION_NEEDS_REVIEW")),
        "missing_calls": sum(1 for v in views if v["issue_type"] in ("MISSING_TARGET_OUTPUT", "MISSING_JUDGE_OUTPUT")),
        "disputed": sum(1 for v in views if v["issue_type"] == "DISPUTED_OR_UNCERTAIN"),
        "regressions": sum(1 for v in views if v["issue_type"] == "SUBSTANTIVE_REGRESSION"),
        "resolved": sum(1 for v in views if v["review_status"] == "RESOLVED"),
    }

    safe_json = json.dumps(views, ensure_ascii=False).replace("</", "<\\/")
    page_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TrustLens Case Review — {html.escape(run_id)}</title>
<style>
  :root {{ --bg:#0f172a; --panel:#1e293b; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --red:#ef4444; --amber:#f59e0b; --green:#22c55e; --blue:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); display:flex; flex-direction:column; height:100vh; }}
  header {{ padding:12px 18px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; }}
  header h1 {{ margin:0; font-size:16px; }}
  .stats {{ display:flex; gap:8px; flex-wrap:wrap; }}
  .pill {{ padding:4px 10px; border-radius:999px; font-size:12px; border:1px solid var(--border); background:var(--panel); cursor:pointer; color:var(--text); }}
  .pill.active {{ border-color:var(--blue); color:var(--blue); font-weight:600; }}
  .layout {{ display:grid; grid-template-columns:320px 1fr; flex:1; min-height:0; }}
  aside {{ border-right:1px solid var(--border); overflow-y:auto; padding:10px; }}
  main {{ overflow-y:auto; padding:18px 22px; }}
  .case-item {{ padding:10px; border:1px solid var(--border); border-radius:8px; margin-bottom:8px; cursor:pointer; background:var(--panel); }}
  .case-item.active {{ border-color:var(--blue); }}
  .badge {{ display:inline-block; font-size:11px; padding:2px 7px; border-radius:4px; font-weight:600; margin-right:5px; }}
  .b-red {{ background:#7f1d1d; color:#fecaca; }}
  .b-amber {{ background:#78350f; color:#fde68a; }}
  .b-green {{ background:#14532d; color:#bbf7d0; }}
  .b-blue {{ background:#0c4a6e; color:#bae6fd; }}
  .grid-2 {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-top:12px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:8px; padding:12px; }}
  .card h3 {{ margin:0 0 8px 0; font-size:14px; }}
  pre {{ white-space:pre-wrap; word-break:break-word; background:#0b1220; padding:10px; border-radius:6px; border:1px solid var(--border); font-size:12.5px; line-height:1.45; }}
  .passage {{ margin-bottom:10px; padding:10px; background:#0b1220; border-left:3px solid var(--border); border-radius:4px; }}
  .passage.support {{ border-left-color:var(--blue); }}
  .passage.missing {{ border-left-color:var(--red); }}
  .muted {{ color:var(--muted); font-size:12.5px; }}
  code {{ background:#0b1220; padding:2px 5px; border-radius:4px; font-size:12px; }}
</style>
</head>
<body>
<header>
  <h1>TrustLens Compact Case Review — <code>{html.escape(run_id)}</code></h1>
  <div class="stats" id="filters">
    <button class="pill active" data-filter="all">All ({counts['total']})</button>
    <button class="pill" data-filter="attention">Needs Attention ({counts['needs_attention']})</button>
    <button class="pill" data-filter="missing">Missing Calls ({counts['missing_calls']})</button>
    <button class="pill" data-filter="disputed">Disputed/Uncertain ({counts['disputed']})</button>
    <button class="pill" data-filter="regression">Regressions ({counts['regressions']})</button>
    <button class="pill" data-filter="resolved">Resolved ({counts['resolved']})</button>
  </div>
</header>
<div class="layout">
  <aside id="case-list"></aside>
  <main id="case-detail"><p class="muted">Select a case from the prioritized queue.</p></main>
</div>
<script>
const CASES = {safe_json};
let activeFilter = "all";
let selectedId = CASES.length ? CASES[0].case_id : null;

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));

function statusBadge(st) {{
  if (st === "RESOLVED") return '<span class="badge b-green">RESOLVED</span>';
  if (st === "STALE_DECISION_NEEDS_REVIEW") return '<span class="badge b-red">STALE — RE-REVIEW</span>';
  if (st === "UNRESOLVED") return '<span class="badge b-amber">UNRESOLVED</span>';
  return '<span class="badge b-blue">OK</span>';
}}

function issueBadge(t) {{
  if (t.startsWith("MISSING")) return '<span class="badge b-red">' + esc(t) + '</span>';
  if (t === "DISPUTED_OR_UNCERTAIN") return '<span class="badge b-amber">' + esc(t) + '</span>';
  if (t.startsWith("SUBSTANTIVE")) return '<span class="badge b-red">' + esc(t) + '</span>';
  return '<span class="badge b-green">' + esc(t) + '</span>';
}}

function matches(v) {{
  if (activeFilter === "attention") return v.review_status === "UNRESOLVED" || v.review_status === "STALE_DECISION_NEEDS_REVIEW";
  if (activeFilter === "missing") return v.issue_type === "MISSING_TARGET_OUTPUT" || v.issue_type === "MISSING_JUDGE_OUTPUT";
  if (activeFilter === "disputed") return v.issue_type === "DISPUTED_OR_UNCERTAIN";
  if (activeFilter === "regression") return v.issue_type === "SUBSTANTIVE_REGRESSION";
  if (activeFilter === "resolved") return v.review_status === "RESOLVED";
  return true;
}}

function renderList() {{
  const el = document.getElementById("case-list");
  const filtered = CASES.filter(matches);
  if (!filtered.length) {{ el.innerHTML = '<p class="muted">No cases match this filter.</p>'; return; }}
  if (!filtered.some(c => c.case_id === selectedId)) selectedId = filtered[0].case_id;
  el.innerHTML = filtered.map(v => `
    <div class="case-item ${{v.case_id === selectedId ? 'active' : ''}}" onclick="selectCase('${{esc(v.case_id)}}')">
      <div><strong>${{esc(v.case_id)}}</strong> <span class="muted">(${{esc(v.expected_behavior)}} · ${{esc(v.topic)}})</span></div>
      <div style="margin-top:5px;">${{statusBadge(v.review_status)}}${{issueBadge(v.issue_type)}}</div>
      <div class="muted" style="margin-top:4px;">${{esc(v.question.slice(0, 95))}}...</div>
    </div>
  `).join("");
  renderDetail(CASES.find(c => c.case_id === selectedId));
}}

function renderSide(title, ver, s) {{
  return `
    <div class="card">
      <h3>${{title}}: <code>${{esc(ver)}}</code></h3>
      <div class="muted">Target: <code>${{esc(s.attempt_status)}}</code> | Judge: <code>${{esc(s.judge_status)}}</code> (${{esc(s.judge_model_observed || 'none')}})</div>
      <div class="muted" style="margin-top:4px;">Retrieved: <code>${{esc(JSON.stringify(s.retrieved_ids))}}</code> | Ranks: <code>${{esc(JSON.stringify(s.supporting_ranks))}}</code></div>
      <div class="muted" style="margin-top:4px;">Missing Supporting: <code>${{esc(JSON.stringify(s.missing_supporting_ids))}}</code> | Det: <code>${{esc(JSON.stringify(s.det_reasons))}}</code></div>
      <pre>${{esc(s.answer || '(empty / not completed)')}}</pre>
      <div class="muted"><strong>Judge Verdict:</strong></div>
      <pre>${{esc(s.judge_verdict ? JSON.stringify(s.judge_verdict, null, 2) : (s.judge_error || '(none)'))}}</pre>
    </div>`;
}}

function renderDetail(v) {{
  if (!v) return;
  const passages = Object.values(v.passages_full).map(p => {{
    const miss = p.is_supporting && p.candidate_rank === null;
    const cls = miss ? "passage missing" : (p.is_supporting ? "passage support" : "passage");
    return `<div class="${{cls}}">
      <div><strong>[${{esc(p.id)}}]</strong> ${{p.is_supporting ? '<span class="badge b-blue">SUPPORTING</span>' : ''}} ${{miss ? '<span class="badge b-red">DROPPED IN CANDIDATE</span>' : ''}}
      <span class="muted">source=${{esc(p.source_file)}} · base_rank=${{esc(p.baseline_rank)}} · cand_rank=${{esc(p.candidate_rank)}}</span></div>
      <pre style="margin-top:6px;">${{esc(p.text)}}</pre>
    </div>`;
  }}).join("");

  const labelsHtml = v.human_labels.length
    ? v.human_labels.map(l => `<li><strong>${{esc(l.reviewer)}}</strong> (<code>${{esc(l.blind_id)}}</code>, <code>${{esc(l.target_version)}}</code>): B=${{esc(l.behavior_verdict)}}, C=${{esc(l.correctness_verdict)}}, G=${{esc(l.groundedness_verdict)}} — <em>${{esc(l.note || '(no note)')}}</em></li>`).join("")
    : '<li class="muted">No blind human labels recorded yet.</li>';

  const decHtml = v.decision_history.length
    ? v.decision_history.map(d => {{
        const cur = d.evidence_fingerprint === v.evidence_fingerprint ? '<span class="badge b-green">CURRENT</span>' : '<span class="badge b-red">PRIOR / STALE</span>';
        return `<li>${{cur}} <strong>${{esc(d.decision_id)}}</strong> @ ${{esc(d.timestamp_utc)}} by <strong>${{esc(d.reviewer)}}</strong>: <code>${{esc(d.decision)}}</code> (owner: <code>${{esc(d.action_owner)}}</code>) — ${{esc(d.reason)}}</li>`;
      }}).join("")
    : '<li class="muted">No explicit human decision recorded yet.</li>';

  const cmd = `python inspect_case.py --run-dir runs/${{v.run_id}} --case-id ${{v.case_id}} --decide override_fail --owner retrieval --reviewer "Md Taher" --reason "..."`;

  document.getElementById("case-detail").innerHTML = `
    <div>${{statusBadge(v.review_status)}}${{issueBadge(v.issue_type)}} <span class="muted">Fingerprint: <code>${{esc(v.evidence_fingerprint)}}</code></span></div>
    <h2 style="margin:8px 0 4px 0;">${{esc(v.case_id)}} — ${{esc(v.question)}}</h2>
    <div class="muted"><strong>Next Action:</strong> ${{esc(v.recommended_action)}}</div>
    ${{v.disagreement_reasons.length ? '<div class="card" style="margin-top:10px;border-color:var(--amber);"><strong>Disputed / Uncertain Signals:</strong><ul>' + v.disagreement_reasons.map(r => '<li>' + esc(r) + '</li>').join('') + '</ul></div>' : ''}}
    <div class="card" style="margin-top:10px;">
      <h3>Required Facts / Criteria</h3>
      <ul>${{v.required_facts.length ? v.required_facts.map(f => '<li>' + esc(f) + '</li>').join('') : '<li class="muted">(none — abstain case)</li>'}}</ul>
    </div>
    <div class="grid-2">
      ${{renderSide("Baseline", v.baseline_version, v.baseline)}}
      ${{renderSide("Candidate", v.candidate_version, v.candidate)}}
    </div>
    <div class="card" style="margin-top:14px;">
      <h3>Full Supporting &amp; Retrieved Passages</h3>
      ${{passages}}
    </div>
    <div class="grid-2">
      <div class="card"><h3>Raw Blind Human Labels</h3><ul>${{labelsHtml}}</ul></div>
      <div class="card"><h3>Explicit Decision History</h3><ul>${{decHtml}}</ul><div class="muted" style="margin-top:8px;">Record decision via CLI:<br/><code>${{esc(cmd)}}</code></div></div>
    </div>`;
}}

function selectCase(cid) {{ selectedId = cid; renderList(); }}

document.getElementById("filters").addEventListener("click", e => {{
  const btn = e.target.closest("button[data-filter]");
  if (!btn) return;
  activeFilter = btn.dataset.filter;
  document.querySelectorAll("#filters .pill").forEach(p => p.classList.remove("active"));
  btn.classList.add("active");
  renderList();
}});

renderList();
</script>
</body>
</html>
"""
    target_path.write_text(page_html, encoding="utf-8", newline="\n")
    return target_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="TrustLens compact case inspector, explicit decision logger, and local HTML review view."
    )
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to runs/<run_id>.")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--queue", action="store_true", help="Show prioritized review queue (attention items first).")
    parser.add_argument("--case-id", type=str, default=None, help="Inspect one specific case with full passages.")
    parser.add_argument("--export-html", action="store_true", help="Export compact local runs/<run_id>/review_view.html.")
    parser.add_argument("--decide", type=str, choices=list(ALLOWED_DECISIONS), default=None, help="Record an explicit human decision for --case-id.")
    parser.add_argument("--owner", type=str, choices=list(ALLOWED_OWNERS), default="none", help="Where to direct the fix (retrieval, generation, evaluator, rerun, none).")
    parser.add_argument("--reviewer", type=str, default="Md Ashraf")
    parser.add_argument("--reason", type=str, default="", help="Required rationale when using --decide.")
    parser.add_argument("--target-version", type=str, default=None, help="Optional version the decision targets (default: candidate).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.decide is not None:
        if not args.case_id:
            print("ERROR: --decide requires --case-id.")
            return 1
        entry = record_explicit_decision(
            run_dir=args.run_dir,
            case_id=args.case_id,
            reviewer=args.reviewer,
            decision=args.decide,
            action_owner=args.owner,
            reason=args.reason,
            target_version=args.target_version,
            corpus_path=args.corpus,
        )
        print(f"Recorded explicit decision {entry['decision_id']} for {args.case_id}: {entry['decision']} (owner={entry['action_owner']})")

    if args.export_html:
        out = export_html_review_view(run_dir=args.run_dir, corpus_path=args.corpus)
        print(f"Exported compact local HTML review view -> {out}")

    views = build_case_views(run_dir=args.run_dir, corpus_path=args.corpus)
    if args.case_id:
        match = [v for v in views if v["case_id"] == args.case_id]
        if not match:
            print(f"ERROR: Case '{args.case_id}' not found in {args.run_dir}.")
            return 1
        print(format_case_text(match[0]))
    elif args.queue or (not args.export_html and args.decide is None):
        print(format_queue_text(views))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
