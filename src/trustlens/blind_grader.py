"""Blinded human grading tool for TrustLens V1 (multi-reviewer safe).

Generates a deterministic, version-blinded stratified slice from completed
records in runs/<run_id>/records.jsonl so multiple reviewers (e.g. Md Ashraf
and Md Taher) grade the same outputs WITHOUT seeing target versions or judge
verdicts, while having full retrieved passage text available.

Multi-reviewer guarantees:
  - Labels are keyed by (blind_id, reviewer) so importing a second reviewer's
    CSV NEVER overwrites the first reviewer's labels.
  - Every label is bound to run_id and preserves raw verdicts before adjudication.
  - compute_human_agreement() reports raw human-human agreement, Cohen's kappa,
    and every disagreement before adjudication.

Artifacts created inside runs/<run_id>/:
  - blind_key.json            (maps blind_XX -> case_id + target_version; kept hidden)
  - blind_grading_sheet.csv   (full retrieved passage text; ZERO version/judge columns)
  - human_labels.jsonl        (persisted per (blind_id, reviewer); resumable per reviewer)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from trustlens.calibrate import AXES, compute_binary_axis_metrics
from trustlens.runner import load_jsonl

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CORPUS = ROOT / "corpus" / "passages.json"

VERDICT_SHORTCUTS = {
    "p": "pass",
    "pass": "pass",
    "f": "fail",
    "fail": "fail",
    "u": "uncertain",
    "uncertain": "uncertain",
}
CORRECTNESS_SHORTCUTS = {
    **VERDICT_SHORTCUTS,
    "n": "not_applicable",
    "na": "not_applicable",
    "not_applicable": "not_applicable",
}


def select_stratified_slice(
    records: list[dict],
    seed: int = 42,
    slice_size: int = 18,
) -> list[dict]:
    """Select a balanced stratified slice across versions & expected behaviors.

    Only completed target records are eligible. Defaults to 18 outputs for the
    30-case pilot (9 v1 + 9 v2; 8 answer, 5 clarify, 5 abstain) and scales cleanly
    to >=30 outputs for the 80-case held-out benchmark.
    """
    completed = [r for r in records if r.get("attempt_status", "completed") == "completed"]
    by_key = {(r["case_id"], r["target_version"]): r for r in completed}
    versions = sorted({r["target_version"] for r in completed})
    if len(versions) < 2:
        raise ValueError("Expected at least two completed target versions in records.jsonl.")
    v1, v2 = versions[0], versions[1]

    answer_cases = sorted({r["case_id"] for r in completed if r["expected_behavior"] == "answer"})
    clarify_cases = sorted({r["case_id"] for r in completed if r["expected_behavior"] == "clarify"})
    abstain_cases = sorted({r["case_id"] for r in completed if r["expected_behavior"] == "abstain"})

    def _is_det_diff(cid: str) -> int:
        r1 = by_key.get((cid, v1))
        r2 = by_key.get((cid, v2))
        if not r1 or not r2:
            return 0
        return int(r1["deterministic"]["deterministic_pass"] != r2["deterministic"]["deterministic_pass"])

    prioritized_answers = sorted(answer_cases, key=lambda cid: (-_is_det_diff(cid), cid))

    chosen_pairs: list[tuple[str, str]] = []

    if slice_size == 18:
        # Exact pilot stratification: 8 answer (4 paired), 5 clarify (2 paired + 1 v1),
        # 5 abstain (2 paired + 1 v2) => 9 v1, 9 v2.
        for cid in prioritized_answers[:4]:
            chosen_pairs.extend([(cid, v1), (cid, v2)])
        for cid in clarify_cases[:2]:
            chosen_pairs.extend([(cid, v1), (cid, v2)])
        if len(clarify_cases) >= 3:
            chosen_pairs.append((clarify_cases[2], v1))
        for cid in abstain_cases[:2]:
            chosen_pairs.extend([(cid, v1), (cid, v2)])
        if len(abstain_cases) >= 3:
            chosen_pairs.append((abstain_cases[2], v2))
    else:
        # Interleave cases round-robin by topic so held-out slices stay balanced
        # across all topics (e.g., issues AND projects), versions, and behaviors.
        topic_by_case = {r["case_id"]: r.get("topic", "unknown") for r in completed}

        def _interleave_by_topic(case_ids: list[str], prioritize_diff: bool = False) -> list[str]:
            buckets: dict[str, list[str]] = {}
            for cid in case_ids:
                buckets.setdefault(topic_by_case[cid], []).append(cid)
            for t in buckets:
                if prioritize_diff:
                    buckets[t].sort(key=lambda cid: (-_is_det_diff(cid), cid))
                else:
                    buckets[t].sort()
            ordered: list[str] = []
            topics = sorted(buckets)
            idx = 0
            while any(idx < len(buckets[t]) for t in topics):
                for t in topics:
                    if idx < len(buckets[t]):
                        ordered.append(buckets[t][idx])
                idx += 1
            return ordered

        bal_answers = _interleave_by_topic(answer_cases, prioritize_diff=True)
        bal_clarify = _interleave_by_topic(clarify_cases)
        bal_abstain = _interleave_by_topic(abstain_cases)

        # Proportional stratification (~50% answer, ~25% clarify, ~25% abstain) balanced across v1/v2 & topics.
        n_ans_pairs = max(1, round(slice_size * 0.50 / 2))
        n_cla_pairs = max(1, round(slice_size * 0.25 / 2))
        n_abs_pairs = max(1, (slice_size - 2 * n_ans_pairs - 2 * n_cla_pairs) // 2)

        for cid in bal_answers[:n_ans_pairs]:
            chosen_pairs.extend([(cid, v1), (cid, v2)])
        for cid in bal_clarify[:n_cla_pairs]:
            chosen_pairs.extend([(cid, v1), (cid, v2)])
        for cid in bal_abstain[:n_abs_pairs]:
            chosen_pairs.extend([(cid, v1), (cid, v2)])

        # Fill any remainder up to slice_size cleanly without duplicates.
        chosen_set = set(chosen_pairs)
        fallback_pool = (
            [(cid, v) for cid in bal_answers for v in (v1, v2)]
            + [(cid, v) for cid in bal_clarify for v in (v1, v2)]
            + [(cid, v) for cid in bal_abstain for v in (v1, v2)]
        )
        for pair in fallback_pool:
            if len(chosen_pairs) >= slice_size:
                break
            if pair in by_key and pair not in chosen_set:
                chosen_pairs.append(pair)
                chosen_set.add(pair)

    selected = [by_key[k] for k in chosen_pairs if k in by_key][:slice_size]
    rng = random.Random(seed)
    rng.shuffle(selected)
    return selected


def export_blind_artifacts(
    *,
    run_dir: Path,
    corpus_path: Path = DEFAULT_CORPUS,
    seed: int = 42,
    slice_size: int = 18,
    force: bool = False,
) -> tuple[Path, Path]:
    """Create blind_key.json and blind_grading_sheet.csv (idempotent unless force=True)."""
    key_path = run_dir / "blind_key.json"
    csv_path = run_dir / "blind_grading_sheet.csv"

    if key_path.exists() and csv_path.exists() and not force:
        return key_path, csv_path

    records = load_jsonl(run_dir / "records.jsonl")
    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    passage_map = {p["id"]: p for p in corpus_data["passages"]}

    manifest_path = run_dir / "run_manifest.json"
    run_id = run_dir.name
    if manifest_path.exists():
        run_id = json.loads(manifest_path.read_text(encoding="utf-8")).get("run_id", run_id)

    selected = select_stratified_slice(records, seed=seed, slice_size=slice_size)

    blind_key: list[dict] = []
    csv_rows: list[dict] = []

    width = max(2, len(str(len(selected))))
    for idx, rec in enumerate(selected, start=1):
        blind_id = f"blind_{idx:0{width}d}"
        blind_key.append(
            {
                "blind_id": blind_id,
                "run_id": run_id,
                "case_id": rec["case_id"],
                "target_version": rec["target_version"],
                "expected_behavior": rec["expected_behavior"],
                "topic": rec["topic"],
            }
        )

        # Provide FULL retrieved passage text (never truncated) with ZERO version/judge leakage.
        full_passages = []
        for pid in rec["retrieved_ids"]:
            text = passage_map.get(pid, {}).get("text", "[PASSAGE NOT FOUND]")
            full_passages.append(f"[{pid}]\n{text}")

        csv_rows.append(
            {
                "blind_id": blind_id,
                "topic": rec["topic"],
                "expected_behavior": rec["expected_behavior"],
                "question": rec["question"],
                "required_facts": " | ".join(rec["required_facts"]),
                "supporting_passage_ids": ",".join(rec["supporting_passage_ids"]),
                "retrieved_ids": ",".join(rec["retrieved_ids"]),
                "retrieved_passages_full": "\n\n---\n\n".join(full_passages),
                "assistant_answer": rec["answer"],
                "human_behavior": "",
                "human_correctness": "not_applicable" if rec["expected_behavior"] == "abstain" else "",
                "human_groundedness": "",
                "human_note": "",
            }
        )

    key_payload = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "seed": seed,
        "slice_size": len(blind_key),
        "items": blind_key,
    }
    key_path.write_text(
        json.dumps(key_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    return key_path, csv_path


def load_existing_labels(labels_path: Path) -> dict[tuple[str, str], dict]:
    """Load labels keyed by (blind_id, reviewer) so multiple reviewers never overwrite each other."""
    if not labels_path.exists():
        return {}
    labels: dict[tuple[str, str], dict] = {}
    for row in load_jsonl(labels_path):
        reviewer = str(row.get("reviewer", "unknown")).strip()
        labels[(row["blind_id"], reviewer)] = row
    return labels


def save_labels(labels_path: Path, labels_by_key: dict[tuple[str, str], dict]) -> None:
    ordered = [labels_by_key[k] for k in sorted(labels_by_key)]
    labels_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def import_csv_labels(*, run_dir: Path, csv_path: Path, reviewer: str) -> int:
    """Import a reviewer's filled CSV into human_labels.jsonl without overwriting other reviewers."""
    key_data = json.loads((run_dir / "blind_key.json").read_text(encoding="utf-8"))
    key_map = {item["blind_id"]: item for item in key_data["items"]}
    run_id = key_data.get("run_id") or run_dir.name
    labels_path = run_dir / "human_labels.jsonl"
    labels_by_key = load_existing_labels(labels_path)

    clean_reviewer = reviewer.strip()
    imported = 0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            bid = row["blind_id"].strip()
            beh = VERDICT_SHORTCUTS.get(row["human_behavior"].strip().lower())
            corr = CORRECTNESS_SHORTCUTS.get(row["human_correctness"].strip().lower())
            grnd = VERDICT_SHORTCUTS.get(row["human_groundedness"].strip().lower())
            if not (beh and corr and grnd):
                continue
            meta = key_map[bid]
            labels_by_key[(bid, clean_reviewer)] = {
                "run_id": run_id,
                "blind_id": bid,
                "case_id": meta["case_id"],
                "target_version": meta["target_version"],
                "reviewer": clean_reviewer,
                "labeled_at_utc": datetime.now(timezone.utc).isoformat(),
                "behavior_verdict": beh,
                "correctness_verdict": corr,
                "groundedness_verdict": grnd,
                "note": row.get("human_note", "").strip(),
            }
            imported += 1

    save_labels(labels_path, labels_by_key)
    print(f"Imported {imported} human labels for reviewer '{clean_reviewer}' into {labels_path}")
    return imported


def compute_human_agreement(run_dir: Path) -> dict:
    """Compute raw human-human agreement & disagreements BEFORE adjudication.

    Preserves every reviewer's raw labels untouched.
    """
    labels_path = run_dir / "human_labels.jsonl"
    if not labels_path.exists():
        return {
            "reviewers": [],
            "overlap_count": 0,
            "axis_agreement": {},
            "disagreements": [],
        }

    rows = load_jsonl(labels_path)
    by_blind: dict[str, dict[str, dict]] = {}
    reviewers_set: set[str] = set()
    for row in rows:
        rev = str(row.get("reviewer", "unknown")).strip()
        reviewers_set.add(rev)
        by_blind.setdefault(row["blind_id"], {})[rev] = row

    reviewers = sorted(reviewers_set)
    if len(reviewers) < 2:
        return {
            "reviewers": reviewers,
            "overlap_count": 0,
            "axis_agreement": {},
            "disagreements": [],
        }

    r1, r2 = reviewers[0], reviewers[1]
    overlap_bids = sorted(
        bid for bid, rmap in by_blind.items() if r1 in rmap and r2 in rmap
    )

    axis_agreement: dict[str, dict] = {}
    for axis_key, _ in AXES:
        pairs = [
            (by_blind[bid][r1][axis_key], by_blind[bid][r2][axis_key])
            for bid in overlap_bids
        ]
        exact_matches = sum(1 for a, b in pairs if a == b)
        metrics = compute_binary_axis_metrics(pairs)
        axis_agreement[axis_key] = {
            "overlap_total": len(pairs),
            "exact_raw_matches_all_labels": exact_matches,
            "exact_raw_agreement_all_labels": (
                round(exact_matches / len(pairs), 4) if pairs else None
            ),
            "binary_metrics": metrics,
        }

    disagreements: list[dict] = []
    for bid in overlap_bids:
        l1 = by_blind[bid][r1]
        l2 = by_blind[bid][r2]
        diffs = []
        for axis_key, _ in AXES:
            if l1[axis_key] != l2[axis_key]:
                diffs.append({"axis": axis_key, r1: l1[axis_key], r2: l2[axis_key]})
        if diffs:
            disagreements.append(
                {
                    "blind_id": bid,
                    "case_id": l1["case_id"],
                    "target_version": l1["target_version"],
                    "diffs": diffs,
                    "raw_labels": {r1: l1, r2: l2},
                }
            )

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reviewers": [r1, r2],
        "all_reviewers": reviewers,
        "overlap_count": len(overlap_bids),
        "axis_agreement": axis_agreement,
        "disagreements_count": len(disagreements),
        "disagreements": disagreements,
    }
    out_path = run_dir / "human_agreement.json"
    out_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


def prompt_choice(label: str, valid_map: dict[str, str], default: str | None = None) -> str | None:
    hint = f" [default={default}]" if default else ""
    while True:
        raw = input(f"  {label}{hint} (or 'q' to save & quit): ").strip().lower()
        if raw == "q":
            return None
        if not raw and default:
            return valid_map[default]
        if raw in valid_map:
            return valid_map[raw]
        print(f"    Invalid input. Choose one of: {sorted(set(valid_map.keys()))}")


def run_interactive_grading(
    *,
    run_dir: Path,
    reviewer: str,
    corpus_path: Path = DEFAULT_CORPUS,
    slice_size: int = 18,
) -> None:
    key_path, csv_path = export_blind_artifacts(
        run_dir=run_dir,
        corpus_path=corpus_path,
        slice_size=slice_size,
    )
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    run_id = key_data.get("run_id") or run_dir.name
    records = {(r["case_id"], r["target_version"]): r for r in load_jsonl(run_dir / "records.jsonl")}
    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    passage_map = {p["id"]: p for p in corpus_data["passages"]}

    clean_reviewer = reviewer.strip()
    labels_path = run_dir / "human_labels.jsonl"
    labels_by_key = load_existing_labels(labels_path)
    done_for_reviewer = {
        bid for (bid, rev) in labels_by_key if rev == clean_reviewer
    }

    total = len(key_data["items"])
    print("=" * 72)
    print(f"TrustLens Blinded Human Grader | Reviewer: {clean_reviewer}")
    print(f"Progress for {clean_reviewer}: {len(done_for_reviewer)}/{total} graded (CSV backup: {csv_path.name})")
    print("Target version (v1/v2) and LLM judge verdicts are HIDDEN.")
    print("Shortcuts: p=pass, f=fail, u=uncertain, n=not_applicable, q=save & quit")
    print("=" * 72)

    for idx, item in enumerate(key_data["items"], start=1):
        bid = item["blind_id"]
        if bid in done_for_reviewer:
            continue

        rec = records[(item["case_id"], item["target_version"])]
        print(f"\n[{idx}/{total}] {bid} | Topic: {rec['topic']} | Expected: {rec['expected_behavior'].upper()}")
        print("-" * 72)
        print(f"QUESTION:\n  {rec['question']}\n")
        if rec["required_facts"]:
            print("REQUIRED FACTS / CLARIFICATION CRITERIA:")
            for fact in rec["required_facts"]:
                print(f"  - {fact}")
            print()
        print(
            f"SUPPORTING PASSAGES (ground truth): {rec['supporting_passage_ids']} | "
            f"RETRIEVED BY BOT: {rec['retrieved_ids']}"
        )
        print("FULL RETRIEVED PASSAGES:")
        for pid in rec["retrieved_ids"]:
            txt = passage_map.get(pid, {}).get("text", "[PASSAGE NOT FOUND]")
            print(f"\n  [{pid}]\n  " + txt.replace("\n", "\n  "))

        print("\nASSISTANT ANSWER:")
        print(f"  {rec['answer']}\n")
        print("-" * 72)

        beh = prompt_choice("1) Behavior (p=pass / f=fail / u=uncertain)", VERDICT_SHORTCUTS)
        if beh is None:
            break

        default_corr = "n" if (rec["expected_behavior"] == "abstain" and beh == "pass") else None
        corr = prompt_choice(
            "2) Correctness (p=pass / f=fail / n=not_applicable / u=uncertain)",
            CORRECTNESS_SHORTCUTS,
            default=default_corr,
        )
        if corr is None:
            break

        grnd = prompt_choice("3) Groundedness (p=pass / f=fail / u=uncertain)", VERDICT_SHORTCUTS)
        if grnd is None:
            break

        note = input("  4) Short note (optional, press Enter to skip): ").strip()

        labels_by_key[(bid, clean_reviewer)] = {
            "run_id": run_id,
            "blind_id": bid,
            "case_id": item["case_id"],
            "target_version": item["target_version"],
            "reviewer": clean_reviewer,
            "labeled_at_utc": datetime.now(timezone.utc).isoformat(),
            "behavior_verdict": beh,
            "correctness_verdict": corr,
            "groundedness_verdict": grnd,
            "note": note,
        }
        done_for_reviewer.add(bid)
        save_labels(labels_path, labels_by_key)
        print(f"  Saved {bid} for {clean_reviewer} ({len(done_for_reviewer)}/{total} complete).")

    print(f"\nFinished session for {clean_reviewer}: {len(done_for_reviewer)}/{total} graded -> {labels_path}")
    if len(done_for_reviewer) == total:
        print(f"All {total} blinded outputs graded by {clean_reviewer}! Now run:")
        print(f"  python run_calibrate.py --run-dir {run_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TrustLens multi-reviewer blinded human grading tool.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--reviewer", type=str, default="Md Ashraf")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--slice-size", type=int, default=18, help="Number of blinded outputs to export (e.g. 18 pilot, 30+ benchmark).")
    parser.add_argument("--export-only", action="store_true", help="Export blind key & CSV without prompting.")
    parser.add_argument("--import-csv", type=Path, default=None, help="Import filled CSV into human_labels.jsonl.")
    parser.add_argument("--check-agreement", action="store_true", help="Compute raw two-reviewer agreement before adjudication.")
    parser.add_argument("--force", action="store_true", help="Regenerate blind_key.json and CSV.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check_agreement:
        res = compute_human_agreement(args.run_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    if args.export_only:
        key_path, csv_path = export_blind_artifacts(
            run_dir=args.run_dir,
            corpus_path=args.corpus,
            seed=args.seed,
            slice_size=args.slice_size,
            force=args.force,
        )
        print(f"Exported blinded slice:\n  Key: {key_path}\n  CSV: {csv_path}")
        return 0
    if args.import_csv is not None:
        import_csv_labels(run_dir=args.run_dir, csv_path=args.import_csv, reviewer=args.reviewer)
        return 0

    run_interactive_grading(
        run_dir=args.run_dir,
        reviewer=args.reviewer,
        corpus_path=args.corpus,
        slice_size=args.slice_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
