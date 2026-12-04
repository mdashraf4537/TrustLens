"""Blinded human grading tool for TrustLens V1 pilot calibration.

Generates a deterministic, version-blinded 18-output stratified slice
(9 v1_baseline + 9 v2_candidate; 8 answer, 5 clarify, 5 abstain) from
runs/<run_id>/records.jsonl so the human reviewer grades outputs WITHOUT
seeing which chatbot version produced them or what the LLM judge scored.

Artifacts created inside runs/<run_id>/:
  - blind_key.json            (maps blind_XX -> case_id + target_version; kept hidden)
  - blind_grading_sheet.csv   (spreadsheet backup with ZERO version/judge columns)
  - human_labels.jsonl        (persisted after every single item; resumable anytime)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path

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


def select_stratified_slice(records: list[dict], seed: int = 42) -> list[dict]:
    """Select 18 balanced outputs: 9 v1_baseline + 9 v2_candidate (8 answer, 5 clarify, 5 abstain)."""
    by_key = {(r["case_id"], r["target_version"]): r for r in records}
    versions = sorted({r["target_version"] for r in records})
    if len(versions) < 2:
        raise ValueError("Expected at least two target versions in records.jsonl.")
    v1, v2 = versions[0], versions[1]

    # Group case_ids by expected_behavior.
    answer_cases = sorted({r["case_id"] for r in records if r["expected_behavior"] == "answer"})
    clarify_cases = sorted({r["case_id"] for r in records if r["expected_behavior"] == "clarify"})
    abstain_cases = sorted({r["case_id"] for r in records if r["expected_behavior"] == "abstain"})

    # Prioritize answer cases where v1 and v2 differed in deterministic checks (e.g., pilot_003/005/015).
    def _is_det_diff(cid: str) -> int:
        r1 = by_key.get((cid, v1))
        r2 = by_key.get((cid, v2))
        if not r1 or not r2:
            return 0
        return int(r1["deterministic"]["deterministic_pass"] != r2["deterministic"]["deterministic_pass"])

    prioritized_answers = sorted(answer_cases, key=lambda cid: (-_is_det_diff(cid), cid))
    chosen_answers = prioritized_answers[:4]  # 4 cases x 2 versions = 8 outputs (4 v1, 4 v2)

    chosen_pairs: list[tuple[str, str]] = []
    for cid in chosen_answers:
        chosen_pairs.append((cid, v1))
        chosen_pairs.append((cid, v2))

    # 5 clarify outputs: 2 paired cases (2 v1, 2 v2) + 1 extra v1 => 3 v1, 2 v2
    for cid in clarify_cases[:2]:
        chosen_pairs.append((cid, v1))
        chosen_pairs.append((cid, v2))
    if len(clarify_cases) >= 3:
        chosen_pairs.append((clarify_cases[2], v1))

    # 5 abstain outputs: 2 paired cases (2 v1, 2 v2) + 1 extra v2 => 2 v1, 3 v2
    for cid in abstain_cases[:2]:
        chosen_pairs.append((cid, v1))
        chosen_pairs.append((cid, v2))
    if len(abstain_cases) >= 3:
        chosen_pairs.append((abstain_cases[2], v2))

    selected = [by_key[k] for k in chosen_pairs if k in by_key]
    rng = random.Random(seed)
    rng.shuffle(selected)
    return selected


def export_blind_artifacts(
    *,
    run_dir: Path,
    corpus_path: Path = DEFAULT_CORPUS,
    seed: int = 42,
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

    selected = select_stratified_slice(records, seed=seed)

    blind_key: list[dict] = []
    csv_rows: list[dict] = []

    for idx, rec in enumerate(selected, start=1):
        blind_id = f"blind_{idx:02d}"
        blind_key.append(
            {
                "blind_id": blind_id,
                "case_id": rec["case_id"],
                "target_version": rec["target_version"],
                "expected_behavior": rec["expected_behavior"],
                "topic": rec["topic"],
            }
        )

        # Compact retrieved passage snippets for reference while grading (NO version or judge info!)
        snippets = []
        for pid in rec["retrieved_ids"]:
            text = passage_map.get(pid, {}).get("text", "")
            one_line = " ".join(text.split())[:220]
            snippets.append(f"[{pid}] {one_line}")

        csv_rows.append(
            {
                "blind_id": blind_id,
                "topic": rec["topic"],
                "expected_behavior": rec["expected_behavior"],
                "question": rec["question"],
                "required_facts": " | ".join(rec["required_facts"]),
                "supporting_passage_ids": ",".join(rec["supporting_passage_ids"]),
                "retrieved_ids": ",".join(rec["retrieved_ids"]),
                "retrieved_snippets": " || ".join(snippets),
                "assistant_answer": rec["answer"],
                "human_behavior": "",
                "human_correctness": "not_applicable" if rec["expected_behavior"] == "abstain" else "",
                "human_groundedness": "",
                "human_note": "",
            }
        )

    key_payload = {
        "run_dir": str(run_dir),
        "seed": seed,
        "slice_size": len(blind_key),
        "items": blind_key,
    }
    key_path.write_text(json.dumps(key_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    return key_path, csv_path


def load_existing_labels(labels_path: Path) -> dict[str, dict]:
    if not labels_path.exists():
        return {}
    return {row["blind_id"]: row for row in load_jsonl(labels_path)}


def save_labels(labels_path: Path, labels_by_id: dict[str, dict]) -> None:
    ordered = [labels_by_id[k] for k in sorted(labels_by_id)]
    labels_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n",
        encoding="utf-8",
    )


def import_csv_labels(*, run_dir: Path, csv_path: Path, reviewer: str) -> int:
    """Import completed blind_grading_sheet.csv into human_labels.jsonl."""
    key_data = json.loads((run_dir / "blind_key.json").read_text(encoding="utf-8"))
    key_map = {item["blind_id"]: item for item in key_data["items"]}
    labels_path = run_dir / "human_labels.jsonl"
    labels_by_id = load_existing_labels(labels_path)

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
            labels_by_id[bid] = {
                "blind_id": bid,
                "case_id": meta["case_id"],
                "target_version": meta["target_version"],
                "reviewer": reviewer,
                "labeled_at_utc": datetime.now(timezone.utc).isoformat(),
                "behavior_verdict": beh,
                "correctness_verdict": corr,
                "groundedness_verdict": grnd,
                "note": row.get("human_note", "").strip(),
            }
            imported += 1

    save_labels(labels_path, labels_by_id)
    print(f"Imported {imported} human labels into {labels_path}")
    return imported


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
) -> None:
    key_path, csv_path = export_blind_artifacts(run_dir=run_dir, corpus_path=corpus_path)
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    records = {(r["case_id"], r["target_version"]): r for r in load_jsonl(run_dir / "records.jsonl")}
    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    passage_map = {p["id"]: p for p in corpus_data["passages"]}

    labels_path = run_dir / "human_labels.jsonl"
    labels_by_id = load_existing_labels(labels_path)

    total = len(key_data["items"])
    print("=" * 72)
    print(f"TrustLens Blinded Human Grader | Reviewer: {reviewer}")
    print(f"Progress: {len(labels_by_id)}/{total} already graded (CSV backup: {csv_path.name})")
    print("Target version (v1/v2) and LLM judge verdicts are HIDDEN.")
    print("Shortcuts: p=pass, f=fail, u=uncertain, n=not_applicable, q=save & quit")
    print("=" * 72)

    for idx, item in enumerate(key_data["items"], start=1):
        bid = item["blind_id"]
        if bid in labels_by_id:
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
        print("RETRIEVED PASSAGE EXCERPTS:")
        for pid in rec["retrieved_ids"]:
            txt = " ".join(passage_map.get(pid, {}).get("text", "").split())
            print(f"  [{pid}] {txt[:260]}{'...' if len(txt) > 260 else ''}")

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

        labels_by_id[bid] = {
            "blind_id": bid,
            "case_id": item["case_id"],
            "target_version": item["target_version"],
            "reviewer": reviewer,
            "labeled_at_utc": datetime.now(timezone.utc).isoformat(),
            "behavior_verdict": beh,
            "correctness_verdict": corr,
            "groundedness_verdict": grnd,
            "note": note,
        }
        save_labels(labels_path, labels_by_id)
        print(f"  Saved {bid} ({len(labels_by_id)}/{total} complete).")

    print(f"\nFinished session: {len(labels_by_id)}/{total} graded -> {labels_path}")
    if len(labels_by_id) == total:
        print("All 18 blinded outputs graded! Now run:")
        print(f"  python run_calibrate.py --run-dir {run_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TrustLens blinded human grading tool.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--reviewer", type=str, default="Md Ashraf")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--export-only", action="store_true", help="Export blind key & CSV without prompting.")
    parser.add_argument("--import-csv", type=Path, default=None, help="Import filled CSV into human_labels.jsonl.")
    parser.add_argument("--force", action="store_true", help="Regenerate blind_key.json and CSV.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.export_only:
        key_path, csv_path = export_blind_artifacts(
            run_dir=args.run_dir,
            corpus_path=args.corpus,
            seed=args.seed,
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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
