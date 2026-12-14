"""Split-boundary enforcement, corpus fingerprinting, and pre-run validation.

Guarantees that pilot tuning never accesses held-out passages or topics, and
that benchmark runs validate allowed sources before any model/API calls occur.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


class BoundaryViolationError(ValueError):
    """Raised before model calls when a dataset or retrieval violates split rules."""


def normalize_lf_bytes(raw: bytes) -> bytes:
    """Normalize CRLF/CR line endings to LF for cross-platform hashing."""
    return raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def sha256_raw_file(path: Path) -> str:
    """Compute SHA-256 of the raw bytes on disk."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_lf_file(path: Path) -> str:
    """Compute SHA-256 after normalizing line endings to LF."""
    return hashlib.sha256(normalize_lf_bytes(path.read_bytes())).hexdigest()


def _id_range(ids: Iterable[str]) -> dict[str, str] | None:
    ordered = sorted(ids)
    if not ordered:
        return None
    return {"first": ordered[0], "last": ordered[-1]}


def infer_split_from_dataset(dataset_path: Path) -> str:
    """Infer split policy name from dataset filename when --split auto is used."""
    stem = dataset_path.stem.lower()
    if "pilot" in stem:
        return "pilot"
    if "benchmark" in stem or "held_out" in stem or "heldout" in stem:
        return "held_out"
    raise BoundaryViolationError(
        f"Cannot infer corpus split from dataset name '{dataset_path.name}'. "
        "Pass an explicit --split ('pilot', 'held_out', or 'all')."
    )


@dataclass(frozen=True)
class SplitPolicy:
    """Immutable boundary policy resolved against a frozen corpus."""

    policy_name: str
    requested_split: str
    allowed_splits: tuple[str, ...]
    reserved_splits: tuple[str, ...]
    allowed_topics: tuple[str, ...]
    reserved_topics: tuple[str, ...]
    allowed_passage_ids: tuple[str, ...]
    reserved_passage_ids: tuple[str, ...]
    corpus_fingerprint: dict

    def to_dict(self) -> dict:
        return {
            "policy_name": self.policy_name,
            "requested_split": self.requested_split,
            "allowed_splits": list(self.allowed_splits),
            "reserved_splits": list(self.reserved_splits),
            "allowed_topics": list(self.allowed_topics),
            "reserved_topics": list(self.reserved_topics),
            "allowed_passage_count": len(self.allowed_passage_ids),
            "reserved_passage_count": len(self.reserved_passage_ids),
            "allowed_passage_id_range": _id_range(self.allowed_passage_ids),
            "reserved_passage_id_range": _id_range(self.reserved_passage_ids),
            "corpus_fingerprint": self.corpus_fingerprint,
        }


def resolve_split_policy(
    corpus_path: Path,
    *,
    dataset_path: Path | None = None,
    split: str = "auto",
    manifest_path: Path | None = None,
) -> tuple[SplitPolicy, dict[str, dict]]:
    """Load corpus metadata and resolve the allowed vs. reserved split boundary."""
    resolved_split = split.strip().lower() if split else "auto"
    if resolved_split == "auto":
        if dataset_path is None:
            raise BoundaryViolationError(
                "Dataset path is required when split='auto'."
            )
        resolved_split = infer_split_from_dataset(dataset_path)

    if resolved_split == "pilot":
        allowed_splits = ("pilot",)
        policy_name = "pilot_only"
    elif resolved_split == "held_out":
        allowed_splits = ("held_out",)
        policy_name = "held_out_only"
    elif resolved_split == "all":
        allowed_splits = ("pilot", "held_out")
        policy_name = "full_corpus"
    else:
        raise BoundaryViolationError(
            f"Unsupported split '{split}'. Expected 'auto', 'pilot', 'held_out', or 'all'."
        )

    corpus_data = json.loads(corpus_path.read_text(encoding="utf-8"))
    passages: list[dict] = corpus_data.get("passages", [])
    if not passages:
        raise BoundaryViolationError(f"Corpus file has no passages: {corpus_path}")

    all_passages_by_id: dict[str, dict] = {}
    all_splits: set[str] = set()
    allowed_ids: list[str] = []
    reserved_ids: list[str] = []
    allowed_topics: set[str] = set()
    reserved_topics: set[str] = set()
    active_passages: list[dict] = []

    for p in passages:
        pid = p["id"]
        p_split = p["split"]
        p_topic = p["topic"]
        all_passages_by_id[pid] = p
        all_splits.add(p_split)
        if p_split in allowed_splits:
            allowed_ids.append(pid)
            allowed_topics.add(p_topic)
            active_passages.append(p)
        else:
            reserved_ids.append(pid)
            reserved_topics.add(p_topic)

    if not allowed_ids:
        raise BoundaryViolationError(
            f"Split '{resolved_split}' matched 0 passages in {corpus_path}."
        )

    reserved_splits = tuple(sorted(all_splits - set(allowed_splits)))
    active_index_bytes = json.dumps(
        {
            "corpus_version": corpus_data.get("corpus_version", "unknown"),
            "allowed_splits": list(allowed_splits),
            "passages": active_passages,
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    active_index_sha256 = hashlib.sha256(active_index_bytes).hexdigest()

    corpus_raw_sha256 = sha256_raw_file(corpus_path)
    corpus_lf_sha256 = sha256_lf_file(corpus_path)

    candidate_manifest = manifest_path or (corpus_path.parent / "corpus_manifest.json")
    manifest_passages_sha256: str | None = None
    manifest_hash_matches_lf: bool | None = None
    manifest_hash_matches_raw: bool | None = None
    if candidate_manifest.exists():
        manifest_data = json.loads(candidate_manifest.read_text(encoding="utf-8"))
        manifest_passages_sha256 = manifest_data.get("chunking", {}).get("passages_sha256")
        if manifest_passages_sha256:
            manifest_hash_matches_lf = manifest_passages_sha256 == corpus_lf_sha256
            manifest_hash_matches_raw = manifest_passages_sha256 == corpus_raw_sha256

    corpus_fingerprint = {
        "corpus_version": corpus_data.get("corpus_version", "unknown"),
        "line_ending_policy": "lf",
        "corpus_lf_sha256": corpus_lf_sha256,
        "corpus_raw_sha256": corpus_raw_sha256,
        "raw_matches_lf": corpus_raw_sha256 == corpus_lf_sha256,
        "active_index_sha256": active_index_sha256,
        "manifest_passages_sha256": manifest_passages_sha256,
        "manifest_hash_matches_lf": manifest_hash_matches_lf,
        "manifest_hash_matches_raw": manifest_hash_matches_raw,
        "total_corpus_passages": len(passages),
        "allowed_passage_count": len(allowed_ids),
        "reserved_passage_count": len(reserved_ids),
    }

    policy = SplitPolicy(
        policy_name=policy_name,
        requested_split=split,
        allowed_splits=tuple(allowed_splits),
        reserved_splits=reserved_splits,
        allowed_topics=tuple(sorted(allowed_topics)),
        reserved_topics=tuple(sorted(reserved_topics)),
        allowed_passage_ids=tuple(allowed_ids),
        reserved_passage_ids=tuple(reserved_ids),
        corpus_fingerprint=corpus_fingerprint,
    )
    return policy, all_passages_by_id


def summarize_dataset_counts(cases: list[dict]) -> dict:
    """Count frozen cases by expected_behavior and topic."""
    behavior_counts = Counter(str(c.get("expected_behavior", "unknown")) for c in cases)
    topic_counts = Counter(str(c.get("topic", "unknown")) for c in cases)
    return {
        "total_cases": len(cases),
        "by_expected_behavior": dict(sorted(behavior_counts.items())),
        "by_topic": dict(sorted(topic_counts.items())),
    }


def validate_dataset_boundary(
    cases: list[dict],
    policy: SplitPolicy,
    all_passages_by_id: dict[str, dict],
) -> dict:
    """Validate all cases against the split policy before any model calls.

    Raises BoundaryViolationError on the first set of violations found.
    """
    violations: list[str] = []
    allowed_topics_set = set(policy.allowed_topics)
    reserved_topics_set = set(policy.reserved_topics)
    allowed_ids_set = set(policy.allowed_passage_ids)
    reserved_ids_set = set(policy.reserved_passage_ids)
    allowed_splits_set = set(policy.allowed_splits)

    seen_case_ids: set[str] = set()

    for idx, case in enumerate(cases, start=1):
        case_id = str(case.get("case_id") or f"<row_{idx}>")
        if case_id in seen_case_ids:
            violations.append(f"{case_id}: duplicate case_id in dataset.")
        seen_case_ids.add(case_id)

        topic = case.get("topic")
        if not topic:
            violations.append(f"{case_id}: missing 'topic' field.")
        elif topic in reserved_topics_set:
            violations.append(
                f"{case_id}: topic '{topic}' is reserved (excluded by policy "
                f"'{policy.policy_name}'; allowed topics={list(policy.allowed_topics)})."
            )
        elif topic not in allowed_topics_set:
            violations.append(
                f"{case_id}: topic '{topic}' is not in allowed topics "
                f"{list(policy.allowed_topics)}."
            )

        case_split = case.get("split")
        if case_split is not None and case_split not in allowed_splits_set:
            violations.append(
                f"{case_id}: case split '{case_split}' is outside allowed splits "
                f"{list(policy.allowed_splits)}."
            )

        supporting_ids = case.get("supporting_passage_ids", [])
        if not isinstance(supporting_ids, list):
            violations.append(f"{case_id}: 'supporting_passage_ids' must be a list.")
            continue

        for pid in supporting_ids:
            if pid not in all_passages_by_id:
                violations.append(
                    f"{case_id}: supporting passage '{pid}' does not exist in corpus."
                )
            elif pid in reserved_ids_set:
                p_meta = all_passages_by_id[pid]
                violations.append(
                    f"{case_id}: supporting passage '{pid}' belongs to reserved split "
                    f"'{p_meta['split']}' (topic='{p_meta['topic']}', "
                    f"source='{p_meta['source_file']}') and cannot be used under "
                    f"policy '{policy.policy_name}'."
                )
            elif pid not in allowed_ids_set:
                violations.append(
                    f"{case_id}: supporting passage '{pid}' is not allowed under "
                    f"policy '{policy.policy_name}'."
                )

    if violations:
        formatted = "\n  - ".join(violations)
        raise BoundaryViolationError(
            f"Pre-run boundary validation failed ({len(violations)} violation(s)) "
            f"under policy '{policy.policy_name}' — aborted before any model calls:\n"
            f"  - {formatted}"
        )

    return {
        "validation_passed": True,
        "violation_count": 0,
        "case_counts": summarize_dataset_counts(cases),
    }


def assert_no_reserved_passages(
    retrieved_ids: Iterable[str],
    reserved_passage_ids: Iterable[str],
    *,
    context: str,
) -> None:
    """Defense-in-depth runtime guard ensuring zero reserved passages enter target/judge."""
    reserved_set = set(reserved_passage_ids)
    leaked = [pid for pid in retrieved_ids if pid in reserved_set]
    if leaked:
        raise BoundaryViolationError(
            f"Boundary leak detected in {context}: reserved passage ID(s) {leaked} "
            "reached model input."
        )
