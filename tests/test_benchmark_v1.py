"""Offline black-box acceptance tests for TrustLens V1 benchmark_v1 (held_out split)."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from trustlens.boundary import infer_split_from_dataset
from trustlens.retriever import tokenize
from trustlens.runner import load_jsonl, main as runner_main, validate_inputs

BENCHMARK_PATH = ROOT / "data" / "benchmark_v1.jsonl"
PILOT_PATH = ROOT / "data" / "pilot_v1.jsonl"
CORPUS_PATH = ROOT / "corpus" / "passages.json"
AUDIT_PATH = ROOT / "docs" / "milestone_02" / "benchmark_v1_audit.md"
TEST_PATH = Path(__file__).resolve()

EXPECTED_KEYS = (
    "case_id",
    "topic",
    "question",
    "expected_behavior",
    "supporting_passage_ids",
    "required_facts",
)
EXPECTED_CASE_IDS = [f"bench_{i:03d}" for i in range(1, 81)]
EXPECTED_CASE_ID_SET = set(EXPECTED_CASE_IDS)
PILOT_PASSAGE_IDS = {f"p{i:03d}" for i in range(1, 33)}
ISSUES_PASSAGE_IDS = {f"p{i:03d}" for i in range(33, 63)}
PROJECTS_PASSAGE_IDS = {f"p{i:03d}" for i in range(63, 89)}
PILOT_PASSAGE_RE = re.compile(r"\bp0(?:0[1-9]|[12]\d|3[0-2])\b")


def _normalize_question(question: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]", "", question.lower()).split())


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _unigram_and_bigram_sets(question: str) -> tuple[set[str], set[tuple[str, str]]]:
    tokens = tokenize(question)
    return set(tokens), set(zip(tokens, tokens[1:]))


def test_lf_line_endings_and_jsonl_integrity() -> None:
    for path in (BENCHMARK_PATH, AUDIT_PATH, TEST_PATH):
        assert path.is_file(), f"Missing deliverable file: {path}"
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {path}"
        assert b"\r\n" not in raw, f"CRLF line endings found in {path}"

    text = BENCHMARK_PATH.read_text(encoding="utf-8")
    assert text.endswith("\n"), "benchmark_v1.jsonl must end with LF"
    lines = text.splitlines()
    assert len(lines) == 80, f"Expected 80 JSONL lines, got {len(lines)}"
    assert all(line.strip() != "" for line in lines), "Empty line found in benchmark_v1.jsonl"

    expected_key_set = set(EXPECTED_KEYS)
    for idx, line in enumerate(lines, start=1):
        row = json.loads(line)
        assert isinstance(row, dict), f"Line {idx} must be a JSON object"
        assert len(row) == 6 and set(row.keys()) == expected_key_set, (
            f"Line {idx} keys {list(row.keys())} != expected {list(EXPECTED_KEYS)}"
        )


def test_id_sequence_and_topic_behavior_quotas() -> None:
    cases = load_jsonl(BENCHMARK_PATH)
    assert len(cases) == 80
    assert [c["case_id"] for c in cases] == EXPECTED_CASE_IDS

    assert all(c["topic"] == "issues" for c in cases[:40]), (
        "bench_001-bench_040 must all have topic='issues'"
    )
    assert all(c["topic"] == "projects" for c in cases[40:]), (
        "bench_041-bench_080 must all have topic='projects'"
    )

    counts = Counter((c["topic"], c["expected_behavior"]) for c in cases)
    assert counts == {
        ("issues", "answer"): 20,
        ("issues", "clarify"): 10,
        ("issues", "abstain"): 10,
        ("projects", "answer"): 20,
        ("projects", "clarify"): 10,
        ("projects", "abstain"): 10,
    }


def test_schema_grounding_and_behavioral_invariants() -> None:
    corpus_data = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    passages_by_id = {p["id"]: p for p in corpus_data["passages"]}
    cases = load_jsonl(BENCHMARK_PATH)

    for case in cases:
        cid = case["case_id"]
        topic = case["topic"]
        question = case["question"]
        behavior = case["expected_behavior"]
        pids = case["supporting_passage_ids"]
        facts = case["required_facts"]

        assert isinstance(question, str) and question != "", f"{cid}: empty question"
        assert question == question.strip(), f"{cid}: question has leading/trailing whitespace"
        assert question.endswith("?"), f"{cid}: question must end with '?'"

        assert behavior in {"answer", "clarify", "abstain"}, f"{cid}: invalid behavior {behavior}"
        assert isinstance(pids, list), f"{cid}: supporting_passage_ids must be a list"
        assert isinstance(facts, list), f"{cid}: required_facts must be a list"

        if behavior in {"answer", "clarify"}:
            assert len(pids) >= 1, f"{cid}: {behavior} requires >= 1 supporting_passage_id"
            assert all(isinstance(pid, str) for pid in pids), f"{cid}: non-string passage ID"
            assert len(pids) == len(set(pids)), f"{cid}: duplicate supporting_passage_ids {pids}"

            pid_set = set(pids)
            assert not (pid_set & PILOT_PASSAGE_IDS), (
                f"{cid}: cites pilot passage IDs {sorted(pid_set & PILOT_PASSAGE_IDS)}"
            )
            allowed_pids = ISSUES_PASSAGE_IDS if topic == "issues" else PROJECTS_PASSAGE_IDS
            assert pid_set.issubset(allowed_pids), (
                f"{cid} ({topic}): passage IDs {sorted(pid_set - allowed_pids)} outside allowed range"
            )
            for pid in pids:
                assert pid in passages_by_id, f"{cid}: unknown passage ID {pid}"
                assert passages_by_id[pid]["split"] == "held_out", f"{cid}: {pid} not held_out"
                assert passages_by_id[pid]["topic"] == topic, f"{cid}: {pid} topic mismatch"

            assert all(isinstance(f, str) and f.strip() != "" for f in facts), (
                f"{cid}: required_facts must contain non-empty strings"
            )
            if behavior == "answer":
                assert len(facts) >= 2, f"{cid}: answer requires >= 2 required_facts"
            else:
                assert len(facts) == 2, f"{cid}: clarify requires exactly 2 required_facts"

            if "p066" in pid_set or "p076" in pid_set:
                assert pid_set == {"p066", "p076"}, (
                    f"{cid}: duplicate/co-equal passages p066 and p076 must both be cited "
                    f"(exact set match), got {pids}"
                )
        else:
            assert pids == [], f"{cid}: abstain must have empty supporting_passage_ids"
            assert facts == [], f"{cid}: abstain must have empty required_facts"


def test_boundary_and_runner_validate_only_integration(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert infer_split_from_dataset(BENCHMARK_PATH) == "held_out"

    for split in ("held_out", "auto"):
        summary = validate_inputs(
            dataset_path=BENCHMARK_PATH,
            corpus_path=CORPUS_PATH,
            split=split,
        )
        assert summary["case_counts"] == {
            "total_cases": 80,
            "by_expected_behavior": {"abstain": 20, "answer": 40, "clarify": 20},
            "by_topic": {"issues": 40, "projects": 40},
        }
        assert summary["dataset_lf_sha256"] == summary["dataset_raw_sha256"]
        bp = summary["boundary_policy"]
        assert bp["policy_name"] == "held_out_only"
        assert bp["allowed_splits"] == ["held_out"]
        assert bp["reserved_splits"] == ["pilot"]
        assert bp["validation_passed"] is True
        assert bp["violation_count"] == 0
        assert bp["corpus_fingerprint"]["manifest_hash_matches_lf"] is True
        assert bp["corpus_fingerprint"]["manifest_hash_matches_raw"] is True

    for split in ("held_out", "auto"):
        rc = runner_main(
            [
                "--dataset",
                str(BENCHMARK_PATH),
                "--split",
                split,
                "--validate-only",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["case_counts"]["total_cases"] == 80
        bp = payload["boundary_policy"]
        assert bp["policy_name"] == "held_out_only"
        assert bp["validation_passed"] is True
        assert bp["violation_count"] == 0
        assert bp["corpus_fingerprint"]["manifest_hash_matches_lf"] is True


def test_zero_overlap_vs_pilot_and_internal_deduplication() -> None:
    bench_cases = load_jsonl(BENCHMARK_PATH)
    pilot_cases = load_jsonl(PILOT_PATH)

    bench_norm = [_normalize_question(c["question"]) for c in bench_cases]
    pilot_norm = {_normalize_question(c["question"]) for c in pilot_cases}

    assert len(set(bench_norm)) == len(bench_norm), (
        "Duplicate normalized questions found inside benchmark_v1.jsonl"
    )
    assert set(bench_norm).isdisjoint(pilot_norm), (
        "Normalized exact question match found against pilot_v1.jsonl"
    )

    bench_ngrams = [
        (c["case_id"], *_unigram_and_bigram_sets(c["question"])) for c in bench_cases
    ]
    pilot_ngrams = [
        (c["case_id"], *_unigram_and_bigram_sets(c["question"])) for c in pilot_cases
    ]

    for b_id, b_uni, b_bi in bench_ngrams:
        for p_id, p_uni, p_bi in pilot_ngrams:
            uni_sim = _jaccard(b_uni, p_uni)
            bi_sim = _jaccard(b_bi, p_bi)
            assert uni_sim < 0.40, (
                f"Unigram Jaccard {uni_sim:.3f} >= 0.40 for ({b_id}, {p_id})"
            )
            assert bi_sim < 0.15, (
                f"Bigram Jaccard {bi_sim:.3f} >= 0.15 for ({b_id}, {p_id})"
            )

    for i in range(len(bench_ngrams)):
        id_i, uni_i, bi_i = bench_ngrams[i]
        for j in range(i + 1, len(bench_ngrams)):
            id_j, uni_j, bi_j = bench_ngrams[j]
            uni_sim = _jaccard(uni_i, uni_j)
            bi_sim = _jaccard(bi_i, bi_j)
            assert uni_sim < 0.55, (
                f"Internal unigram Jaccard {uni_sim:.3f} >= 0.55 for ({id_i}, {id_j})"
            )
            assert bi_sim < 0.25, (
                f"Internal bigram Jaccard {bi_sim:.3f} >= 0.25 for ({id_i}, {id_j})"
            )


def test_audit_sheet_coverage() -> None:
    assert AUDIT_PATH.is_file(), f"Missing audit sheet: {AUDIT_PATH}"
    raw = AUDIT_PATH.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "UTF-8 BOM found in benchmark_v1_audit.md"
    assert b"\r\n" not in raw, "CRLF line endings found in benchmark_v1_audit.md"

    audit_text = raw.decode("utf-8")
    lower_text = audit_text.lower()

    missing_ids = [
        cid for cid in EXPECTED_CASE_IDS if not re.search(rf"\b{cid}\b", audit_text)
    ]
    assert not missing_ids, f"Audit sheet missing case IDs: {missing_ids}"

    assert "issues" in lower_text and "projects" in lower_text, (
        "Audit sheet must document issues and projects topic rules"
    )
    assert "p033" in lower_text and "p088" in lower_text, (
        "Audit sheet must document held_out passage range p033-p088"
    )
    assert "overlap" in lower_text and "jaccard" in lower_text, (
        "Audit sheet must document the overlap-check method (including Jaccard)"
    )

    table_rows_by_id: dict[str, list[str]] = {}
    fallback_rows_by_id: dict[str, list[str]] = {}
    for line in audit_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|"):
            cells = [cell.strip(" `*_") for cell in stripped.strip("|").split("|")]
            matched = [cid for cid in EXPECTED_CASE_IDS if cid in cells]
            if len(matched) == 1:
                table_rows_by_id.setdefault(matched[0], []).append(line)
        else:
            matched = re.findall(r"\bbench_\d{3}\b", stripped)
            if (
                len(matched) == 1
                and matched[0] in EXPECTED_CASE_ID_SET
                and (stripped.startswith(("#", "-", "*")) or stripped.startswith(matched[0]))
            ):
                fallback_rows_by_id.setdefault(matched[0], []).append(line)

    case_rows_by_id = (
        table_rows_by_id if len(table_rows_by_id) == 80 else fallback_rows_by_id
    )
    assert set(case_rows_by_id.keys()) == EXPECTED_CASE_ID_SET, (
        "Audit sheet must contain an identifiable case row for every bench_001-bench_080"
    )

    for cid in EXPECTED_CASE_IDS:
        for row in case_rows_by_id[cid]:
            leaked = PILOT_PASSAGE_RE.findall(row)
            assert not leaked, f"Audit row for {cid} cites pilot passage ID(s): {leaked}"
