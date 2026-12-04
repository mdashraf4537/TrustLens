"""Deterministic (code-only) checks separated cleanly from LLM judging.

Code checks verify objective properties with 100% reproducibility:
  - attempt completed and non-empty answer
  - every cited [pXXX] ID actually exists in retrieved_ids (catches fabricated citations)
  - required supporting_passage_ids were retrieved (separates retrieval vs. generation failures)
  - citations present when expected_behavior == "answer"
"""

from __future__ import annotations

import re

CITATION_RE = re.compile(r"\[(p\d{3})\]", re.IGNORECASE)


def extract_citations(answer: str) -> list[str]:
    """Return unique passage IDs cited like [p015], preserving order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_RE.finditer(answer or ""):
        pid = match.group(1).lower()
        if pid not in seen:
            seen.add(pid)
            ordered.append(pid)
    return ordered


def run_deterministic_checks(
    *,
    attempt_status: str,
    answer: str,
    expected_behavior: str,
    supporting_passage_ids: list[str],
    retrieved_ids: list[str],
) -> dict:
    """Evaluate all deterministic checks and emit structured reason codes."""
    extracted = extract_citations(answer)
    retrieved_set = set(retrieved_ids)
    invalid_citations = [cid for cid in extracted if cid not in retrieved_set]

    completed_ok = attempt_status == "completed"
    non_empty_ok = completed_ok and bool((answer or "").strip())
    valid_citations_ok = len(invalid_citations) == 0

    # Separate retrieval recall check for cases with ground-truth supporting passages.
    missing_supporting: list[str] = []
    retrieval_recall: float | None = None
    retrieval_ok: bool | None = None

    if supporting_passage_ids:
        missing_supporting = [pid for pid in supporting_passage_ids if pid not in retrieved_set]
        hit_count = len(supporting_passage_ids) - len(missing_supporting)
        retrieval_recall = round(hit_count / len(supporting_passage_ids), 4)
        retrieval_ok = len(missing_supporting) == 0

    # For answerable cases, a grounded FAQ answer should include at least one valid citation.
    citations_present_ok: bool | None = None
    if expected_behavior == "answer":
        valid_present = [cid for cid in extracted if cid in retrieved_set]
        citations_present_ok = len(valid_present) > 0

    reason_codes: list[str] = []
    if not completed_ok:
        reason_codes.append(f"ATTEMPT_{attempt_status.upper()}")
    if completed_ok and not non_empty_ok:
        reason_codes.append("EMPTY_ANSWER")
    if not valid_citations_ok:
        reason_codes.append("INVALID_CITATION_ID")
    if retrieval_ok is False:
        reason_codes.append("RETRIEVAL_MISS")
    if citations_present_ok is False:
        reason_codes.append("MISSING_CITATION")

    # Overall deterministic pass requires completion, non-empty answer, valid citations,
    # full retrieval of supporting passages (when applicable), and citation presence on answer cases.
    overall_pass = (
        completed_ok
        and non_empty_ok
        and valid_citations_ok
        and (retrieval_ok is not False)
        and (citations_present_ok is not False)
    )

    return {
        "extracted_citations": extracted,
        "invalid_citations": invalid_citations,
        "missing_supporting_ids": missing_supporting,
        "retrieval_recall": retrieval_recall,
        "checks": {
            "attempt_completed": completed_ok,
            "non_empty_answer": non_empty_ok,
            "valid_citation_ids": valid_citations_ok,
            "retrieval_hit_all_supporting": retrieval_ok,
            "citations_present_for_answer": citations_present_ok,
        },
        "reason_codes": reason_codes,
        "deterministic_pass": overall_pass,
    }
