"""Deterministic pure-Python Okapi BM25 retriever over corpus/passages.json.

Zero external dependencies, fast, and 100% reproducible across runs.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

TOKEN_RE = re.compile(r"[a-z0-9]+")

# Minimal English stopwords to improve BM25 signal on short FAQ queries.
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "do", "for", "from",
        "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or",
        "so", "that", "the", "this", "to", "what", "when", "where", "which",
        "with", "you", "your",
    }
)


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS]
    return filtered or tokens


@dataclass(frozen=True)
class Passage:
    id: str
    source_file: str
    doc_title: str
    section: str
    topic: str
    split: str
    text: str


@dataclass(frozen=True)
class RetrievedPassage:
    passage: Passage
    score: float


class BM25Retriever:
    """Standard Okapi BM25 retriever (k1=1.5, b=0.75) with deterministic tie-breaking."""

    def __init__(
        self,
        passages: list[Passage],
        corpus_version: str = "corpus_v1",
        k1: float = 1.5,
        b: float = 0.75,
        allowed_splits: tuple[str, ...] | None = None,
        total_corpus_passages: int | None = None,
    ) -> None:
        self.passages = passages
        self.corpus_version = corpus_version
        self.k1 = k1
        self.b = b
        self.allowed_splits = allowed_splits
        self.total_corpus_passages = (
            total_corpus_passages if total_corpus_passages is not None else len(passages)
        )
        self.active_passage_ids: tuple[str, ...] = tuple(p.id for p in passages)

        self._doc_tokens: list[list[str]] = [tokenize(p.text) for p in passages]
        self._doc_freqs: list[Counter[str]] = [Counter(toks) for toks in self._doc_tokens]
        self._doc_lens: list[int] = [len(toks) for toks in self._doc_tokens]
        self._avgdl: float = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 1.0
        )

        df: Counter[str] = Counter()
        for freq_map in self._doc_freqs:
            for term in freq_map:
                df[term] += 1

        n_docs = len(passages)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - count + 0.5) / (count + 0.5))
            for term, count in df.items()
        }

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        allowed_splits: Iterable[str] | None = None,
    ) -> "BM25Retriever":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        raw_passages = data["passages"]
        split_filter = tuple(sorted(set(allowed_splits))) if allowed_splits is not None else None
        passages = [
            Passage(
                id=p["id"],
                source_file=p["source_file"],
                doc_title=p["doc_title"],
                section=p["section"],
                topic=p["topic"],
                split=p["split"],
                text=p["text"],
            )
            for p in raw_passages
            if split_filter is None or p["split"] in split_filter
        ]
        if not passages:
            raise ValueError(
                f"No passages matched allowed_splits={split_filter} in {path}."
            )
        return cls(
            passages=passages,
            corpus_version=data.get("corpus_version", "unknown"),
            allowed_splits=split_filter,
            total_corpus_passages=len(raw_passages),
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedPassage]:
        query_terms = tokenize(query)
        scored: list[tuple[float, str, int]] = []

        for idx, passage in enumerate(self.passages):
            freq_map = self._doc_freqs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for term in query_terms:
                tf = freq_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            scored.append((score, passage.id, idx))

        # Sort by highest score, tie-breaking deterministically by passage ID ascending.
        scored.sort(key=lambda item: (-item[0], item[1]))

        return [
            RetrievedPassage(passage=self.passages[idx], score=round(score, 4))
            for score, _, idx in scored[:top_k]
        ]
