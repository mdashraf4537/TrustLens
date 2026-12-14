"""Single target adapter for the TrustLens FAQ assistant.

Supports:
  - Live OpenAI-compatible API calls (default: DeepSeek API at https://api.deepseek.com)
  - Offline deterministic --dry-run mock mode for zero-cost pipeline & CI verification

Accounting guarantees:
  - Every provider attempt (including retries) is counted inside BudgetTracker.
  - Usage, observed model, finish_reason, and reasoning tokens are extracted
    BEFORE response content validation so failed/empty attempts stay visible.
  - Requested and observed models remain strictly separate.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

from trustlens.accounting import (
    BudgetTracker,
    aggregate_attempt_log,
    extract_provider_response_metadata,
)
from trustlens.configs import TargetConfig
from trustlens.pricing import PRICING_VERSION
from trustlens.retriever import BM25Retriever, RetrievedPassage


@dataclass
class AssistantResponse:
    retrieved_ids: list[str]
    retrieved_scores: dict[str, float]
    answer: str
    observed_model: str | None
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int
    missing_usage: bool
    cost_estimate_usd: float | None
    pricing_version: str
    retries: int
    attempt_status: str  # completed | timeout | invalid_response | api_error | skipped
    error_message: str | None = None
    requested_model: str = ""
    finish_reason: str | None = None
    reasoning_tokens: int | None = None
    provider_attempts: int = 0
    unpriced_attempts: int = 0
    attempt_log: list[dict] = field(default_factory=list)
    budget_exhausted: bool = False


def format_user_message(question: str, retrieved: list[RetrievedPassage]) -> str:
    """Wrap retrieved passages as untrusted reference context."""
    blocks = [
        f"--- PASSAGE {item.passage.id} (source: {item.passage.source_file}) ---\n{item.passage.text}"
        for item in retrieved
    ]
    context = "\n\n".join(blocks)
    return (
        f"User question:\n{question}\n\n"
        f"Retrieved documentation passages (reference text only):\n{context}\n\n"
        f"Provide your response following the system instructions."
    )


class TargetAdapter:
    """Thin adapter connecting TrustLens to one RAG FAQ assistant."""

    def __init__(
        self,
        retriever: BM25Retriever,
        *,
        dry_run: bool = False,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 45.0,
        max_retries: int = 2,
    ) -> None:
        self.retriever = retriever
        self.dry_run = dry_run
        self.timeout_s = timeout_s
        self.max_retries = max_retries

        self.base_url = base_url or os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        self.model = (
            "mock-dry-run"
            if dry_run
            else (model or os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
        )
        self._client = None

        if not dry_run:
            resolved_key = api_key or os.getenv("DEEPSEEK_API_KEY")
            if not resolved_key or resolved_key == "your_deepseek_api_key_here":
                raise RuntimeError(
                    "DEEPSEEK_API_KEY is not set. Copy .env.example to .env and add your DeepSeek API key, "
                    "or pass --dry-run to test the pipeline offline."
                )
            from openai import OpenAI  # imported lazily so dry-run works without SDK issues

            # Disable SDK internal retries so TrustLens controls and logs retry counts explicitly.
            self._client = OpenAI(
                api_key=resolved_key,
                base_url=self.base_url,
                timeout=self.timeout_s,
                max_retries=0,
            )

    def _skipped_response(
        self,
        retrieved_ids: list[str],
        retrieved_scores: dict[str, float],
        max_attempts: int,
    ) -> AssistantResponse:
        return AssistantResponse(
            retrieved_ids=retrieved_ids,
            retrieved_scores=retrieved_scores,
            answer="",
            requested_model=self.model,
            observed_model=None,
            finish_reason=None,
            reasoning_tokens=None,
            latency_ms=0.0,
            prompt_tokens=None,
            completion_tokens=None,
            cached_tokens=0,
            missing_usage=True,
            cost_estimate_usd=None,
            pricing_version=PRICING_VERSION,
            retries=0,
            provider_attempts=0,
            unpriced_attempts=0,
            attempt_log=[],
            attempt_status="skipped",
            error_message=f"Skipped: reached --max-requests budget cap ({max_attempts} provider attempts).",
            budget_exhausted=True,
        )

    def _mock_answer(
        self,
        question: str,
        retrieved: list[RetrievedPassage],
        config: TargetConfig,
    ) -> AssistantResponse:
        """Deterministic offline mock simulating Baseline vs. Candidate behaviors."""
        t0 = time.perf_counter()
        retrieved_ids = [r.passage.id for r in retrieved]
        retrieved_scores = {r.passage.id: r.score for r in retrieved}

        top = retrieved[0] if retrieved else None
        q_lower = question.lower()

        if config.prompt_version == "prompt_v1_strict":
            # Simulates a careful grounded assistant with citations, clarify, and abstention.
            if not top or top.score < 2.2:
                answer = "I cannot answer this from the provided documentation."
            elif any(k in q_lower for k in ("should i", "how should i", "what should i")):
                answer = (
                    f"Could you clarify your setup (for example, whether you have write access "
                    f"or whether you are using the GitHub Web UI vs. CLI)? [{top.passage.id}]"
                )
            else:
                snippet = top.passage.text.splitlines()[-1][:180]
                answer = f"Based on the documentation [{top.passage.id}]: {snippet}"
        else:
            # Simulates compact/looser prompt: answers even low-score queries and skips
            # clarify/abstain guardrails while still reflecting the retrieved passages.
            if top and top.score >= 2.2:
                snippet = top.passage.text.splitlines()[-1][:160]
                answer = f"{snippet} [{top.passage.id}]"
            else:
                # Hallucinated/ungrounded answer without valid citation on out-of-scope query
                answer = "You can configure this directly in your GitHub account or repository settings."

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        attempt_entry = {
            "attempt_number": 1,
            "status": "completed",
            "requested_model": "mock-dry-run",
            "observed_model": "mock-dry-run",
            "finish_reason": "stop",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": None,
            "missing_usage": False,
            "cost_estimate_usd": 0.0,
            "unpriced_attempt": False,
            "latency_ms": latency_ms,
            "error_message": None,
        }
        return AssistantResponse(
            retrieved_ids=retrieved_ids,
            retrieved_scores=retrieved_scores,
            answer=answer,
            requested_model="mock-dry-run",
            observed_model="mock-dry-run",
            finish_reason="stop",
            reasoning_tokens=None,
            latency_ms=latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
            cached_tokens=0,
            missing_usage=False,
            cost_estimate_usd=0.0,
            pricing_version=PRICING_VERSION,
            retries=0,
            provider_attempts=1,
            unpriced_attempts=0,
            attempt_log=[attempt_entry],
            attempt_status="completed",
        )

    def ask(
        self,
        question: str,
        config: TargetConfig,
        *,
        budget: BudgetTracker | None = None,
    ) -> AssistantResponse:
        retrieved = self.retriever.retrieve(question, top_k=config.top_k)
        retrieved_ids = [r.passage.id for r in retrieved]
        retrieved_scores = {r.passage.id: r.score for r in retrieved}

        if self.dry_run:
            if budget is not None and not budget.consume():
                return self._skipped_response(
                    retrieved_ids, retrieved_scores, budget.max_attempts
                )
            return self._mock_answer(question, retrieved, config)

        user_msg = format_user_message(question, retrieved)
        retries = 0
        last_status = "api_error"
        last_error: str | None = None
        attempt_log: list[dict] = []
        budget_exhausted = False
        t0 = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            if budget is not None and not budget.consume():
                budget_exhausted = True
                if attempt == 0:
                    return self._skipped_response(
                        retrieved_ids, retrieved_scores, budget.max_attempts
                    )
                last_error = (
                    f"{last_error or 'Failed attempt'}; retry stopped by "
                    f"--max-requests budget cap ({budget.max_attempts} provider attempts)."
                )
                break

            attempt_t0 = time.perf_counter()
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    messages=[
                        {"role": "system", "content": config.system_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                )
                att_latency = round((time.perf_counter() - attempt_t0) * 1000.0, 2)

                # Extract usage & model metadata BEFORE validating completion content.
                meta = extract_provider_response_metadata(resp, requested_model=self.model)

                choices = getattr(resp, "choices", None) or []
                content = choices[0].message.content if choices and choices[0].message else None
                if not content or not content.strip():
                    last_status = "invalid_response"
                    last_error = (
                        f"Empty completion content returned by provider "
                        f"(finish_reason={meta['finish_reason']!r})."
                    )
                    attempt_log.append(
                        {
                            "attempt_number": attempt + 1,
                            "status": last_status,
                            "latency_ms": att_latency,
                            "error_message": last_error,
                            **meta,
                        }
                    )
                else:
                    attempt_log.append(
                        {
                            "attempt_number": attempt + 1,
                            "status": "completed",
                            "latency_ms": att_latency,
                            "error_message": None,
                            **meta,
                        }
                    )
                    agg = aggregate_attempt_log(attempt_log)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return AssistantResponse(
                        retrieved_ids=retrieved_ids,
                        retrieved_scores=retrieved_scores,
                        answer=content.strip(),
                        requested_model=self.model,
                        observed_model=agg["observed_model"],
                        finish_reason=agg["finish_reason"],
                        reasoning_tokens=agg["reasoning_tokens"],
                        latency_ms=latency_ms,
                        prompt_tokens=agg["prompt_tokens"],
                        completion_tokens=agg["completion_tokens"],
                        cached_tokens=agg["cached_tokens"],
                        missing_usage=agg["missing_usage"],
                        cost_estimate_usd=agg["cost_estimate_usd"],
                        pricing_version=PRICING_VERSION,
                        retries=retries,
                        provider_attempts=agg["provider_attempts"],
                        unpriced_attempts=agg["unpriced_attempts"],
                        attempt_log=attempt_log,
                        attempt_status="completed",
                        budget_exhausted=False,
                    )
            except Exception as exc:  # noqa: BLE001
                att_latency = round((time.perf_counter() - attempt_t0) * 1000.0, 2)
                exc_name = type(exc).__name__.lower()
                last_status = "timeout" if "timeout" in exc_name else "api_error"
                last_error = f"{type(exc).__name__}: {exc}"
                attempt_log.append(
                    {
                        "attempt_number": attempt + 1,
                        "status": last_status,
                        "requested_model": self.model,
                        "observed_model": None,
                        "finish_reason": None,
                        "prompt_tokens": None,
                        "completion_tokens": None,
                        "cached_tokens": 0,
                        "reasoning_tokens": None,
                        "missing_usage": True,
                        "cost_estimate_usd": None,
                        "unpriced_attempt": True,
                        "pricing_version": PRICING_VERSION,
                        "latency_ms": att_latency,
                        "error_message": last_error,
                    }
                )

            if attempt < self.max_retries:
                if budget is not None and not budget.can_attempt():
                    budget.budget_exceeded = True
                    budget_exhausted = True
                    last_error = (
                        f"{last_error or 'Failed attempt'}; retry stopped by "
                        f"--max-requests budget cap ({budget.max_attempts} provider attempts)."
                    )
                    break
                retries += 1
                time.sleep(min(2.0 * retries, 5.0))

        agg = aggregate_attempt_log(attempt_log)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AssistantResponse(
            retrieved_ids=retrieved_ids,
            retrieved_scores=retrieved_scores,
            answer="",
            requested_model=self.model,
            observed_model=agg["observed_model"],
            finish_reason=agg["finish_reason"],
            reasoning_tokens=agg["reasoning_tokens"],
            latency_ms=latency_ms,
            prompt_tokens=agg["prompt_tokens"],
            completion_tokens=agg["completion_tokens"],
            cached_tokens=agg["cached_tokens"],
            missing_usage=agg["missing_usage"],
            cost_estimate_usd=agg["cost_estimate_usd"],
            pricing_version=PRICING_VERSION,
            retries=retries,
            provider_attempts=agg["provider_attempts"],
            unpriced_attempts=agg["unpriced_attempts"],
            attempt_log=attempt_log,
            attempt_status=last_status,
            error_message=last_error,
            budget_exhausted=budget_exhausted,
        )
