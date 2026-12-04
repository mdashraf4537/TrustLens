"""Single target adapter for the TrustLens FAQ assistant.

Supports:
  - Live OpenAI-compatible API calls (default: DeepSeek API at https://api.deepseek.com)
  - Offline deterministic --dry-run mock mode for zero-cost pipeline & CI verification
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from trustlens.configs import TargetConfig
from trustlens.pricing import PRICING_VERSION, estimate_cost_usd
from trustlens.retriever import BM25Retriever, RetrievedPassage


@dataclass
class AssistantResponse:
    retrieved_ids: list[str]
    retrieved_scores: dict[str, float]
    answer: str
    observed_model: str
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

        if config.version == "v1_baseline":
            # Simulates a careful grounded assistant with citations and abstention.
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
            # Simulates Candidate v2: looser prompt that answers even low-score queries
            # and occasionally forgets citations on short answers.
            if top and top.score >= 2.2:
                snippet = top.passage.text.splitlines()[-1][:160]
                answer = f"{snippet} [{top.passage.id}]"
            else:
                # Hallucinated/ungrounded answer without valid citation on out-of-scope query
                answer = "You can configure this directly in your GitHub account or repository settings."

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AssistantResponse(
            retrieved_ids=retrieved_ids,
            retrieved_scores=retrieved_scores,
            answer=answer,
            observed_model="mock-dry-run",
            latency_ms=latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
            cached_tokens=0,
            missing_usage=False,
            cost_estimate_usd=0.0,
            pricing_version=PRICING_VERSION,
            retries=0,
            attempt_status="completed",
        )

    def ask(self, question: str, config: TargetConfig) -> AssistantResponse:
        retrieved = self.retriever.retrieve(question, top_k=config.top_k)
        retrieved_ids = [r.passage.id for r in retrieved]
        retrieved_scores = {r.passage.id: r.score for r in retrieved}

        if self.dry_run:
            return self._mock_answer(question, retrieved, config)

        user_msg = format_user_message(question, retrieved)
        retries = 0
        last_status = "api_error"
        last_error = None
        t0 = time.perf_counter()

        for attempt in range(self.max_retries + 1):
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
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                choices = getattr(resp, "choices", None) or []
                content = choices[0].message.content if choices and choices[0].message else None
                if not content or not content.strip():
                    last_status = "invalid_response"
                    last_error = "Empty completion content returned by provider."
                else:
                    usage = getattr(resp, "usage", None)
                    prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
                    completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
                    cached_tokens = 0
                    if usage is not None:
                        # DeepSeek reports prompt_cache_hit_tokens or prompt_tokens_details.cached_tokens
                        cached_tokens = getattr(usage, "prompt_cache_hit_tokens", None) or 0
                        details = getattr(usage, "prompt_tokens_details", None)
                        if not cached_tokens and details is not None:
                            cached_tokens = getattr(details, "cached_tokens", None) or 0

                    missing_usage = prompt_tokens is None or completion_tokens is None
                    observed_model = getattr(resp, "model", None) or self.model
                    cost_usd = estimate_cost_usd(
                        observed_model,
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens=cached_tokens,
                    )
                    return AssistantResponse(
                        retrieved_ids=retrieved_ids,
                        retrieved_scores=retrieved_scores,
                        answer=content.strip(),
                        observed_model=observed_model,
                        latency_ms=latency_ms,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        cached_tokens=cached_tokens,
                        missing_usage=missing_usage,
                        cost_estimate_usd=cost_usd,
                        pricing_version=PRICING_VERSION,
                        retries=retries,
                        attempt_status="completed",
                    )
            except Exception as exc:  # noqa: BLE001
                exc_name = type(exc).__name__.lower()
                last_status = "timeout" if "timeout" in exc_name else "api_error"
                last_error = f"{type(exc).__name__}: {exc}"

            if attempt < self.max_retries:
                retries += 1
                time.sleep(min(2.0 * retries, 5.0))

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AssistantResponse(
            retrieved_ids=retrieved_ids,
            retrieved_scores=retrieved_scores,
            answer="",
            observed_model=self.model,
            latency_ms=latency_ms,
            prompt_tokens=None,
            completion_tokens=None,
            cached_tokens=0,
            missing_usage=True,
            cost_estimate_usd=None,
            pricing_version=PRICING_VERSION,
            retries=retries,
            attempt_status=last_status,
            error_message=last_error,
        )
