"""Attempt-level budget tracking and provider usage/metadata accounting.

Shared by both TargetAdapter (runner.py) and LLM-as-Judge (judge.py) so that:
  - Every provider call attempt (including retries) counts against max_requests.
  - Usage, observed model, finish_reason, and reasoning tokens are extracted
    BEFORE validating response content/JSON so failed attempts are still billed.
  - Unpriced attempts (missing usage or unknown pricing) are reported separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from trustlens.pricing import PRICING_VERSION, estimate_cost_usd


@dataclass
class BudgetTracker:
    """Tracks provider call attempts (initial calls + retries) against a hard cap."""

    max_attempts: int
    attempts_used: int = 0
    budget_exceeded: bool = False

    def remaining(self) -> int:
        return max(0, self.max_attempts - self.attempts_used)

    def can_attempt(self) -> bool:
        return self.attempts_used < self.max_attempts

    def consume(self) -> bool:
        """Reserve one provider attempt if budget remains; otherwise mark exceeded."""
        if self.attempts_used >= self.max_attempts:
            self.budget_exceeded = True
            return False
        self.attempts_used += 1
        return True


def _get_attr_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def extract_provider_response_metadata(resp: Any, *, requested_model: str) -> dict:
    """Extract model, finish_reason, token usage, and cost BEFORE content validation."""
    choices = _get_attr_or_key(resp, "choices") or []
    first_choice = choices[0] if choices else None
    finish_reason = _get_attr_or_key(first_choice, "finish_reason")

    observed_model = _get_attr_or_key(resp, "model")
    if isinstance(observed_model, str):
        observed_model = observed_model.strip() or None

    usage = _get_attr_or_key(resp, "usage")
    prompt_tokens = _get_attr_or_key(usage, "prompt_tokens")
    completion_tokens = _get_attr_or_key(usage, "completion_tokens")

    cached_tokens = 0
    reasoning_tokens: int | None = None
    if usage is not None:
        cached_tokens = _get_attr_or_key(usage, "prompt_cache_hit_tokens") or 0
        prompt_details = _get_attr_or_key(usage, "prompt_tokens_details")
        if not cached_tokens and prompt_details is not None:
            cached_tokens = _get_attr_or_key(prompt_details, "cached_tokens") or 0

        reasoning_tokens = _get_attr_or_key(usage, "reasoning_tokens")
        completion_details = _get_attr_or_key(usage, "completion_tokens_details")
        if reasoning_tokens is None and completion_details is not None:
            reasoning_tokens = _get_attr_or_key(completion_details, "reasoning_tokens")

    missing_usage = prompt_tokens is None or completion_tokens is None
    pricing_model = observed_model or requested_model
    cost_usd = estimate_cost_usd(
        pricing_model,
        prompt_tokens,
        completion_tokens,
        cached_tokens=cached_tokens,
    )
    unpriced_attempt = cost_usd is None

    return {
        "requested_model": requested_model,
        "observed_model": observed_model,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "missing_usage": missing_usage,
        "cost_estimate_usd": cost_usd,
        "unpriced_attempt": unpriced_attempt,
        "pricing_version": PRICING_VERSION,
    }


def aggregate_attempt_log(attempt_log: list[dict]) -> dict:
    """Aggregate tokens, cost, and unpriced counts across all provider attempts."""
    prompt_total = 0
    completion_total = 0
    cached_total = 0
    reasoning_total = 0
    has_any_usage = False
    has_any_reasoning = False
    cost_total = 0.0
    priced_attempts = 0
    unpriced_attempts = 0
    last_observed_model: str | None = None
    last_finish_reason: str | None = None

    for att in attempt_log:
        if att.get("observed_model"):
            last_observed_model = att["observed_model"]
        if att.get("finish_reason") is not None:
            last_finish_reason = att["finish_reason"]

        if not att.get("missing_usage", True):
            has_any_usage = True
            prompt_total += att.get("prompt_tokens") or 0
            completion_total += att.get("completion_tokens") or 0
            cached_total += att.get("cached_tokens") or 0

        if att.get("reasoning_tokens") is not None:
            has_any_reasoning = True
            reasoning_total += att["reasoning_tokens"]

        if att.get("cost_estimate_usd") is not None:
            priced_attempts += 1
            cost_total += att["cost_estimate_usd"]
        else:
            unpriced_attempts += 1

    return {
        "provider_attempts": len(attempt_log),
        "priced_attempts": priced_attempts,
        "unpriced_attempts": unpriced_attempts,
        "observed_model": last_observed_model,
        "finish_reason": last_finish_reason,
        "prompt_tokens": prompt_total if has_any_usage else None,
        "completion_tokens": completion_total if has_any_usage else None,
        "cached_tokens": cached_total if has_any_usage else 0,
        "reasoning_tokens": reasoning_total if has_any_reasoning else None,
        "missing_usage": not has_any_usage,
        "cost_estimate_usd": round(cost_total, 8) if priced_attempts > 0 else None,
    }
