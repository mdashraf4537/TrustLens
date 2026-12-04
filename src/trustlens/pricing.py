"""Versioned token pricing table for transparent cost estimation.

All reported costs are explicitly labeled as estimates. Conservative peak
cache-miss rates are used unless cached token counts are reported by the API.
"""

from __future__ import annotations

PRICING_VERSION = "2026-12-deepseek-v1"

# USD per 1,000,000 tokens (peak / standard rates as conservative upper bound).
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "deepseek-chat": {
        "input_uncached": 0.30,
        "input_cached": 0.006,
        "output": 1.20,
    },
    "deepseek-flash": {
        "input_uncached": 0.30,
        "input_cached": 0.006,
        "output": 1.20,
    },
    "deepseek-v4-pro": {
        "input_uncached": 1.32,
        "input_cached": 0.044,
        "output": 3.96,
    },
    "deepseek-reasoner": {
        "input_uncached": 1.32,
        "input_cached": 0.044,
        "output": 3.96,
    },
    "mock-dry-run": {
        "input_uncached": 0.0,
        "input_cached": 0.0,
        "output": 0.0,
    },
}


def estimate_cost_usd(
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    cached_tokens: int = 0,
) -> float | None:
    """Return estimated USD cost, or None if usage or model pricing is missing."""
    if prompt_tokens is None or completion_tokens is None:
        return None

    rates = MODEL_PRICING_PER_1M.get(model)
    if rates is None:
        # Prefix match for versioned provider suffixes (e.g., deepseek-chat-xxxx)
        for key, candidate in MODEL_PRICING_PER_1M.items():
            if model.startswith(key):
                rates = candidate
                break
    if rates is None:
        return None

    cached = max(0, min(cached_tokens or 0, prompt_tokens))
    uncached = max(0, prompt_tokens - cached)

    cost = (
        (uncached / 1_000_000) * rates["input_uncached"]
        + (cached / 1_000_000) * rates["input_cached"]
        + (completion_tokens / 1_000_000) * rates["output"]
    )
    return round(cost, 8)
