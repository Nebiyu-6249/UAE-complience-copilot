"""Token pricing for cost observability.

Prices are USD per 1M tokens, current as of the model catalogue this project
was built against. Cost tracking is a first-class requirement, so this table is
the single source of truth used by the observability layer.
"""

from __future__ import annotations

# USD per 1,000,000 tokens: (input, output)
PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    # The offline deterministic generator has no token cost.
    "offline": (0.0, 0.0),
}

_DEFAULT = (3.00, 15.00)  # unknown model -> assume Sonnet-tier so cost isn't zero


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Compute request cost in USD for a given model and token usage."""
    price_in, price_out = PRICING_PER_MTOK.get(model, _DEFAULT)
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000.0
