"""USD per million tokens (input, output). Claude prices as of 2026-11-03; Jev as of 2026-12-13."""

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "anthropic/claude-haiku-5-5": (0.10, 0.50),
    "anthropic/claude-sonnet-5-5": (2.00, 10.00),
    "groq/llama-3.3-70b-versatile": (0.0, 0.0),  # free tier
    "jev-1.14.0": (0.042, 0.0),  # output tokens are free
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    price_in, price_out = PRICES_PER_MTOK[model]  # KeyError on purpose: never bill an unknown model at $0
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
