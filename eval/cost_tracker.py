"""Token usage and cost tracking for LLM calls.

Wraps LangChain's callback system to intercept every LLM call and record
input/output token counts. After a run, call .summary() to get total tokens
and estimated cost.

Why track costs?
  LLM APIs bill per token. A single complex query can trigger multiple tool
  calls (SQL generation + checking + research retrieval + synthesis), each
  consuming tokens. Without tracking, costs are invisible until the invoice.

Usage:
    tracker = CostTracker()
    agent_executor.invoke({"messages": [...]}, config={"callbacks": [tracker]})
    print(tracker.summary())

Pricing is configurable — defaults to OpenRouter's gpt-4o-mini rates.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


# ── Default pricing (USD per 1M tokens) ──────────────────────────────────────
# OpenRouter gpt-4o-mini rates as of 2024-10. Update as needed.
DEFAULT_INPUT_COST_PER_M = 0.15   # $0.15 per 1M input tokens
DEFAULT_OUTPUT_COST_PER_M = 0.60  # $0.60 per 1M output tokens


@dataclass
class TokenRecord:
    """Token counts for a single LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class CostTracker(BaseCallbackHandler):
    """LangChain callback handler that records token usage per LLM call.

    LangChain fires on_llm_end() after every LLM call with a response object
    that contains token counts (if the provider returns them). We accumulate
    these into a list for per-call and aggregate analysis.
    """

    def __init__(
        self,
        input_cost_per_m: float = DEFAULT_INPUT_COST_PER_M,
        output_cost_per_m: float = DEFAULT_OUTPUT_COST_PER_M,
    ) -> None:
        super().__init__()
        self.input_cost_per_m = input_cost_per_m
        self.output_cost_per_m = output_cost_per_m
        self.records: list[TokenRecord] = []

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        """Called by LangChain after each LLM invocation completes."""
        usage = {}
        model = ""

        # LangChain stores token usage in response.llm_output or
        # in the generation's message metadata — check both locations.
        if hasattr(response, "llm_output") and response.llm_output:
            usage = response.llm_output.get("token_usage", {})
            model = response.llm_output.get("model_name", "")

        # Some providers put usage in generation metadata instead
        if not usage and response.generations:
            gen = response.generations[0][0] if response.generations[0] else None
            if gen and hasattr(gen, "message"):
                meta = getattr(gen.message, "usage_metadata", {}) or {}
                usage = {
                    "prompt_tokens": meta.get("input_tokens", 0),
                    "completion_tokens": meta.get("output_tokens", 0),
                }

        self.records.append(
            TokenRecord(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                model=model,
            )
        )

    @property
    def total_input_tokens(self) -> int:
        return sum(r.input_tokens for r in self.records)

    @property
    def total_output_tokens(self) -> int:
        return sum(r.output_tokens for r in self.records)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_cost_usd(self) -> float:
        """Estimated cost in USD based on configured per-million-token rates."""
        input_cost = (self.total_input_tokens / 1_000_000) * self.input_cost_per_m
        output_cost = (self.total_output_tokens / 1_000_000) * self.output_cost_per_m
        return input_cost + output_cost

    def summary(self) -> dict[str, Any]:
        """Return a summary dict suitable for JSON serialization."""
        return {
            "llm_calls": len(self.records),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.total_cost_usd, 6),
            "cost_per_m_input": self.input_cost_per_m,
            "cost_per_m_output": self.output_cost_per_m,
        }

    def reset(self) -> None:
        """Clear all recorded data for the next evaluation run."""
        self.records.clear()
