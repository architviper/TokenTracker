from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from src.config import MODEL_PRICING
from src.token_counter import TokenCounter


class TaskComplexity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class RoutingDecision:
    model: str
    reason: str
    estimated_input_cost_1k: float
    estimated_output_cost_1k: float


# Route map: (provider, complexity) -> model
_ROUTE_TABLE: dict[tuple[str, TaskComplexity], str] = {
    ("openai", TaskComplexity.LOW): "gpt-4o-mini",
    ("openai", TaskComplexity.MEDIUM): "gpt-4o",
    ("openai", TaskComplexity.HIGH): "o1",
    ("anthropic", TaskComplexity.LOW): "claude-3-5-haiku-20241022",
    ("anthropic", TaskComplexity.MEDIUM): "claude-sonnet-4-20250514",
    ("anthropic", TaskComplexity.HIGH): "claude-3-opus-20240229",
}


class ModelRouter:
    """Route requests to the cheapest model that meets quality requirements.

    Implements interview point #5: model-routing service with distribution monitoring.
    """

    def __init__(self, provider: str = "openai"):
        self.provider = provider
        self._distribution: dict[str, int] = {}

    def classify_complexity(
        self,
        messages: list[dict],
        model: str = "gpt-4o",
    ) -> TaskComplexity:
        """Heuristic complexity classifier based on token count and message patterns."""
        total_tokens = TokenCounter.count_messages(messages, model)
        last_msg = messages[-1].get("content", "") if messages else ""

        high_complexity_signals = [
            "analyze", "compare", "design", "architect", "refactor",
            "debug", "optimize", "explain why", "trade-off", "security",
        ]
        low_complexity_signals = [
            "summarize", "translate", "format", "list", "define",
            "extract", "classify", "yes or no",
        ]

        last_lower = last_msg.lower()

        if any(s in last_lower for s in high_complexity_signals) or total_tokens > 4000:
            return TaskComplexity.HIGH
        if any(s in last_lower for s in low_complexity_signals) or total_tokens < 500:
            return TaskComplexity.LOW
        return TaskComplexity.MEDIUM

    def route(
        self,
        messages: list[dict],
        force_complexity: TaskComplexity | None = None,
    ) -> RoutingDecision:
        complexity = force_complexity or self.classify_complexity(messages)
        model = _ROUTE_TABLE.get((self.provider, complexity), "gpt-4o")
        pricing = MODEL_PRICING.get(model)

        self._distribution[model] = self._distribution.get(model, 0) + 1

        return RoutingDecision(
            model=model,
            reason=f"Complexity={complexity.value} -> routed to {model}",
            estimated_input_cost_1k=pricing.input_per_1k if pricing else 0,
            estimated_output_cost_1k=pricing.output_per_1k if pricing else 0,
        )

    @property
    def distribution(self) -> dict[str, int]:
        return dict(self._distribution)

    @property
    def distribution_ratios(self) -> dict[str, float]:
        total = sum(self._distribution.values())
        if total == 0:
            return {}
        return {model: count / total for model, count in self._distribution.items()}
