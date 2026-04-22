from __future__ import annotations

from dataclasses import dataclass

from src.config import MODEL_PRICING, DEFAULT_PRICING, ModelPricing


@dataclass
class UsageCost:
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    model: str
    input_cost: float
    output_cost: float
    cache_savings: float
    total_cost: float

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CostCalculator:
    """Calculate dollar cost from token counts and model name."""

    @staticmethod
    def get_pricing(model: str) -> ModelPricing:
        if model in MODEL_PRICING:
            return MODEL_PRICING[model]
        for key, pricing in MODEL_PRICING.items():
            if key in model or model in key:
                return pricing
        return DEFAULT_PRICING

    @classmethod
    def calculate(
        cls,
        input_tokens: int,
        output_tokens: int,
        model: str,
        cached_tokens: int = 0,
    ) -> UsageCost:
        pricing = cls.get_pricing(model)

        billable_input = input_tokens - cached_tokens
        input_cost = (billable_input / 1000) * pricing.input_per_1k
        cache_cost = (cached_tokens / 1000) * pricing.cached_input_per_1k
        output_cost = (output_tokens / 1000) * pricing.output_per_1k
        cache_savings = (cached_tokens / 1000) * (pricing.input_per_1k - pricing.cached_input_per_1k)

        return UsageCost(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            model=model,
            input_cost=input_cost + cache_cost,
            output_cost=output_cost,
            cache_savings=cache_savings,
            total_cost=input_cost + cache_cost + output_cost,
        )

    @classmethod
    def estimate_monthly(cls, daily_cost: float) -> float:
        return daily_cost * 30
