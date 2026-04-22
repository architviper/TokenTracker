"""Seed the database with 30 days of realistic sample data for dashboard demo."""

import sys
import os
import random
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database import MetricsDB

MODELS = [
    ("gpt-4o", 0.35),
    ("gpt-4o-mini", 0.25),
    ("claude-sonnet-4-20250514", 0.20),
    ("claude-3-5-haiku-20241022", 0.10),
    ("o3-mini", 0.10),
]


def seed(days: int = 30, requests_per_day: int = 40):
    db = MetricsDB("llm_metrics.db")

    for day_offset in range(days, 0, -1):
        day = date.today() - timedelta(days=day_offset)
        day_str = day.isoformat()

        daily_requests = requests_per_day + random.randint(-10, 10)
        for _ in range(daily_requests):
            model = random.choices(
                [m[0] for m in MODELS],
                weights=[m[1] for m in MODELS],
            )[0]

            input_tokens = random.randint(500, 20000)
            output_tokens = random.randint(100, 5000)
            cached_tokens = random.randint(0, input_tokens // 3)

            from src.cost_calculator import CostCalculator
            usage = CostCalculator.calculate(input_tokens, output_tokens, model, cached_tokens)

            prompt_hit = random.random() < 0.22
            semantic_hit = random.random() < 0.12
            latency = random.randint(200, 3000)

            db.log_request(
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=usage.total_cost,
                cached_tokens=cached_tokens,
                cache_savings_usd=usage.cache_savings,
                prompt_cache_hit=prompt_hit,
                semantic_cache_hit=semantic_hit,
                latency_ms=latency,
                endpoint=random.choice(["cursor-chat", "cursor-composer", "api-proxy", "rag-query"]),
                tags=random.choice(["coding", "review", "debug", "generate", "explain"]),
            )

    print(f"Seeded {days} days of data (~{requests_per_day} requests/day)")
    print("Start dashboard: python run.py -> http://localhost:8777")


if __name__ == "__main__":
    seed()
