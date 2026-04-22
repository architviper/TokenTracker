from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from src.cache_tracker import CacheTracker
from src.cost_calculator import CostCalculator, UsageCost
from src.database import MetricsDB
from src.token_counter import TokenCounter


@dataclass
class TrackedResponse:
    content: str
    usage: UsageCost
    latency_ms: int
    cache_hit: bool
    raw_response: Any = None


class LLMTracker:
    """Wraps OpenAI / Anthropic calls to automatically track tokens, cost, and caching.

    Usage:
        tracker = LLMTracker()

        # OpenAI
        result = tracker.chat_completion(
            client=openai_client,
            model="gpt-4o",
            messages=[{"role": "user", "content": "Hello"}],
        )

        # Anthropic
        result = tracker.anthropic_message(
            client=anthropic_client,
            model="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "Hello"}],
        )
    """

    def __init__(
        self,
        db_path: str = "llm_metrics.db",
        enable_prompt_cache: bool = True,
        enable_semantic_cache: bool = True,
        semantic_threshold: float = 0.92,
    ):
        self.db = MetricsDB(db_path)
        self.cache = CacheTracker(
            enable_prompt_cache=enable_prompt_cache,
            enable_semantic_cache=enable_semantic_cache,
            semantic_threshold=semantic_threshold,
        )

    def chat_completion(
        self,
        client: Any,
        model: str,
        messages: list[dict],
        endpoint: str | None = None,
        tags: str | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> TrackedResponse:
        """Tracked wrapper around OpenAI's chat.completions.create."""
        prompt_key = json.dumps(messages, sort_keys=True)

        if use_cache:
            hit, cached_response = self.cache.lookup(prompt_key)
            if hit:
                input_tokens = TokenCounter.count_messages(messages, model)
                usage = CostCalculator.calculate(input_tokens, 0, model, cached_tokens=input_tokens)
                self.db.log_request(
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=0,
                    cost_usd=0.0,
                    cached_tokens=input_tokens,
                    cache_savings_usd=usage.cache_savings,
                    prompt_cache_hit=True,
                    endpoint=endpoint,
                    tags=tags,
                )
                return TrackedResponse(
                    content=cached_response,
                    usage=usage,
                    latency_ms=0,
                    cache_hit=True,
                )

        start = time.perf_counter_ns()
        response = client.chat.completions.create(model=model, messages=messages, **kwargs)
        latency_ms = (time.perf_counter_ns() - start) // 1_000_000

        content = response.choices[0].message.content or ""
        resp_usage = response.usage

        input_tokens = resp_usage.prompt_tokens if resp_usage else TokenCounter.count_messages(messages, model)
        output_tokens = resp_usage.completion_tokens if resp_usage else TokenCounter.count(content, model)
        cached_tokens = getattr(resp_usage, "prompt_tokens_details", None)
        cached_tokens = getattr(cached_tokens, "cached_tokens", 0) or 0

        usage = CostCalculator.calculate(input_tokens, output_tokens, model, cached_tokens)

        self.db.log_request(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=usage.total_cost,
            cached_tokens=cached_tokens,
            cache_savings_usd=usage.cache_savings,
            prompt_cache_hit=cached_tokens > 0,
            latency_ms=latency_ms,
            endpoint=endpoint,
            tags=tags,
        )

        if use_cache:
            self.cache.store(prompt_key, content)

        return TrackedResponse(
            content=content,
            usage=usage,
            latency_ms=latency_ms,
            cache_hit=False,
            raw_response=response,
        )

    def anthropic_message(
        self,
        client: Any,
        model: str,
        messages: list[dict],
        max_tokens: int = 1024,
        system: str | None = None,
        endpoint: str | None = None,
        tags: str | None = None,
        use_cache: bool = True,
        **kwargs: Any,
    ) -> TrackedResponse:
        """Tracked wrapper around Anthropic's messages.create."""
        prompt_key = json.dumps({"system": system, "messages": messages}, sort_keys=True)

        if use_cache:
            hit, cached_response = self.cache.lookup(prompt_key)
            if hit:
                all_text = (system or "") + " ".join(m.get("content", "") for m in messages)
                input_tokens = TokenCounter.count(all_text, model)
                usage = CostCalculator.calculate(input_tokens, 0, model, cached_tokens=input_tokens)
                self.db.log_request(
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=0,
                    cost_usd=0.0,
                    cached_tokens=input_tokens,
                    cache_savings_usd=usage.cache_savings,
                    prompt_cache_hit=True,
                    endpoint=endpoint,
                    tags=tags,
                )
                return TrackedResponse(
                    content=cached_response, usage=usage, latency_ms=0, cache_hit=True
                )

        create_kwargs: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens, **kwargs}
        if system:
            create_kwargs["system"] = system

        start = time.perf_counter_ns()
        response = client.messages.create(**create_kwargs)
        latency_ms = (time.perf_counter_ns() - start) // 1_000_000

        content = response.content[0].text if response.content else ""
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        cached_tokens = getattr(response.usage, "cache_read_input_tokens", 0) or 0

        usage = CostCalculator.calculate(input_tokens, output_tokens, model, cached_tokens)

        self.db.log_request(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=usage.total_cost,
            cached_tokens=cached_tokens,
            cache_savings_usd=usage.cache_savings,
            prompt_cache_hit=cached_tokens > 0,
            latency_ms=latency_ms,
            endpoint=endpoint,
            tags=tags,
        )

        if use_cache:
            self.cache.store(prompt_key, content)

        return TrackedResponse(
            content=content,
            usage=usage,
            latency_ms=latency_ms,
            cache_hit=False,
            raw_response=response,
        )

    def log_external(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        endpoint: str | None = None,
        tags: str | None = None,
    ) -> UsageCost:
        """Manually log usage from an external source (e.g. Cursor, LangSmith)."""
        usage = CostCalculator.calculate(input_tokens, output_tokens, model, cached_tokens)
        self.db.log_request(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=usage.total_cost,
            cached_tokens=cached_tokens,
            cache_savings_usd=usage.cache_savings,
            prompt_cache_hit=cached_tokens > 0,
            endpoint=endpoint,
            tags=tags,
        )
        return usage
