"""
Examples showing all major features of the LLM Token Tracker.
Run: python -m examples.usage_example
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tracker import LLMTracker
from src.token_counter import TokenCounter
from src.cost_calculator import CostCalculator
from src.model_router import ModelRouter, TaskComplexity
from src.cache_tracker import CacheTracker
from src.conversation_manager import ConversationManager


def demo_token_counting():
    print("=" * 60)
    print("1. TOKEN COUNTING (tiktoken)")
    print("=" * 60)

    text = "How do I optimize my LLM token usage for cost efficiency?"
    count = TokenCounter.count(text, model="gpt-4o")
    print(f"  Text: {text!r}")
    print(f"  Tokens (gpt-4o): {count}")

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain prompt caching in 2 sentences."},
    ]
    msg_count = TokenCounter.count_messages(messages, model="gpt-4o")
    print(f"  Messages tokens: {msg_count}")

    long_text = "token " * 500
    truncated = TokenCounter.truncate_to_budget(long_text, max_tokens=50, model="gpt-4o")
    print(f"  Truncated 500-word text to 50 tokens: {len(truncated)} chars")
    print()


def demo_cost_calculation():
    print("=" * 60)
    print("2. COST CALCULATION")
    print("=" * 60)

    usage = CostCalculator.calculate(
        input_tokens=2000,
        output_tokens=500,
        model="gpt-4o",
        cached_tokens=800,
    )
    print(f"  Model: gpt-4o")
    print(f"  Input: {usage.input_tokens}, Output: {usage.output_tokens}")
    print(f"  Cached: {usage.cached_tokens}")
    print(f"  Input cost: ${usage.input_cost:.6f}")
    print(f"  Output cost: ${usage.output_cost:.6f}")
    print(f"  Total cost: ${usage.total_cost:.6f}")
    print(f"  Cache savings: ${usage.cache_savings:.6f}")
    print(f"  Monthly estimate (same daily): ${CostCalculator.estimate_monthly(usage.total_cost):.4f}")
    print()


def demo_caching():
    print("=" * 60)
    print("3. PROMPT + SEMANTIC CACHING")
    print("=" * 60)

    cache = CacheTracker(enable_prompt_cache=True, enable_semantic_cache=True)

    cache.store("What is Python?", "Python is a programming language.")

    hit, resp = cache.lookup("What is Python?")
    print(f"  Exact match 'What is Python?': hit={hit}, response={resp!r}")

    hit, resp = cache.lookup("Tell me about Python programming")
    print(f"  Semantic  'Tell me about Python programming': hit={hit}")

    hit, resp = cache.lookup("How does quantum computing work?")
    print(f"  Unrelated 'quantum computing': hit={hit}")

    stats = cache.stats
    print(f"  Prompt hit rate: {stats.prompt_hit_rate:.1%}")
    print(f"  Semantic hit rate: {stats.semantic_hit_rate:.1%}")
    print(f"  Combined hit rate: {stats.combined_hit_rate:.1%}")
    print()


def demo_model_routing():
    print("=" * 60)
    print("4. MODEL ROUTING (cost optimization)")
    print("=" * 60)

    router = ModelRouter(provider="openai")

    simple = [{"role": "user", "content": "Summarize this in one line."}]
    decision = router.route(simple)
    print(f"  Simple task -> {decision.model} ({decision.reason})")

    medium = [{"role": "user", "content": "Write a Python function to parse CSV files with error handling."}]
    decision = router.route(medium)
    print(f"  Medium task -> {decision.model} ({decision.reason})")

    hard = [{"role": "user", "content": "Analyze the security vulnerabilities in this architecture and design a mitigation strategy."}]
    decision = router.route(hard)
    print(f"  Hard task   -> {decision.model} ({decision.reason})")

    print(f"  Distribution: {router.distribution_ratios}")
    print()


def demo_conversation_manager():
    print("=" * 60)
    print("5. CONVERSATION WINDOW (sliding-window pruning)")
    print("=" * 60)

    mgr = ConversationManager(max_tokens=200, model="gpt-4o")

    for i in range(10):
        mgr.add_message("user", f"This is message number {i} with some extra content to use up tokens.")
        mgr.add_message("assistant", f"Response to message {i} with detailed information.")

    msgs = mgr.get_messages()
    print(f"  After 10 exchanges, window has {len(msgs)} messages")
    print(f"  Current token count: {mgr.token_count}")
    if msgs and msgs[0].get("role") == "system":
        print(f"  Summary prefix: {msgs[0]['content'][:80]}...")
    print()


def demo_manual_logging():
    print("=" * 60)
    print("6. MANUAL USAGE LOGGING (for Cursor / external)")
    print("=" * 60)

    tracker = LLMTracker(db_path="llm_metrics.db")

    usage = tracker.log_external(
        model="claude-sonnet-4-20250514",
        input_tokens=15000,
        output_tokens=3000,
        cached_tokens=5000,
        endpoint="cursor-chat",
        tags="coding-assist",
    )
    print(f"  Logged: {usage.total_tokens} tokens, cost=${usage.total_cost:.6f}")
    print(f"  Cache savings: ${usage.cache_savings:.6f}")

    for model, inp, out in [
        ("gpt-4o", 8000, 2000),
        ("gpt-4o-mini", 3000, 500),
        ("claude-3-5-haiku-20241022", 5000, 1000),
        ("gpt-4o", 12000, 4000),
        ("o3-mini", 6000, 1500),
    ]:
        tracker.log_external(model=model, input_tokens=inp, output_tokens=out, endpoint="demo")

    print(f"  Logged 6 sample requests to database.")
    print(f"  Start dashboard: python run.py -> http://localhost:8777")
    print()


if __name__ == "__main__":
    demo_token_counting()
    demo_cost_calculation()
    demo_caching()
    demo_model_routing()
    demo_conversation_manager()
    demo_manual_logging()
    print("All demos complete. Run `python run.py` to see the dashboard.")
