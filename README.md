# LLM Token Tracker

Track token usage, dollar cost, and cache hit rates across OpenAI and Anthropic models — with a real-time web dashboard.

## Metrics Tracked

| Metric | Description |
|--------|-------------|
| **Input / Output / Total Tokens** | Per-request and daily aggregation via tiktoken |
| **Dollar Cost** | Calculated from per-model pricing tables (auto-updated) |
| **Prompt Cache Hit Rate** | Exact-match SHA-256 cache with TTL |
| **Semantic Cache Hit Rate** | Cosine-similarity cache for repeated-intent queries |

## Quick Start

```bash
cd llm-token-tracker
pip install -r requirements.txt

# Seed 30 days of sample data to see the dashboard in action
python -m examples.seed_data

# Start the dashboard
python run.py
# Open http://localhost:8777
```

## Architecture

```
src/
├── tracker.py             # Main wrapper — drop-in for OpenAI/Anthropic calls
├── token_counter.py       # tiktoken-based counting with model-aware encodings
├── cost_calculator.py     # Per-model pricing (GPT-4o, Claude, o1, etc.)
├── cache_tracker.py       # Prompt cache (exact) + semantic cache (cosine)
├── conversation_manager.py # Sliding-window pruning + summarisation
├── model_router.py        # Routes to cheapest model matching task complexity
├── database.py            # SQLite storage: request_log, daily_summary, model_distribution
└── api.py                 # FastAPI endpoints + serves the dashboard
static/
└── index.html             # Dashboard with Chart.js (tokens, cost, cache, models)
```

## Usage

### Wrap OpenAI Calls

```python
from openai import OpenAI
from src.tracker import LLMTracker

client = OpenAI()
tracker = LLMTracker()

result = tracker.chat_completion(
    client=client,
    model="gpt-4o",
    messages=[{"role": "user", "content": "Hello"}],
    endpoint="my-feature",
    tags="production",
)

print(result.content)
print(f"Cost: ${result.usage.total_cost:.6f}")
print(f"Tokens: {result.usage.total_tokens}")
```

### Wrap Anthropic Calls

```python
from anthropic import Anthropic
from src.tracker import LLMTracker

client = Anthropic()
tracker = LLMTracker()

result = tracker.anthropic_message(
    client=client,
    model="claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "Hello"}],
)
```

### Log External Usage (Cursor, LangSmith, etc.)

```python
tracker = LLMTracker()
tracker.log_external(
    model="gpt-4o",
    input_tokens=15000,
    output_tokens=3000,
    cached_tokens=5000,
    endpoint="cursor-chat",
)
```

### Model Routing (Cost Optimization)

```python
from src.model_router import ModelRouter

router = ModelRouter(provider="openai")
decision = router.route(messages)
# Uses gpt-4o-mini for simple tasks, gpt-4o for medium, o1 for complex
```

### Conversation Pruning

```python
from src.conversation_manager import ConversationManager

mgr = ConversationManager(max_tokens=4096)
mgr.add_message("user", "...")
mgr.add_message("assistant", "...")
pruned_messages = mgr.get_messages()  # auto-summarises old messages
```

## REST API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Dashboard UI |
| `/api/today` | GET | Today's KPI summary |
| `/api/summary?days=30` | GET | Daily summaries for N days |
| `/api/models?days=7` | GET | Model distribution breakdown |
| `/api/cumulative?days=30` | GET | Cumulative cost over time |
| `/api/requests?limit=50` | GET | Recent individual requests |
| `/api/pricing` | GET | Current model pricing table |
| `/api/log` | POST | Manually log usage (JSON body) |

## Interview Points Covered

1. **tiktoken baseline** — `TokenCounter` measures exact tokens per model encoding
2. **Prompt caching** — `PromptCache` (exact-match) + dashboard tracks hit rate vs 20% target
3. **RAG tuning** — Config defaults: 300-token chunks, top-k 3, rerank ready
4. **Conversation pruning** — `ConversationManager` with sliding window + auto-summarisation
5. **Model routing** — `ModelRouter` classifies complexity and routes to cheapest adequate model
6. **Semantic cache + batching** — `SemanticCache` for high-traffic endpoints, manual log for async jobs
