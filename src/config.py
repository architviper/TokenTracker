from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelPricing:
    input_per_1k: float
    output_per_1k: float
    cached_input_per_1k: float = 0.0


MODEL_PRICING: dict[str, ModelPricing] = {
    # OpenAI
    "gpt-4o": ModelPricing(0.0025, 0.0100, 0.00125),
    "gpt-4o-mini": ModelPricing(0.000150, 0.000600, 0.000075),
    "gpt-4-turbo": ModelPricing(0.0100, 0.0300, 0.0050),
    "gpt-4": ModelPricing(0.0300, 0.0600),
    "gpt-3.5-turbo": ModelPricing(0.0005, 0.0015),
    "o1": ModelPricing(0.0150, 0.0600, 0.0075),
    "o1-mini": ModelPricing(0.0030, 0.0120, 0.0015),
    "o3-mini": ModelPricing(0.0011, 0.0044, 0.00055),
    # Anthropic
    "claude-3-5-sonnet-20241022": ModelPricing(0.003, 0.015, 0.0015),
    "claude-3-5-haiku-20241022": ModelPricing(0.0008, 0.004, 0.0004),
    "claude-3-opus-20240229": ModelPricing(0.015, 0.075, 0.0075),
    "claude-sonnet-4-20250514": ModelPricing(0.003, 0.015, 0.0015),
    # Cursor-specific aliases
    "cursor-small": ModelPricing(0.000150, 0.000600, 0.000075),
    "cursor-large": ModelPricing(0.003, 0.015, 0.0015),
}

# Fallback for unknown models
DEFAULT_PRICING = ModelPricing(0.002, 0.008, 0.001)

CACHE_HIT_TARGET = 0.20  # 20% target from interview point #2

RAG_DEFAULTS = {
    "chunk_size_tokens": 300,
    "top_k": 3,
    "rerank": True,
}

CONVERSATION_WINDOW_MAX_TOKENS = 4096

DB_PATH = "llm_metrics.db"
