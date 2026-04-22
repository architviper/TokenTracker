from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

try:
    import tiktoken
    _TIKTOKEN_AVAILABLE = True
except ImportError:
    _TIKTOKEN_AVAILABLE = False

CHARS_PER_TOKEN = 4  # fallback heuristic


class TokenCounter:
    """Count tokens using tiktoken for OpenAI models, with fallback heuristics."""

    _encoders: dict[str, object] = {}
    _tiktoken_failed: bool = False

    _ENCODING_MAP: dict[str, str] = {
        "gpt-4o": "o200k_base",
        "gpt-4": "cl100k_base",
        "gpt-3.5": "cl100k_base",
        "o1": "o200k_base",
        "o3": "o200k_base",
        "claude": "cl100k_base",
        "cursor": "o200k_base",
    }

    @classmethod
    def _get_encoder(cls, model: str) -> object | None:
        if not _TIKTOKEN_AVAILABLE or cls._tiktoken_failed:
            return None

        encoding_name = "cl100k_base"
        for prefix, enc in cls._ENCODING_MAP.items():
            if model.startswith(prefix):
                encoding_name = enc
                break

        if encoding_name not in cls._encoders:
            try:
                cls._encoders[encoding_name] = tiktoken.get_encoding(encoding_name)
            except Exception:
                logger.warning("tiktoken encoding download failed; using char-based fallback")
                cls._tiktoken_failed = True
                return None
        return cls._encoders[encoding_name]

    @classmethod
    def count(cls, text: str, model: str = "gpt-4o") -> int:
        encoder = cls._get_encoder(model)
        if encoder is not None:
            return len(encoder.encode(text))
        return max(1, len(text) // CHARS_PER_TOKEN)

    @classmethod
    def count_messages(cls, messages: list[dict], model: str = "gpt-4o") -> int:
        """Count tokens in a chat-completion-style message list.

        Uses the OpenAI convention of ~4 overhead tokens per message.
        """
        total = 0
        for msg in messages:
            total += 4
            for value in msg.values():
                if isinstance(value, str):
                    total += cls.count(value, model)
        total += 2
        return total

    @classmethod
    def truncate_to_budget(cls, text: str, max_tokens: int, model: str = "gpt-4o") -> str:
        encoder = cls._get_encoder(model)
        if encoder is not None:
            tokens = encoder.encode(text)
            if len(tokens) <= max_tokens:
                return text
            return encoder.decode(tokens[:max_tokens])
        char_budget = max_tokens * CHARS_PER_TOKEN
        return text[:char_budget]
