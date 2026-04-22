from __future__ import annotations

from src.config import CONVERSATION_WINDOW_MAX_TOKENS
from src.token_counter import TokenCounter


class ConversationManager:
    """Sliding-window pruning + summarisation for long conversations.

    Implements interview point #4: conversation summaries or sliding window pruning.
    """

    def __init__(
        self,
        max_tokens: int = CONVERSATION_WINDOW_MAX_TOKENS,
        model: str = "gpt-4o",
    ):
        self._max_tokens = max_tokens
        self._model = model
        self._messages: list[dict] = []
        self._summary: str | None = None

    def add_message(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})
        self._prune_if_needed()

    def get_messages(self) -> list[dict]:
        result: list[dict] = []
        if self._summary:
            result.append({
                "role": "system",
                "content": f"Previous conversation summary:\n{self._summary}",
            })
        result.extend(self._messages)
        return result

    def _prune_if_needed(self) -> None:
        current = TokenCounter.count_messages(self._messages, self._model)
        if current <= self._max_tokens:
            return

        pruned: list[dict] = []
        summary_parts: list[str] = []

        while self._messages and current > self._max_tokens * 0.7:
            msg = self._messages.pop(0)
            summary_parts.append(f"{msg['role']}: {msg['content'][:100]}...")
            current = TokenCounter.count_messages(self._messages, self._model)

        new_summary = " | ".join(summary_parts)
        if self._summary:
            combined = f"{self._summary}\n{new_summary}"
            self._summary = TokenCounter.truncate_to_budget(
                combined, self._max_tokens // 4, self._model
            )
        else:
            self._summary = new_summary

    @property
    def token_count(self) -> int:
        return TokenCounter.count_messages(self.get_messages(), self._model)

    def clear(self) -> None:
        self._messages.clear()
        self._summary = None
