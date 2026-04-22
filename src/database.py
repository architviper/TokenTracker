from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Generator

from src.config import DB_PATH

_SCHEMA = """
CREATE TABLE IF NOT EXISTS request_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT    NOT NULL DEFAULT (datetime('now')),
    model       TEXT    NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd    REAL    NOT NULL,
    cache_savings_usd REAL NOT NULL DEFAULT 0,
    prompt_cache_hit  INTEGER NOT NULL DEFAULT 0,
    semantic_cache_hit INTEGER NOT NULL DEFAULT 0,
    latency_ms  INTEGER,
    endpoint    TEXT,
    tags        TEXT
);

CREATE TABLE IF NOT EXISTS daily_summary (
    day              TEXT PRIMARY KEY,
    total_requests   INTEGER NOT NULL DEFAULT 0,
    input_tokens     INTEGER NOT NULL DEFAULT 0,
    output_tokens    INTEGER NOT NULL DEFAULT 0,
    total_tokens     INTEGER NOT NULL DEFAULT 0,
    cached_tokens    INTEGER NOT NULL DEFAULT 0,
    total_cost_usd   REAL    NOT NULL DEFAULT 0,
    cache_savings_usd REAL   NOT NULL DEFAULT 0,
    prompt_cache_hits   INTEGER NOT NULL DEFAULT 0,
    prompt_cache_total  INTEGER NOT NULL DEFAULT 0,
    semantic_cache_hits INTEGER NOT NULL DEFAULT 0,
    semantic_cache_total INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS model_distribution (
    day    TEXT    NOT NULL,
    model  TEXT    NOT NULL,
    count  INTEGER NOT NULL DEFAULT 0,
    tokens INTEGER NOT NULL DEFAULT 0,
    cost   REAL    NOT NULL DEFAULT 0,
    PRIMARY KEY (day, model)
);
"""


@dataclass
class DailySummary:
    day: str
    total_requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int
    cached_tokens: int
    total_cost_usd: float
    cache_savings_usd: float
    prompt_cache_hit_rate: float
    semantic_cache_hit_rate: float


@dataclass
class ModelDistEntry:
    model: str
    count: int
    tokens: int
    cost: float


class MetricsDB:
    def __init__(self, db_path: str = DB_PATH):
        self._path = db_path
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _conn(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self._path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def log_request(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        cached_tokens: int = 0,
        cache_savings_usd: float = 0.0,
        prompt_cache_hit: bool = False,
        semantic_cache_hit: bool = False,
        latency_ms: int | None = None,
        endpoint: str | None = None,
        tags: str | None = None,
    ) -> None:
        today = date.today().isoformat()
        with self._conn() as conn:
            conn.execute(
                """INSERT INTO request_log
                   (model, input_tokens, output_tokens, cached_tokens, cost_usd,
                    cache_savings_usd, prompt_cache_hit, semantic_cache_hit,
                    latency_ms, endpoint, tags)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    model, input_tokens, output_tokens, cached_tokens, cost_usd,
                    cache_savings_usd, int(prompt_cache_hit), int(semantic_cache_hit),
                    latency_ms, endpoint, tags,
                ),
            )
            self._upsert_daily(conn, today, model, input_tokens, output_tokens,
                               cached_tokens, cost_usd, cache_savings_usd,
                               prompt_cache_hit, semantic_cache_hit)

    def _upsert_daily(
        self,
        conn: sqlite3.Connection,
        day: str,
        model: str,
        inp: int,
        out: int,
        cached: int,
        cost: float,
        savings: float,
        prompt_hit: bool,
        semantic_hit: bool,
    ) -> None:
        conn.execute(
            """INSERT INTO daily_summary
               (day, total_requests, input_tokens, output_tokens, total_tokens,
                cached_tokens, total_cost_usd, cache_savings_usd,
                prompt_cache_hits, prompt_cache_total,
                semantic_cache_hits, semantic_cache_total)
               VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, 1, ?, 1)
               ON CONFLICT(day) DO UPDATE SET
                 total_requests = total_requests + 1,
                 input_tokens = input_tokens + excluded.input_tokens,
                 output_tokens = output_tokens + excluded.output_tokens,
                 total_tokens = total_tokens + excluded.total_tokens,
                 cached_tokens = cached_tokens + excluded.cached_tokens,
                 total_cost_usd = total_cost_usd + excluded.total_cost_usd,
                 cache_savings_usd = cache_savings_usd + excluded.cache_savings_usd,
                 prompt_cache_hits = prompt_cache_hits + excluded.prompt_cache_hits,
                 prompt_cache_total = prompt_cache_total + 1,
                 semantic_cache_hits = semantic_cache_hits + excluded.semantic_cache_hits,
                 semantic_cache_total = semantic_cache_total + 1""",
            (day, inp, out, inp + out, cached, cost, savings,
             int(prompt_hit), int(semantic_hit)),
        )
        conn.execute(
            """INSERT INTO model_distribution (day, model, count, tokens, cost)
               VALUES (?, ?, 1, ?, ?)
               ON CONFLICT(day, model) DO UPDATE SET
                 count = count + 1,
                 tokens = tokens + excluded.tokens,
                 cost = cost + excluded.cost""",
            (day, model, inp + out, cost),
        )

    def get_daily_summaries(self, days: int = 30) -> list[DailySummary]:
        cutoff = (date.today() - timedelta(days=days)).isoformat()
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM daily_summary WHERE day >= ? ORDER BY day", (cutoff,)
            ).fetchall()

        return [
            DailySummary(
                day=r["day"],
                total_requests=r["total_requests"],
                input_tokens=r["input_tokens"],
                output_tokens=r["output_tokens"],
                total_tokens=r["total_tokens"],
                cached_tokens=r["cached_tokens"],
                total_cost_usd=r["total_cost_usd"],
                cache_savings_usd=r["cache_savings_usd"],
                prompt_cache_hit_rate=(
                    r["prompt_cache_hits"] / r["prompt_cache_total"]
                    if r["prompt_cache_total"] > 0 else 0.0
                ),
                semantic_cache_hit_rate=(
                    r["semantic_cache_hits"] / r["semantic_cache_total"]
                    if r["semantic_cache_total"] > 0 else 0.0
                ),
            )
            for r in rows
        ]

    def get_today_summary(self) -> DailySummary | None:
        summaries = self.get_daily_summaries(days=0)
        today = date.today().isoformat()
        return next((s for s in summaries if s.day == today), None)

    def get_model_distribution(self, days: int = 7) -> list[ModelDistEntry]:
        cutoff = (date.today() - timedelta(days=days)).isoformat()
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT model, SUM(count) as count, SUM(tokens) as tokens, SUM(cost) as cost
                   FROM model_distribution WHERE day >= ?
                   GROUP BY model ORDER BY cost DESC""",
                (cutoff,),
            ).fetchall()
        return [ModelDistEntry(r["model"], r["count"], r["tokens"], r["cost"]) for r in rows]

    def get_recent_requests(self, limit: int = 50) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM request_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_cumulative_cost(self, days: int = 30) -> list[dict]:
        cutoff = (date.today() - timedelta(days=days)).isoformat()
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT day, total_cost_usd,
                   SUM(total_cost_usd) OVER (ORDER BY day) as cumulative_cost
                   FROM daily_summary WHERE day >= ? ORDER BY day""",
                (cutoff,),
            ).fetchall()
        return [dict(r) for r in rows]
