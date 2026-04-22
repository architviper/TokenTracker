from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.database import MetricsDB
from src.cost_calculator import CostCalculator

app = FastAPI(title="LLM Token Tracker", version="1.0.0")
db = MetricsDB()

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class ManualLogRequest(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    endpoint: str | None = None
    tags: str | None = None


class ManualLogResponse(BaseModel):
    total_cost: float
    cache_savings: float
    total_tokens: int


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    index = STATIC_DIR / "index.html"
    return HTMLResponse(index.read_text())


@app.get("/api/summary")
async def daily_summaries(days: int = Query(30, ge=1, le=365)):
    summaries = db.get_daily_summaries(days)
    return [
        {
            "day": s.day,
            "total_requests": s.total_requests,
            "input_tokens": s.input_tokens,
            "output_tokens": s.output_tokens,
            "total_tokens": s.total_tokens,
            "cached_tokens": s.cached_tokens,
            "total_cost_usd": round(s.total_cost_usd, 6),
            "cache_savings_usd": round(s.cache_savings_usd, 6),
            "prompt_cache_hit_rate": round(s.prompt_cache_hit_rate, 4),
            "semantic_cache_hit_rate": round(s.semantic_cache_hit_rate, 4),
        }
        for s in summaries
    ]


@app.get("/api/today")
async def today_summary():
    s = db.get_today_summary()
    if not s:
        return {"message": "No data for today yet"}
    return {
        "day": s.day,
        "total_requests": s.total_requests,
        "input_tokens": s.input_tokens,
        "output_tokens": s.output_tokens,
        "total_tokens": s.total_tokens,
        "cached_tokens": s.cached_tokens,
        "total_cost_usd": round(s.total_cost_usd, 6),
        "cache_savings_usd": round(s.cache_savings_usd, 6),
        "prompt_cache_hit_rate": round(s.prompt_cache_hit_rate, 4),
        "semantic_cache_hit_rate": round(s.semantic_cache_hit_rate, 4),
    }


@app.get("/api/models")
async def model_distribution(days: int = Query(7, ge=1, le=90)):
    dist = db.get_model_distribution(days)
    return [
        {"model": d.model, "count": d.count, "tokens": d.tokens, "cost": round(d.cost, 6)}
        for d in dist
    ]


@app.get("/api/requests")
async def recent_requests(limit: int = Query(50, ge=1, le=200)):
    return db.get_recent_requests(limit)


@app.get("/api/cumulative")
async def cumulative_cost(days: int = Query(30, ge=1, le=365)):
    return db.get_cumulative_cost(days)


@app.get("/api/pricing")
async def pricing_table():
    from src.config import MODEL_PRICING
    return {
        model: {
            "input_per_1k": p.input_per_1k,
            "output_per_1k": p.output_per_1k,
            "cached_input_per_1k": p.cached_input_per_1k,
        }
        for model, p in MODEL_PRICING.items()
    }


@app.post("/api/log", response_model=ManualLogResponse)
async def log_usage(req: ManualLogRequest):
    usage = CostCalculator.calculate(
        req.input_tokens, req.output_tokens, req.model, req.cached_tokens
    )
    db.log_request(
        model=req.model,
        input_tokens=req.input_tokens,
        output_tokens=req.output_tokens,
        cost_usd=usage.total_cost,
        cached_tokens=req.cached_tokens,
        cache_savings_usd=usage.cache_savings,
        prompt_cache_hit=req.cached_tokens > 0,
        endpoint=req.endpoint,
        tags=req.tags,
    )
    return ManualLogResponse(
        total_cost=round(usage.total_cost, 6),
        cache_savings=round(usage.cache_savings, 6),
        total_tokens=usage.total_tokens,
    )
