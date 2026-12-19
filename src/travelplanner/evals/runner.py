"""Runs the benchmark end to end and scores every response.

Per query
---------
latency_s       wall-clock time of the whole graph run (supervisor to synthesizer)
tool_calls      external tool invocations made by the agents (Kiwi MCP, Places, Routes)
success         no error, and the plan has a flight (when needed), lodging and fully routed days
grounding       share of itinerary entities that trace back to a tool result in this run
parse_*         supervisor extraction vs ground truth (destination, origin, dates, travellers, budget)
constraints     dates and travellers honoured, every night covered by a day plan, budget respected
"""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

from travelplanner.config import Settings
from travelplanner.evals.dataset import load, render
from travelplanner.planner import Planner
from travelplanner.schemas import PlanResponse


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def score(item: dict, r: PlanResponse, start: date, end: date) -> dict:
    gold, it = item["gold"], r.itinerary
    req = it.request if it else (r.supervisor.request if r.supervisor else None)
    parse = {}
    if req:
        parse = {
            "destination": req.destination.lower() == gold["destination"].lower(),
            "origin": (req.origin or "").lower() == gold["origin"].lower(),
            "dates": req.depart_date == start and req.return_date == end,
            "travellers": req.adults == gold["adults"] and req.children == gold["children"],
            "budget": (gold["budget"] is None and req.budget is None)
            or (
                gold["budget"] is not None
                and req.budget is not None
                and abs(req.budget - gold["budget"]) <= 0.01 * gold["budget"]
            ),
        }
    success = bool(
        it
        and not r.error
        and (it.flight or not it.request.needs_flight)
        and it.lodging
        and it.days
        and all(len(d.legs) == len(d.stops) + 1 for d in it.days)
    )
    checks = {}
    if it:
        checks = {
            "dates_honoured": parse.get("dates", False),
            "travellers_honoured": parse.get("travellers", False),
            "nights_covered": len(it.days) >= it.request.nights,
            "days_routed": bool(it.days) and all(len(d.legs) == len(d.stops) + 1 for d in it.days),
        }
        if gold["budget"]:
            checks["within_budget"] = bool(it.cost.within_budget)
    m = r.metrics
    return {
        "id": item["id"],
        "category": item["category"],
        "query": r.query,
        "success": success,
        "error": r.error,
        "latency_s": m.latency_s,
        "tool_calls": m.tool_calls,
        "tool_calls_by_tool": m.tool_calls_by_tool,
        "tool_calls_by_agent": m.tool_calls_by_agent,
        "api_requests": m.api_requests,
        "llm_calls": m.llm_calls,
        "input_tokens": m.input_tokens,
        "output_tokens": m.output_tokens,
        "node_latency_ms": m.node_latency_ms,
        "revisions": m.revisions,
        "tool_errors": m.tool_errors,
        "grounding_rate": r.grounding.rate,
        "grounding_entities": r.grounding.entities,
        "parse": parse,
        "checks": checks,
        "total_cost": it.cost.total if it else None,
        "budget": gold["budget"],
        "days": len(it.days) if it else 0,
    }


def summarise(rows: list[dict], settings: Settings, started: str, wall_s: float) -> dict:
    lat = [r["latency_s"] for r in rows]
    tools = [r["tool_calls"] for r in rows]
    by_tool, by_agent, by_node = defaultdict(float), defaultdict(float), defaultdict(float)
    for r in rows:
        for k, v in r["tool_calls_by_tool"].items():
            by_tool[k] += v / len(rows)
        for k, v in r["tool_calls_by_agent"].items():
            by_agent[k] += v / len(rows)
        for k, v in r["node_latency_ms"].items():
            by_node[k] += v / len(rows)
    checks = [v for r in rows for v in r["checks"].values()]
    check_names = sorted({k for r in rows for k in r["checks"]})
    parse_names = sorted({k for r in rows for k in r["parse"]})
    cats = defaultdict(list)
    for r in rows:
        cats[r["category"]].append(r)

    def rate(xs):
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return {
        "started_utc": started,
        "wall_clock_s": round(wall_s, 1),
        "mode": settings.mode_label,
        "backends": settings.backends(),
        "n_queries": len(rows),
        "success_rate": rate([r["success"] for r in rows]),
        "latency_s": {
            "mean": round(statistics.mean(lat), 3),
            "p50": round(_pct(lat, 0.5), 3),
            "p95": round(_pct(lat, 0.95), 3),
            "min": round(min(lat), 3),
            "max": round(max(lat), 3),
        },
        "tool_calls": {
            "mean": round(statistics.mean(tools), 2),
            "std": round(statistics.pstdev(tools), 2),
            "min": min(tools),
            "max": max(tools),
            "total": sum(tools),
            "by_tool_mean": {k: round(v, 2) for k, v in sorted(by_tool.items())},
            "by_agent_mean": {k: round(v, 2) for k, v in sorted(by_agent.items())},
        },
        "api_requests_mean": round(statistics.mean(r["api_requests"] for r in rows), 2),
        "llm_calls_mean": round(statistics.mean(r["llm_calls"] for r in rows), 2),
        "tokens_mean": {
            "input": round(statistics.mean(r["input_tokens"] for r in rows)),
            "output": round(statistics.mean(r["output_tokens"] for r in rows)),
        },
        "node_latency_ms_mean": {k: round(v, 1) for k, v in sorted(by_node.items(), key=lambda kv: -kv[1])},
        "grounding_rate": rate([r["grounding_rate"] for r in rows]),
        "constraint_rate": rate(checks),
        "constraints": {k: rate([r["checks"][k] for r in rows if k in r["checks"]]) for k in check_names},
        "parse_accuracy": {k: rate([r["parse"][k] for r in rows if k in r["parse"]]) for k in parse_names},
        "revision_rate": rate([r["revisions"] > 0 for r in rows]),
        "tool_error_rate": rate([r["tool_errors"] > 0 for r in rows]),
        "by_category": {
            c: {
                "n": len(v),
                "success_rate": rate([r["success"] for r in v]),
                "latency_mean": round(statistics.mean(r["latency_s"] for r in v), 3),
                "tool_calls_mean": round(statistics.mean(r["tool_calls"] for r in v), 2),
                "constraint_rate": rate([x for r in v for x in r["checks"].values()]),
            }
            for c, v in sorted(cats.items())
        },
    }


async def run_eval(
    settings: Settings,
    queries_path: Path,
    out_dir: Path,
    limit: int | None = None,
    today: date | None = None,
    progress=None,
) -> dict:
    items = load(queries_path)[: limit or None]
    today = today or date.today()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    t0 = time.perf_counter()
    async with Planner(settings, today=today) as planner:
        for i, item in enumerate(items):
            text, start, end = render(item, today)
            r = await planner.plan(text)
            rows.append(score(item, r, start, end))
            if progress:
                progress(i + 1, len(items), rows[-1])
    summary = summarise(rows, settings, started, time.perf_counter() - t0)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_results.jsonl").write_text("\n".join(json.dumps(r, default=str) for r in rows) + "\n")
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
