"""Instrumentation and helpers shared by every tool."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager

from travelplanner.context import RunContext


@asynccontextmanager
async def instrumented(ctx: RunContext, agent: str, tool: str, detail: str | None = None):
    """Counts the call, emits start/end trace events with latency, records failures."""
    ctx.tool_calls[tool] += 1
    ctx.tool_calls_by_agent[agent] += 1
    ctx.emit(agent, "tool_start", tool, detail=detail)
    t = time.perf_counter()
    try:
        yield
    except Exception as exc:
        ctx.tool_errors += 1
        ctx.emit(
            agent,
            "error",
            tool,
            detail=f"{type(exc).__name__}: {exc}"[:300],
            duration_ms=(time.perf_counter() - t) * 1000,
        )
        raise
    ctx.emit(agent, "tool_end", tool, detail=detail, duration_ms=(time.perf_counter() - t) * 1000)


def compact(obj) -> str:
    """Token-efficient JSON for tool outputs shown to the LLM."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False, default=str)


# ------------------------------------------------------------------------------- polyline encoding
def encode_polyline(points: list[tuple[float, float]], precision: int = 5) -> str:
    """Google encoded polyline algorithm (used for offline routes so the UI draws them identically)."""
    factor = 10**precision
    out, prev_lat, prev_lon = [], 0, 0
    for lat, lon in points:
        ilat, ilon = round(lat * factor), round(lon * factor)
        for delta in (ilat - prev_lat, ilon - prev_lon):
            v = ~(delta << 1) if delta < 0 else delta << 1
            while v >= 0x20:
                out.append(chr((0x20 | (v & 0x1F)) + 63))
                v >>= 5
            out.append(chr(v + 63))
        prev_lat, prev_lon = ilat, ilon
    return "".join(out)


def decode_polyline(s: str, precision: int = 5) -> list[tuple[float, float]]:
    factor = 10**precision
    coords, index, lat, lon = [], 0, 0, 0
    while index < len(s):
        for which in (0, 1):
            shift, result = 0, 0
            while True:
                b = ord(s[index]) - 63
                index += 1
                result |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            delta = ~(result >> 1) if result & 1 else result >> 1
            if which == 0:
                lat += delta
            else:
                lon += delta
        coords.append((lat / factor, lon / factor))
    return coords
