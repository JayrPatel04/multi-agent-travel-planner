"""Figures, docs/RESULTS.md and the README highlights table, all generated from the eval outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, GREEN, PURPLE, PINK = "#2563eb", "#ea580c", "#059669", "#7c3aed", "#db2777"
INK, INK2, GRID, AXIS = "#0f172a", "#475569", "#e7e9ee", "#c2c7d0"
AGENT_COLORS = {"flights": BLUE, "places": GREEN, "routes": ORANGE, "supervisor": PURPLE, "synthesizer": PINK}
TOOL_LABELS = {
    "kiwi.search-flight": "Kiwi MCP search-flight",
    "google.places.searchText": "Places searchText",
    "google.routes.computeRouteMatrix": "Routes computeRouteMatrix",
    "google.routes.computeRoutes": "Routes computeRoutes",
}
NODE_AGENT = {
    "supervisor": "supervisor",
    "flights_agent": "flights",
    "places_agent": "places",
    "routes_agent": "routes",
    "review": "supervisor",
    "synthesizer": "synthesizer",
}

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "legend.frameon": False,
    }
)


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path.name


def _unit(lat: list[float]) -> tuple[list[float], str]:
    return (lat, "s") if max(lat) >= 2 else ([x * 1000 for x in lat], "ms")


def make_figures(rows: list[dict], summary: dict, out: Path) -> list[str]:
    names = []
    lat, unit = _unit([r["latency_s"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.hist(lat, bins=20, color=BLUE, edgecolor="white", linewidth=1.5)
    mean, p95 = float(np.mean(lat)), float(np.percentile(lat, 95))
    top = ax.get_ylim()[1]
    for v, lab, y, ha in ((mean, "mean", 0.97, "right"), (p95, "p95", 0.82, "left")):
        ax.axvline(v, color=INK2 if lab == "mean" else ORANGE, lw=1.5, ls="--")
        ax.text(
            v,
            top * y,
            f" {lab} {v:.1f} {unit} " if ha == "left" else f"{lab} {v:.1f} {unit} ",
            color=INK,
            fontsize=9,
            va="top",
            ha=ha,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )
    ax.set_xlabel(f"end-to-end response time ({unit})")
    ax.set_ylabel("queries")
    ax.set_title(f"Response time across {len(rows)} travel queries")
    names.append(_save(fig, out / "eval_latency.png"))

    tools = [r["tool_calls"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    vals, counts = np.unique(tools, return_counts=True)
    ax.bar(vals, counts, color=BLUE, width=0.7)
    ax.axvline(np.mean(tools), color=ORANGE, lw=1.5, ls="--")
    ax.text(np.mean(tools), max(counts) * 0.98, f" mean {np.mean(tools):.1f}", color=INK, fontsize=9, va="top")
    ax.set_xticks(vals)
    ax.set_xlabel("tool calls per request")
    ax.set_ylabel("queries")
    ax.grid(axis="x", visible=False)
    ax.set_title("Tool calls per request")
    names.append(_save(fig, out / "eval_tool_calls.png"))

    by_tool = summary["tool_calls"]["by_tool_mean"]
    order = sorted(by_tool, key=by_tool.get)
    colors = [BLUE if "kiwi" in t else GREEN if "places" in t else ORANGE for t in order]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.barh([TOOL_LABELS.get(t, t) for t in order], [by_tool[t] for t in order], color=colors, height=0.55)
    for i, t in enumerate(order):
        ax.text(by_tool[t], i, f"  {by_tool[t]:.2f}", va="center", color=INK, fontsize=9)
    ax.set_xlabel("mean calls per request")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(by_tool.values()) * 1.25)
    ax.set_title("Where the tool calls go (Kiwi MCP, Google Places, Google Routes)")
    names.append(_save(fig, out / "eval_tool_mix.png"))

    nodes = summary["node_latency_ms_mean"]
    order = sorted(nodes, key=nodes.get)
    scale, u = (1000, "s") if max(nodes.values()) >= 2000 else (1, "ms")
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.barh(
        order,
        [nodes[n] / scale for n in order],
        color=[AGENT_COLORS[NODE_AGENT.get(n, "supervisor")] for n in order],
        height=0.55,
    )
    for i, n in enumerate(order):
        ax.text(nodes[n] / scale, i, f"  {nodes[n] / scale:.2f} {u}", va="center", color=INK, fontsize=9)
    ax.set_xlabel(f"mean time per request ({u})")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(nodes.values()) / scale * 1.3)
    ax.set_title("Time spent per graph node (flights and places overlap)")
    names.append(_save(fig, out / "eval_node_latency.png"))

    checks = {
        **{f"parse: {k}": v for k, v in summary["parse_accuracy"].items()},
        **{k.replace("_", " "): v for k, v in summary["constraints"].items()},
        "grounding": summary["grounding_rate"],
        "success": summary["success_rate"],
    }
    order = sorted(checks, key=checks.get)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.barh(order, [100 * checks[k] for k in order], color=GREEN, height=0.55)
    for i, k in enumerate(order):
        ax.text(100 * checks[k], i, f"  {100 * checks[k]:.1f}%", va="center", color=INK, fontsize=9)
    ax.set_xlim(0, 118)
    ax.set_xlabel("% of queries")
    ax.grid(axis="y", visible=False)
    ax.set_title("Quality checks")
    names.append(_save(fig, out / "eval_quality.png"))

    cats = summary["by_category"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    labels = list(cats)
    ax.bar(labels, [cats[c]["tool_calls_mean"] for c in labels], color=BLUE, width=0.6)
    for i, c in enumerate(labels):
        ax.text(
            i,
            cats[c]["tool_calls_mean"],
            f"{cats[c]['tool_calls_mean']:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xticks(range(len(labels)), [f"{c.replace('_', ' ')}\n(n={cats[c]['n']})" for c in labels], fontsize=8.5)
    ax.set_ylabel("mean tool calls")
    ax.grid(axis="x", visible=False)
    ax.set_title("Tool calls by query category")
    names.append(_save(fig, out / "eval_by_category.png"))
    return names


def _fmt_latency(s: float) -> str:
    return f"{s:.1f} s" if s >= 2 else f"{s * 1000:.0f} ms"


def readme_block(summary: dict) -> str:
    lat, tc = summary["latency_s"], summary["tool_calls"]
    mode = {
        "live": "Live run: Gemini + Kiwi MCP + Google Places + Google Routes",
        "offline": "Offline benchmark: scripted agents, local Kiwi MCP server and fixture data",
        "hybrid": "Hybrid run",
    }[summary["mode"]]
    return f"""| Metric | Result |
|---|---|
| Travel queries evaluated end to end | **{summary["n_queries"]}** across {len(summary["by_category"])} categories |
| Average response time | **{_fmt_latency(lat["mean"])}** (p50 {_fmt_latency(lat["p50"])}, p95 {_fmt_latency(lat["p95"])}) |
| Average tool calls per request | **{tc["mean"]:.1f}** (Kiwi MCP {tc["by_tool_mean"].get("kiwi.search-flight", 0):.1f}, Places {tc["by_tool_mean"].get("google.places.searchText", 0):.1f}, Routes {tc["by_tool_mean"].get("google.routes.computeRouteMatrix", 0) + tc["by_tool_mean"].get("google.routes.computeRoutes", 0):.1f}) |
| Complete, valid itineraries | **{summary["success_rate"]:.0%}** |
| Itinerary entities grounded in tool results | **{summary["grounding_rate"]:.1%}** |
| Constraints met (dates, travellers, coverage, budget) | **{summary["constraint_rate"]:.1%}** |

<sub>{mode} ({summary["started_utc"][:10]}). Generated by `travelplanner eval report` from `reports/eval_summary.json`; full breakdown in [docs/RESULTS.md](docs/RESULTS.md).</sub>"""


def results_md(summary: dict, figures: list[str]) -> str:
    lat, tc = summary["latency_s"], summary["tool_calls"]
    cat_rows = "\n".join(
        f"| {c.replace('_', ' ')} | {v['n']} | {v['success_rate']:.0%} | {_fmt_latency(v['latency_mean'])} | "
        f"{v['tool_calls_mean']:.1f} | {v['constraint_rate']:.1%} |"
        for c, v in summary["by_category"].items()
    )
    tool_rows = "\n".join(
        f"| {TOOL_LABELS.get(k, k)} | {v:.2f} |" for k, v in summary["tool_calls"]["by_tool_mean"].items()
    )
    agent_rows = "\n".join(f"| {k} | {v:.2f} |" for k, v in summary["tool_calls"]["by_agent_mean"].items())
    checks = "\n".join(f"| {k.replace('_', ' ')} | {v:.1%} |" for k, v in summary["constraints"].items())
    parse = "\n".join(f"| {k} | {v:.1%} |" for k, v in summary["parse_accuracy"].items())
    figs = "\n".join(f"![{f}](../reports/figures/{f})" for f in figures)
    return f"""# Evaluation results

> Generated by `travelplanner eval report` from `reports/eval_summary.json` ({summary["started_utc"]}).
> Mode: **{summary["mode"]}**, backends: {", ".join(f"{k} = `{v}`" for k, v in summary["backends"].items())}.

## Summary

| Metric | Value |
|---|---|
| Queries | {summary["n_queries"]} |
| Success rate | {summary["success_rate"]:.1%} |
| Response time, mean / p50 / p95 | {_fmt_latency(lat["mean"])} / {_fmt_latency(lat["p50"])} / {_fmt_latency(lat["p95"])} |
| Tool calls per request, mean (sd, range) | {tc["mean"]:.2f} ({tc["std"]:.2f}, {tc["min"]} to {tc["max"]}) |
| External API requests per request | {summary["api_requests_mean"]:.2f} |
| Model calls per request | {summary["llm_calls_mean"]:.1f} |
| Tokens per request (input / output) | {summary["tokens_mean"]["input"]:,} / {summary["tokens_mean"]["output"]:,} |
| Grounding rate | {summary["grounding_rate"]:.1%} |
| Constraint satisfaction | {summary["constraint_rate"]:.1%} |
| Supervisor revisions triggered | {summary["revision_rate"]:.0%} of queries |
| Benchmark wall clock | {summary["wall_clock_s"]:.0f} s |

## By category

| Category | Queries | Success | Mean response | Mean tool calls | Constraints met |
|---|---|---|---|---|---|
{cat_rows}

## Tool calls

| Tool | Mean calls per request |
|---|---|
{tool_rows}

| Agent | Mean calls per request |
|---|---|
{agent_rows}

## Quality checks

| Constraint | Met |
|---|---|
{checks}

| Supervisor extraction | Accuracy |
|---|---|
{parse}

## Figures

{figs}

## How it is measured

* **Response time**: wall clock from receiving the query to the final itinerary, including every model call,
  MCP call and HTTP request, measured per query in `travelplanner/evals/runner.py`.
* **Tool calls**: every external tool invocation made by an agent (Kiwi MCP `search-flight`, Places
  `searchText`, Routes `computeRouteMatrix`, Routes `computeRoutes`), counted by an instrumentation wrapper.
* **Success**: no error, a flight when one is needed, lodging, and every day fully routed.
* **Grounding**: share of selected flights, lodging, stops and routed days that resolve to a tool result from
  the same run. Ids that no tool returned are rejected and counted against it.
* **Constraints**: dates and traveller counts match the ground truth, every night is covered by a day plan,
  each day is routed, and the estimated total stays within the budget when one is given.
"""


def run_report(reports: Path, docs: Path, readme: Path | None = None) -> dict:
    summary = json.loads((reports / "eval_summary.json").read_text())
    rows = [json.loads(line) for line in (reports / "eval_results.jsonl").read_text().splitlines() if line.strip()]
    figures = make_figures(rows, summary, reports / "figures")
    summary["figures"] = figures
    (reports / "eval_summary.json").write_text(json.dumps(summary, indent=2))
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "RESULTS.md").write_text(results_md(summary, figures))
    if readme and readme.exists():
        text = readme.read_text()
        a, b = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        if a in text and b in text:
            readme.write_text(
                text[: text.index(a) + len(a)] + "\n" + readme_block(summary) + "\n" + text[text.index(b) :]
            )
    return summary
