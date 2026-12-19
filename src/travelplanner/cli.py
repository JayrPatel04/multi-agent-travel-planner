"""Command line: ``travelplanner plan | serve | eval ...``."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer

from travelplanner.config import get_settings

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Multi-agent travel planner")
eval_app = typer.Typer(no_args_is_help=True, help="Benchmark: build dataset, run, report")
app.add_typer(eval_app, name="eval")
ROOT = Path.cwd()


@app.command()
def plan(
    query: str = typer.Argument(..., help="Trip request in plain language"),
    as_json: bool = typer.Option(False, "--json", help="print the full PlanResponse as JSON"),
) -> None:
    """Plan one trip and print the itinerary."""
    from travelplanner.planner import Planner

    async def go():
        async with Planner(get_settings()) as p:
            return await p.plan(query)

    r = asyncio.run(go())
    if as_json:
        typer.echo(r.model_dump_json(indent=2))
        return
    if r.error or not r.itinerary:
        typer.secho(f"failed: {r.error}", fg="red")
        raise typer.Exit(1)
    it = r.itinerary
    n = it.narrative
    typer.secho(f"\n{n.title if n else it.request.destination}", bold=True)
    typer.echo(n.summary if n else "")
    if it.flight:
        f = it.flight
        typer.echo(
            f"\nFlight  {' > '.join(f.outbound.route)}  {f.outbound.departure_time[:16]}  "
            f"{f.price:,.0f} {f.currency}  ({', '.join(f.carriers)})"
        )
    if it.lodging:
        typer.echo(
            f"Stay    {it.lodging.name}  {it.lodging.rating or ''}*  {it.lodging.nightly_price or 0:,.0f}/night"
        )
    for d in it.days:
        stops = " -> ".join(it.places[s].name for s in d.stops)
        typer.echo(f"Day {d.day}  {d.theme}\n        {stops}  ({round(d.travel_time_s / 60)} min travel)")
    c = it.cost
    typer.echo(f"\nTotal   {c.total:,.0f} {c.currency}" + (f" / budget {c.budget:,.0f}" if c.budget else ""))
    m = r.metrics
    typer.secho(
        f"\n{m.latency_s:.1f} s, {m.tool_calls} tool calls {dict(m.tool_calls_by_agent)}, "
        f"grounding {r.grounding.rate:.0%}, mode {r.mode}",
        dim=True,
    )


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Start the API and web UI."""
    import uvicorn

    uvicorn.run("travelplanner.api.main:app", host=host, port=port, reload=reload)


@app.command()
def graph() -> None:
    """Print the LangGraph topology as Mermaid."""
    from travelplanner.graph import mermaid

    typer.echo(mermaid())


@eval_app.command("build")
def eval_build(path: Path = Path("evals/queries.jsonl"), n: int = 100, seed: int = 7) -> None:
    """(Re)generate the evaluation queries with ground-truth slots."""
    from travelplanner.evals.dataset import write

    typer.echo(f"wrote {write(path, n, seed)}")


@eval_app.command("run")
def eval_run(
    queries: Path = Path("evals/queries.jsonl"),
    out: Path = Path("reports"),
    limit: int = typer.Option(None, help="only the first N queries"),
    report: bool = typer.Option(True, help="also build figures and docs/RESULTS.md"),
) -> None:
    """Run every query through the full agent graph and score it."""
    from travelplanner.evals.runner import run_eval

    def progress(i, n, row):
        status = "ok " if row["success"] else "ERR"
        typer.echo(
            f"[{i:>3}/{n}] {status} {row['latency_s']:6.2f}s  {row['tool_calls']:>2} tools  {row['query'][:70]}"
        )

    summary = asyncio.run(run_eval(get_settings(), queries, out, limit=limit, progress=progress))
    keys = ["mode", "n_queries", "success_rate", "latency_s", "tool_calls", "grounding_rate", "constraint_rate"]
    typer.echo(json.dumps({k: summary[k] for k in keys}, indent=2))
    if report:
        eval_report(out=out)


@eval_app.command("report")
def eval_report(out: Path = Path("reports"), docs: Path = Path("docs"), readme: Path = Path("README.md")) -> None:
    """Figures, docs/RESULTS.md and the README results table from the last run."""
    from travelplanner.evals.report import run_report

    s = run_report(out, docs, readme)
    typer.echo(f"report written: {len(s['figures'])} figures, docs/RESULTS.md, README block")


if __name__ == "__main__":
    app()
