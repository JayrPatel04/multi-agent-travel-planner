"""Benchmark dataset, scoring and report generation."""

import json
from collections import Counter
from pathlib import Path

from tests.conftest import TODAY
from travelplanner.config import Settings
from travelplanner.evals.dataset import build, render
from travelplanner.evals.report import run_report
from travelplanner.evals.runner import run_eval

ROOT = Path(__file__).resolve().parents[1]


def test_dataset_shape_and_future_dates():
    items = build(100)
    assert len(items) == 100 and len({i["id"] for i in items}) == 100
    assert Counter(i["category"] for i in items)["international"] == 40
    for item in items:
        text, start, end = render(item, TODAY)
        assert start > TODAY and (end - start).days == item["nights"] and "{" not in text


def test_committed_dataset_matches_generator():
    committed = [json.loads(line) for line in (ROOT / "evals/queries.jsonl").read_text().splitlines()]
    assert committed == build(100)


async def test_eval_run_and_report(tmp_path):
    summary = await run_eval(
        Settings(_env_file=None), ROOT / "evals/queries.jsonl", tmp_path, limit=6, today=TODAY
    )
    assert summary["n_queries"] == 6 and summary["success_rate"] == 1.0
    assert summary["tool_calls"]["mean"] > 5 and summary["grounding_rate"] == 1.0
    assert all(v == 1.0 for v in summary["parse_accuracy"].values())
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- RESULTS:START -->\n<!-- RESULTS:END -->\n")
    out = run_report(tmp_path, tmp_path / "docs", readme)
    assert len(out["figures"]) == 6 and (tmp_path / "docs/RESULTS.md").exists()
    assert "Average tool calls per request" in readme.read_text()
