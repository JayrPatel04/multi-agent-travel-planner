"""Capture the README screenshots from a running server (docs/images/).

pip install -e ".[docs]" && playwright install chromium
travelplanner serve --port 8077 &
python scripts/capture_screenshots.py --url http://localhost:8077
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image
from playwright.sync_api import Page, sync_playwright

PARIS = (
    "Plan a 5-night trip from Mumbai to Paris, 10-15 March 2027, for 2 adults. We love art, museums and food. "
    "Budget ₹4.5 lakh."
)
GOA = "Family of 4 from Delhi to Goa, 12/04/2027 to 16/04/2027, beaches and seafood, relaxed pace, under 1.5 lakh"


def finish(path: Path, width: int = 1600) -> None:
    im = Image.open(path).convert("RGB")
    if im.width > width:
        im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    im.save(path)


def run_plan(page: Page, url: str, query: str) -> None:
    page.goto(url, wait_until="networkidle")
    page.fill("#query", query)
    page.click("#go")
    page.wait_for_selector("#result:not([hidden])", timeout=180_000)
    time.sleep(4)  # map tiles


def clip_between(page: Page, top_sel: str, bottom_sel: str, path: Path, pad: int = 16) -> None:
    a, b = page.locator(top_sel).bounding_box(), page.locator(bottom_sel).bounding_box()
    x = min(a["x"], b["x"]) - pad
    page.screenshot(
        path=str(path),
        full_page=True,
        clip={
            "x": x,
            "y": a["y"] - pad,
            "width": max(a["x"] + a["width"], b["x"] + b["width"]) - x + pad,
            "height": b["y"] + b["height"] - a["y"] + 2 * pad,
        },
    )
    finish(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8077")
    ap.add_argument("--out", default="docs/images")
    ap.add_argument("--chrome", default=None, help="path to a Chrome binary (default: Playwright's Chromium)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1480, "height": 1000}, device_scale_factor=1.5)

        run_plan(page, args.url, PARIS)
        clip_between(page, ".topbar", ".map-card", out / "planner_overview.png", pad=0)
        clip_between(
            page, ".results > #result > section.card:nth-of-type(3)", "#result .grid3", out / "planner_days.png"
        )
        page.locator(".map-card").screenshot(path=str(out / "route_map.png"))
        finish(out / "route_map.png")
        page.locator(".activity").screenshot(path=str(out / "agent_activity.png"))
        finish(out / "agent_activity.png", 900)

        run_plan(page, args.url, GOA)
        clip_between(page, ".topbar", "#result .grid2", out / "planner_goa.png", pad=0)

        page.click("[data-view=evaluation]")
        time.sleep(3)
        page.screenshot(path=str(out / "evaluation.png"), full_page=True)
        finish(out / "evaluation.png")

        page.click("[data-view=architecture]")
        time.sleep(6)
        page.screenshot(path=str(out / "architecture.png"), full_page=True)
        finish(out / "architecture.png")
        browser.close()
    print("saved", sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
