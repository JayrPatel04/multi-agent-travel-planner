"""Builds the 100-query evaluation set (evals/queries.jsonl).

Queries are written in varied natural phrasings (date formats, budget styles, traveller descriptions)
and each carries ground-truth slots. Dates are stored as offsets from the run date and rendered at run
time, so the benchmark never asks for flights in the past.
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

INDIAN_ORIGINS = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Kolkata", "Ahmedabad", "Pune"]
INTL = ["Paris", "London", "Rome", "Barcelona", "Tokyo", "New York", "Singapore", "Dubai", "Bangkok"]
INTEREST_PHRASES = {
    "history": "history",
    "museums": "museums",
    "food": "food",
    "nightlife": "nightlife",
    "shopping": "shopping",
    "nature": "nature",
    "beaches": "beaches",
    "art": "art",
    "architecture": "architecture",
}
MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

TEMPLATES = [
    "Plan a {n}-night trip from {o} to {d} from {start} to {end} for {who}. We love {ints}.{budget}",
    "{who_cap} flying {o} to {d}, {start} to {end}, interested in {ints}, {pace} pace.{budget}",
    "I want to visit {d} from {o} between {start} and {end} with {who}. Focus on {ints}.{budget}",
    "Need an itinerary: {o} -> {d}, dates {start} - {end}, {who}, {ints}.{budget} {stay}",
    "Can you organise {who} a {pace} holiday in {d}? Leaving from {o} on {start}, back {end}. Into {ints}.{budget}",
    "Trip to {d} from {o} {start} to {end}. {who_cap}. Must include {ints}.{budget} {stay}",
]


def _fmt(d: date, style: int) -> str:
    return [
        d.strftime("%d %B %Y"),
        d.isoformat(),
        d.strftime("%d/%m/%Y"),
        f"{MONTH_NAMES[d.month - 1]} {d.day}, {d.year}",
    ][style]


def _who(rng: random.Random, kind: str) -> tuple[str, int, int]:
    if kind == "family":
        k = rng.choice([1, 2])
        return f"a family of {2 + k}", 2, k
    if kind == "couple":
        return rng.choice(["my partner and me (2 adults)", "a couple, 2 adults", "2 adults"]), 2, 0
    if kind == "group":
        n = rng.choice([3, 4])
        return f"{n} adults", n, 0
    return rng.choice(["1 adult, solo", "just me, 1 adult"]), 1, 0


def build(n: int = 100, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    plan = (
        ["international"] * 40
        + ["domestic"] * 20
        + ["beach"] * 15
        + ["family"] * 10
        + ["tight_budget"] * 10
        + ["walking"] * 5
    )[:n]
    out = []
    for i, cat in enumerate(plan):
        o = rng.choice(INDIAN_ORIGINS)
        if cat == "international" or cat == "walking":
            d = rng.choice(["Paris", "Rome", "Barcelona", "London"] if cat == "walking" else INTL)
        elif cat == "domestic":
            d = rng.choice(["Goa", "Jaipur"])
        elif cat == "beach":
            d = rng.choice(["Bali", "Goa"])
        else:
            d = rng.choice(INTL + ["Goa", "Jaipur", "Bali"])
        if d == "Goa" and o == "Goa":
            o = "Mumbai"
        nights = rng.choice([3, 4, 5, 6] if d not in ("Goa", "Jaipur") else [2, 3, 4])
        offset = rng.randint(30, 150)
        who_kind = "family" if cat == "family" else rng.choice(["solo", "couple", "couple", "group"])
        who, adults, children = _who(rng, who_kind)
        pool = ["beaches", "food", "nightlife", "nature"] if cat == "beach" else list(INTEREST_PHRASES)
        interests = sorted(rng.sample(pool, k=rng.choice([1, 2, 3])))
        pace = rng.choice(["relaxed", "moderate", "packed"])
        budget = None
        currency = "INR"
        if cat == "tight_budget" or rng.random() < 0.6:
            per_head = {
                "Goa": 22000,
                "Jaipur": 20000,
                "Bali": 70000,
                "Bangkok": 65000,
                "Dubai": 90000,
                "Singapore": 110000,
                "Tokyo": 160000,
                "New York": 210000,
            }.get(d, 150000)
            factor = rng.uniform(0.75, 0.95) if cat == "tight_budget" else rng.uniform(1.2, 1.8)
            budget = round(per_head * (adults + 0.7 * children) * factor * (nights / 4) ** 0.5, -3)
        style = rng.randint(0, 3)
        tmpl = TEMPLATES[i % len(TEMPLATES)]
        budget_txt = ""
        if budget:
            budget_txt = rng.choice(
                [
                    f" Budget ₹{budget:,.0f}.",
                    f" Keep it under {budget / 1000:.0f}k INR.",
                    f" Total budget of Rs {budget:,.0f}.",
                ]
            )
        stay = rng.choice(
            ["", "", "Prefer a budget hotel.", "A luxury stay would be nice.", "Mid-range hotel please."]
        )
        tier = (
            "budget"
            if "budget hotel" in stay
            else "luxury"
            if "luxury" in stay
            else "mid"
            if "Mid-range" in stay
            else None
        )
        if cat == "walking":
            interests_txt = " and ".join(interests) + ", and we like to explore on foot"
        else:
            interests_txt = ", ".join(interests[:-1]) + (" and " if len(interests) > 1 else "") + interests[-1]
        text = tmpl.format(
            n=nights,
            o=o,
            d=d,
            start="{START}",
            end="{END}",
            who=who,
            who_cap=who[0].upper() + who[1:],
            ints=interests_txt,
            pace=pace,
            budget=budget_txt,
            stay=stay,
        ).strip()
        out.append(
            {
                "id": f"q{i + 1:03d}",
                "category": cat,
                "template": text,
                "date_style": style,
                "depart_offset_days": offset,
                "nights": nights,
                "gold": {
                    "origin": o,
                    "destination": d,
                    "adults": adults,
                    "children": children,
                    "budget": budget,
                    "currency": currency,
                    "interests": interests,
                    "pace": pace if "{pace}" in tmpl else None,
                    "lodging_tier": tier,
                    "travel_mode": "WALK" if cat == "walking" else None,
                    "needs_flight": True,
                },
            }
        )
    return out


def render(item: dict, today: date) -> tuple[str, date, date]:
    start = today + timedelta(days=item["depart_offset_days"])
    end = start + timedelta(days=item["nights"])
    style = item["date_style"]
    text = item["template"].replace("{START}", _fmt(start, style)).replace("{END}", _fmt(end, style))
    return text, start, end


def write(path: Path, n: int = 100, seed: int = 7) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in build(n, seed)) + "\n")
    return path


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
