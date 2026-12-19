"""Rule-based request parser used by the scripted (offline) supervisor.

In live mode Gemini extracts the request; this parser gives the offline benchmark a deterministic
equivalent and doubles as a reference for parse-accuracy tests.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

from travelplanner.offline.data import AIRPORTS, CITIES, CITY_ALIASES, resolve_airport

MONTHS = {
    m: i
    for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)
}
INTEREST_WORDS = {
    "history": ["history", "historic", "heritage", "forts", "temples", "ancient"],
    "museums": ["museum", "museums", "galleries"],
    "food": ["food", "foodie", "cuisine", "street food", "eat", "restaurants", "markets"],
    "nightlife": ["nightlife", "bars", "clubs", "party", "parties"],
    "shopping": ["shopping", "shop", "markets", "bazaar"],
    "nature": ["nature", "parks", "gardens", "hiking", "outdoors", "waterfalls"],
    "beaches": ["beach", "beaches", "sea", "coast"],
    "art": ["art", "arts", "artsy"],
    "architecture": ["architecture", "landmarks", "skyline", "iconic buildings"],
    "family": ["family-friendly", "kids", "children", "family"],
}
CURRENCY_SYMBOLS = {
    "₹": "INR",
    "rs": "INR",
    "rs.": "INR",
    "inr": "INR",
    "$": "USD",
    "usd": "USD",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "aed": "AED",
    "sgd": "SGD",
}
NO_TRANSIT = {"Goa", "Bali"}

_DATE_PATTERNS = [
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), "dmy"),
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3,9})\.?,?\s*(\d{4})?\b"), "d_mon_y"),
    (re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s*(\d{4})?\b"), "mon_d_y"),
]


def _mk(y: int, m: int, d: int) -> date | None:
    try:
        return date(y, m, d)
    except ValueError:
        return None


def find_dates(text: str, today: date) -> list[tuple[int, date]]:
    found: list[tuple[int, date]] = []
    taken: list[range] = []
    for rx, kind in _DATE_PATTERNS:
        for m in rx.finditer(text):
            if any(m.start() in r for r in taken):
                continue
            d = None
            if kind == "ymd":
                d = _mk(int(m[1]), int(m[2]), int(m[3]))
            elif kind == "dmy":
                d = _mk(int(m[3]), int(m[2]), int(m[1]))
            else:
                day, mon = (m[1], m[2]) if kind == "d_mon_y" else (m[2], m[1])
                mi = MONTHS.get(mon[:3].lower())
                if mi is None:
                    continue
                year = int(m[3]) if m[3] else today.year
                d = _mk(year, mi, int(day))
                if d and not m[3] and d < today:
                    d = _mk(year + 1, mi, int(day))
            if d:
                found.append((m.start(), d))
                taken.append(range(m.start(), m.end()))
    # "15-19 March 2027" style ranges
    for m in re.finditer(r"\b(\d{1,2})\s*(?:-|to|–)\s*(\d{1,2})\s+([A-Za-z]{3,9})\.?,?\s*(\d{4})?", text):
        mi = MONTHS.get(m[3][:3].lower())
        if mi:
            y = int(m[4]) if m[4] else today.year
            a, b = _mk(y, mi, int(m[1])), _mk(y, mi, int(m[2]))
            if a and b:
                return [(m.start(), a), (m.start() + 1, b)]
    return sorted(found)


def find_cities(text: str) -> list[tuple[int, str]]:
    low = text.lower()
    hits = []
    names = {**{c.lower(): c for c in CITIES}, **{k: AIRPORTS[v]["city"] for k, v in CITY_ALIASES.items()}}
    for alias, canonical in sorted(names.items(), key=lambda kv: -len(kv[0])):
        for m in re.finditer(rf"\b{re.escape(alias)}\b", low):
            if not any(m.start() >= s and m.start() < s + len(a) for s, a in [(h[0], h[2]) for h in hits]):
                hits.append((m.start(), canonical, alias))
    return [(pos, city) for pos, city, _ in sorted(hits)]


def parse_amount(num: str, suffix: str | None) -> float:
    v = float(num.replace(",", ""))
    s = (suffix or "").lower()
    return v * (1000 if s in ("k", "thousand") else 100000 if s in ("l", "lakh", "lakhs", "lac") else 1)


def parse_request(text: str, today: date | None = None) -> dict:
    today = today or date.today()
    low = text.lower()

    cities = find_cities(text)
    origin = destination = None
    origin = next(
        (
            c
            for p, c in cities
            if re.search(r"\b(?:from|leaving|departing|flying out of)\s+$", low[max(0, p - 25) : p])
        ),
        None,
    )
    if origin is None and len(cities) >= 2:  # "Delhi to Singapore", "Chennai -> New York"
        for (p1, c1), (p2, _c2) in zip(cities, cities[1:], strict=False):
            if re.search(r"^\s*(?:->|→|to|-)\s*$", low[p1 + len(c1) : p2]):
                origin = c1
                break
    for _, c in cities:
        if c != origin:
            destination = c
            break
    if destination is None and cities:
        destination = cities[0][1]

    dates = find_dates(text, today)
    nights_m = re.search(r"\b(\d{1,2})\s*(?:-|\s)?(nights?|days?)\b", low)
    if len(dates) >= 2:
        depart, ret = dates[0][1], dates[1][1]
    else:
        depart = dates[0][1] if dates else today + timedelta(days=30)
        n = 4
        if nights_m:
            n = int(nights_m[1]) - (1 if nights_m[2].startswith("day") else 0)
        ret = depart + timedelta(days=max(1, n))

    adults, children = 1, 0
    if m := re.search(r"family of (\d)", low):
        total = int(m[1])
        adults, children = 2, max(0, total - 2)
    if (m := re.search(r"(\d)\s+adults?", low)) or (
        m := re.search(r"(\d)\s+(?:people|persons|travellers|travelers|friends of us|of us)", low)
    ):
        adults = int(m[1])
    elif re.search(r"\b(couple|my wife|my husband|my partner|two of us|honeymoon)\b", low):
        adults = 2
    if m := re.search(r"(\d)\s+(?:kids?|children|child)", low):
        children = int(m[1])
    elif re.search(r"\b(a kid|a child|our son|our daughter)\b", low) and children == 0:
        children = 1

    budget, currency = None, None
    m = re.search(
        r"(?:budget|under|within|max(?:imum)?|spend)\D{0,20}?(₹|rs\.?|inr|\$|usd|€|eur|£|gbp|aed|sgd)?\s*"
        r"([\d][\d,]*(?:\.\d+)?)\s*(k|l|lakh|lakhs|lac|thousand)?\s*(₹|rs\.?|inr|\$|usd|€|eur|£|gbp|aed|sgd)?",
        low,
    )
    if m:
        budget = parse_amount(m[2], m[3])
        sym = m[1] or m[4]
        currency = CURRENCY_SYMBOLS.get(sym.strip() if sym else "")
    currency = currency or "INR"

    interests = [
        k for k, words in INTEREST_WORDS.items() if any(re.search(rf"\b{re.escape(w)}\b", low) for w in words)
    ]
    pace = (
        "relaxed"
        if re.search(r"\b(relaxed|slow|laid[- ]back|easy|chill)\b", low)
        else "packed"
        if re.search(r"\b(packed|action[- ]packed|as much as possible|busy|whirlwind)\b", low)
        else "moderate"
    )
    tier = (
        "budget"
        if re.search(r"\b(hostel|cheap|budget (?:hotel|stay)|backpack)", low)
        else "luxury"
        if re.search(r"\b(luxury|5[- ]star|five[- ]star|lavish)\b", low)
        else "mid"
        if re.search(r"\b(mid[- ]range|comfortable|boutique)\b", low)
        else None
    )
    mode = (
        "WALK"
        if re.search(r"\b(walk|walking|on foot)\b", low)
        else "DRIVE"
        if re.search(r"\b(drive|driving|car|rental|cab|taxi)\b", low)
        else "DRIVE"
        if destination in NO_TRANSIT
        else "TRANSIT"
    )
    needs_flight = origin is not None and not re.search(
        r"\b(no flights?|already (?:in|there)|don't need flights)\b", low
    )

    return {
        "origin": origin if needs_flight else None,
        "origin_iata": resolve_airport(origin) if (origin and needs_flight) else None,
        "destination": destination or "Paris",
        "destination_iata": resolve_airport(destination or "Paris"),
        "depart_date": depart.isoformat(),
        "return_date": ret.isoformat(),
        "adults": adults,
        "children": children,
        "budget": budget,
        "currency": currency,
        "interests": interests,
        "pace": pace,
        "lodging_tier": tier,
        "travel_mode": mode,
        "needs_flight": needs_flight,
    }


def today_from_env() -> date:
    return datetime.now().date()
