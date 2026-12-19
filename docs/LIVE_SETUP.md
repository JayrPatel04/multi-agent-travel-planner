# Live setup: Gemini, Kiwi.com MCP, Google Places and Google Routes

## 1. Keys

| Service | Key | Where |
|---|---|---|
| Gemini | `GOOGLE_API_KEY` | https://aistudio.google.com/apikey |
| Google Places API (New) + Routes API | `GOOGLE_MAPS_API_KEY` | Google Cloud console: create a project, enable billing, enable **Places API (New)** and **Routes API**, create an API key and restrict it to those two APIs |
| Kiwi.com MCP | none | `https://mcp.kiwi.com` (streamable HTTP) |

## 2. Configure

```bash
cp .env.example .env      # then paste the two keys
```

`.env` switches every backend to live:

```
TRAVEL_LLM_BACKEND=gemini
TRAVEL_FLIGHTS_BACKEND=kiwi
TRAVEL_PLACES_BACKEND=google
TRAVEL_ROUTES_BACKEND=google
```

Backends are independent. For example, Gemini with the real Kiwi server but fixture Places and Routes:
`TRAVEL_PLACES_BACKEND=offline TRAVEL_ROUTES_BACKEND=offline`.

## 3. Run

```bash
travelplanner plan "4 nights from Mumbai to Goa in mid January for 2 adults, beaches and food, budget 80k"
travelplanner serve            # http://localhost:8000, the mode badge shows "Live · gemini-2.5-flash"
```

## 4. Live benchmark

```bash
make eval-live                 # 100 queries; writes reports/, docs/RESULTS.md and the README table
travelplanner eval run --limit 10   # quick sample first
```

The run makes about 100 Gemini planning sessions, around 100 Kiwi searches and roughly 300 Places and
500 Routes requests. Google Maps Platform includes a monthly free usage allowance per API; check current
quotas in the Cloud console before a full run. Then refresh the screenshots with `make screenshots`.

## Notes

* Dates in the benchmark are generated relative to the run date, so every query asks for future travel.
* Pass IATA codes to Kiwi where possible: a city name such as "Goa" can resolve to another airport code. The
  supervisor prompt asks Gemini for IATA codes and the flights agent retries with alternatives.
* Google Places rarely returns hotel prices. Nightly prices come from `priceRange` when present and otherwise
  from a price-level estimate (`LEVEL_NIGHTLY_INR` in `tools/places.py`).
