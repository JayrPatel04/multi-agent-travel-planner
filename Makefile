.PHONY: help setup test lint serve plan eval eval-live report screenshots docker

help:          ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

setup:         ## install with dev + eval extras
	python -m pip install -e ".[dev]"

test:          ## 47 unit, integration and end-to-end tests (offline)
	python -m pytest

lint:          ## static checks
	ruff check src tests scripts
	ruff format --check src tests scripts

serve:         ## API + web UI on http://localhost:8000
	travelplanner serve --port 8000

plan:          ## plan one example trip in the terminal
	travelplanner plan "5 nights from Mumbai to Paris in March for 2 adults, art and food, budget 4.5 lakh"

eval:          ## 100-query benchmark with the backends configured in .env, then report
	travelplanner eval run

eval-live:     ## same, forcing every live backend (needs GOOGLE_API_KEY and GOOGLE_MAPS_API_KEY)
	TRAVEL_LLM_BACKEND=gemini TRAVEL_FLIGHTS_BACKEND=kiwi TRAVEL_PLACES_BACKEND=google TRAVEL_ROUTES_BACKEND=google travelplanner eval run

report:        ## rebuild figures, docs/RESULTS.md and the README table from the last run
	travelplanner eval report

screenshots:   ## refresh README screenshots (needs: pip install -e ".[docs]" && playwright install chromium)
	travelplanner serve --port 8077 & sleep 6; python scripts/capture_screenshots.py --url http://localhost:8077; kill %1

docker:        ## build and run the container
	docker compose up --build
