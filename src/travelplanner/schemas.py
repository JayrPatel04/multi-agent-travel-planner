"""Pydantic contracts shared by the agents, the API and the evaluation harness.

Agents never write free text into the itinerary. Worker agents *select* options by id through typed
submit tools, and the itinerary is hydrated from the tool results those ids point to. Every flight,
hotel, attraction and route leg in a plan can therefore be traced back to a Kiwi MCP, Google Places or
Google Routes response, and the evaluation measures exactly that (grounding rate).
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, computed_field

Interest = Literal[
    "history", "museums", "food", "nightlife", "shopping", "nature", "beaches", "art", "architecture", "family"
]
Pace = Literal["relaxed", "moderate", "packed"]
TravelMode = Literal["WALK", "TRANSIT", "DRIVE"]
LodgingTier = Literal["budget", "mid", "luxury"]


# --------------------------------------------------------------------------------------------- request
class TravelRequest(BaseModel):
    """Structured trip request extracted from free text by the supervisor."""

    origin: str | None = Field(None, description="Departure city, e.g. 'Mumbai'. None if no flight is needed")
    origin_iata: str | None = Field(None, description="IATA airport or city code for the origin, e.g. 'BOM'")
    destination: str = Field(..., description="Destination city, e.g. 'Paris'")
    destination_iata: str | None = Field(None, description="IATA airport or city code, e.g. 'CDG' or 'PAR'")
    depart_date: date = Field(..., description="Outbound / check-in date (ISO)")
    return_date: date = Field(..., description="Return / check-out date (ISO)")
    adults: int = Field(1, ge=1, le=9)
    children: int = Field(0, ge=0, le=8)
    budget: float | None = Field(None, gt=0, description="Total trip budget for all travellers, if stated")
    currency: str = Field("INR", min_length=3, max_length=3)
    interests: list[Interest] = Field(default_factory=list)
    pace: Pace = "moderate"
    lodging_tier: LodgingTier | None = None
    travel_mode: TravelMode = "TRANSIT"
    needs_flight: bool = True

    @computed_field
    @property
    def nights(self) -> int:
        return max(1, (self.return_date - self.depart_date).days)

    @computed_field
    @property
    def travellers(self) -> int:
        return self.adults + self.children


class AgentTask(BaseModel):
    agent: Literal["flights", "places", "routes"]
    instructions: str = Field(..., description="Concrete, self-contained instructions for this agent")


class SupervisorPlan(BaseModel):
    """Supervisor output: the parsed request and how the work is split across the worker agents."""

    request: TravelRequest
    tasks: list[AgentTask]
    rationale: str = Field("", description="One or two sentences on how the request was decomposed")


# --------------------------------------------------------------------------------------------- flights
class FlightSegment(BaseModel):
    origin: str
    destination: str
    origin_city: str | None = None
    destination_city: str | None = None
    departure_time: str
    arrival_time: str
    carrier: str
    carrier_name: str | None = None
    flight_number: str | None = None


class FlightLeg(BaseModel):
    route: list[str]
    departure_time: str
    arrival_time: str
    duration_s: int
    stops: int
    segments: list[FlightSegment] = Field(default_factory=list)


class FlightOption(BaseModel):
    id: str
    price: float
    currency: str
    total_duration_s: int
    booking_url: str | None = None
    outbound: FlightLeg
    inbound: FlightLeg | None = None
    checked_bags: int | None = None
    source: str = "kiwi-mcp"

    @property
    def carriers(self) -> list[str]:
        legs = [self.outbound] + ([self.inbound] if self.inbound else [])
        return sorted({s.carrier_name or s.carrier for leg in legs for s in leg.segments})


# ---------------------------------------------------------------------------------------------- places
class Place(BaseModel):
    id: str
    name: str
    category: Literal["lodging", "attraction", "restaurant"]
    lat: float
    lon: float
    address: str | None = None
    rating: float | None = None
    rating_count: int | None = None
    price_level: int | None = Field(None, ge=0, le=4)
    nightly_price: float | None = Field(None, description="Lodging only, per room per night")
    types: list[str] = Field(default_factory=list)
    maps_url: str | None = None
    source: str = "google-places"


class RouteLeg(BaseModel):
    from_id: str
    to_id: str
    mode: TravelMode
    distance_m: int
    duration_s: int
    polyline: str | None = None


class DayPlan(BaseModel):
    day: int
    date: date
    theme: str
    stops: list[str] = Field(description="Ordered place ids visited this day")
    legs: list[RouteLeg] = Field(default_factory=list)

    @computed_field
    @property
    def travel_time_s(self) -> int:
        return sum(leg.duration_s for leg in self.legs)

    @computed_field
    @property
    def distance_m(self) -> int:
        return sum(leg.distance_m for leg in self.legs)


class CostBreakdown(BaseModel):
    currency: str
    flights: float = 0.0
    lodging: float = 0.0
    daily_spend: float = 0.0
    budget: float | None = None

    @computed_field
    @property
    def total(self) -> float:
        return round(self.flights + self.lodging + self.daily_spend, 2)

    @computed_field
    @property
    def within_budget(self) -> bool | None:
        return None if self.budget is None else self.total <= self.budget


class TripNarrative(BaseModel):
    """Synthesizer output."""

    title: str = Field(..., description="Short trip title, e.g. 'Five days of art and food in Paris'")
    summary: str = Field(..., description="Three to four sentences describing the plan")
    highlights: list[str] = Field(default_factory=list, description="Three to five highlights")
    tips: list[str] = Field(default_factory=list, description="Two to four practical tips")


class Itinerary(BaseModel):
    request: TravelRequest
    flight: FlightOption | None = None
    flight_alternatives: list[FlightOption] = Field(default_factory=list)
    lodging: Place | None = None
    lodging_alternatives: list[Place] = Field(default_factory=list)
    places: dict[str, Place] = Field(default_factory=dict, description="All places referenced by the day plans")
    days: list[DayPlan] = Field(default_factory=list)
    cost: CostBreakdown
    narrative: TripNarrative | None = None


# ------------------------------------------------------------------------------------------ telemetry
class TraceEvent(BaseModel):
    t_ms: float = Field(..., description="Milliseconds since the run started")
    agent: str
    kind: Literal["node_start", "node_end", "tool_start", "tool_end", "llm", "info", "error"]
    name: str
    detail: str | None = None
    duration_ms: float | None = None


class RunMetrics(BaseModel):
    latency_s: float
    tool_calls: int
    tool_calls_by_agent: dict[str, int]
    tool_calls_by_tool: dict[str, int]
    api_requests: int
    llm_calls: int
    input_tokens: int = 0
    output_tokens: int = 0
    node_latency_ms: dict[str, float] = Field(default_factory=dict)
    revisions: int = 0
    tool_errors: int = 0


class Grounding(BaseModel):
    """How many itinerary entities trace back to a tool result in this run."""

    entities: int
    grounded: int
    rejected_ids: list[str] = Field(
        default_factory=list, description="Ids an agent selected that no tool returned"
    )

    @computed_field
    @property
    def rate(self) -> float:
        return 1.0 if self.entities == 0 else round(self.grounded / self.entities, 4)


class PlanResponse(BaseModel):
    run_id: str
    query: str
    mode: str
    backends: dict[str, str]
    itinerary: Itinerary | None
    metrics: RunMetrics
    grounding: Grounding
    supervisor: SupervisorPlan | None = None
    trace: list[TraceEvent] = Field(default_factory=list)
    error: str | None = None


class PlanRequestBody(BaseModel):
    query: str = Field(..., min_length=8, max_length=2000)
