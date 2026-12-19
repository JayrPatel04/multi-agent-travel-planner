"""Offline supervisor parsing across phrasings used in the benchmark."""

from datetime import date

import pytest

from travelplanner.offline.parser import find_dates, parse_request

TODAY = date(2026, 12, 16)


@pytest.mark.parametrize(
    "text,depart,ret",
    [
        ("Paris from 10 March 2027 to 15 March 2027", "2027-03-10", "2027-03-15"),
        ("Paris 2027-03-10 to 2027-03-15", "2027-03-10", "2027-03-15"),
        ("Paris 10/03/2027 - 15/03/2027", "2027-03-10", "2027-03-15"),
        ("Paris March 10, 2027 to March 15, 2027", "2027-03-10", "2027-03-15"),
        ("Paris 10-15 March 2027", "2027-03-10", "2027-03-15"),
    ],
)
def test_date_formats(text, depart, ret):
    r = parse_request(text, TODAY)
    assert (r["depart_date"], r["return_date"]) == (depart, ret)


def test_duration_only_starts_in_a_month():
    r = parse_request("A 5-night trip to Rome", TODAY)
    assert r["depart_date"] == "2027-01-15" and r["return_date"] == "2027-01-20"


@pytest.mark.parametrize(
    "text,origin,dest",
    [
        ("Plan a trip from Mumbai to Paris", "Mumbai", "Paris"),
        ("I want to visit Paris from Ahmedabad", "Ahmedabad", "Paris"),
        ("Delhi to Singapore next spring", "Delhi", "Singapore"),
        ("Need an itinerary: Chennai -> New York", "Chennai", "New York"),
        ("Holiday in Rome? Leaving from Pune on 3 May", "Pune", "Rome"),
    ],
)
def test_origin_destination(text, origin, dest):
    r = parse_request(text, TODAY)
    assert (r["origin"], r["destination"]) == (origin, dest)
    assert r["needs_flight"] is True and r["origin_iata"] and r["destination_iata"]


@pytest.mark.parametrize(
    "text,amount,cur",
    [
        ("Budget ₹4,50,000", 450000, "INR"),
        ("Keep it under 150k INR", 150000, "INR"),
        ("total budget of Rs 2,10,000", 210000, "INR"),
        ("budget 2 lakh", 200000, "INR"),
        ("budget $3,000", 3000, "USD"),
    ],
)
def test_budgets(text, amount, cur):
    r = parse_request(f"Trip to Goa from Mumbai. {text}", TODAY)
    assert r["budget"] == amount and r["currency"] == cur


@pytest.mark.parametrize(
    "text,adults,children",
    [
        ("for a family of 4", 2, 2),
        ("3 adults", 3, 0),
        ("my partner and me (2 adults)", 2, 0),
        ("solo, 1 adult", 1, 0),
        ("2 adults with 1 kid", 2, 1),
    ],
)
def test_travellers(text, adults, children):
    r = parse_request(f"Trip to Goa from Mumbai {text}", TODAY)
    assert (r["adults"], r["children"]) == (adults, children)


def test_preferences_and_modes():
    r = parse_request("Relaxed beach holiday in Bali from Chennai, luxury stay, we love food and nature", TODAY)
    assert r["pace"] == "relaxed" and r["lodging_tier"] == "luxury"
    assert set(r["interests"]) >= {"beaches", "food", "nature"}
    assert r["travel_mode"] == "DRIVE"  # Bali has no practical public transit
    assert parse_request("Paris on foot, walking tour", TODAY)["travel_mode"] == "WALK"


def test_no_flight_needed():
    r = parse_request("We are already in Jaipur, plan 3 days of forts", TODAY)
    assert r["needs_flight"] is False and r["origin"] is None


def test_find_dates_rolls_to_next_year_without_year():
    assert find_dates("on 3 March", TODAY)[0][1] == date(2027, 3, 3)
