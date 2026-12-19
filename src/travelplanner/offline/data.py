"""Offline fixture data for the deterministic benchmark, tests and keyless demos.

* Airports: real IATA codes and coordinates.
* Attractions: real landmarks with approximate coordinates and interest tags.
* Lodging and restaurants: fictional sample entries generated around each city centre, with prices
  scaled by a city cost index. They exist only to exercise the pipeline without API keys.
"""

from __future__ import annotations

import hashlib
import math

AIRPORTS: dict[str, dict] = {
    # India
    "BOM": {"city": "Mumbai", "name": "Chhatrapati Shivaji Maharaj International", "lat": 19.0896, "lon": 72.8656},
    "DEL": {"city": "Delhi", "name": "Indira Gandhi International", "lat": 28.5562, "lon": 77.1000},
    "BLR": {"city": "Bengaluru", "name": "Kempegowda International", "lat": 13.1986, "lon": 77.7066},
    "MAA": {"city": "Chennai", "name": "Chennai International", "lat": 12.9941, "lon": 80.1709},
    "HYD": {"city": "Hyderabad", "name": "Rajiv Gandhi International", "lat": 17.2403, "lon": 78.4294},
    "CCU": {"city": "Kolkata", "name": "Netaji Subhas Chandra Bose International", "lat": 22.6547, "lon": 88.4467},
    "AMD": {"city": "Ahmedabad", "name": "Sardar Vallabhbhai Patel International", "lat": 23.0734, "lon": 72.6266},
    "PNQ": {"city": "Pune", "name": "Pune International", "lat": 18.5821, "lon": 73.9197},
    "COK": {"city": "Kochi", "name": "Cochin International", "lat": 10.1520, "lon": 76.4019},
    "GOI": {"city": "Goa", "name": "Dabolim", "lat": 15.3808, "lon": 73.8314},
    "JAI": {"city": "Jaipur", "name": "Jaipur International", "lat": 26.8242, "lon": 75.8122},
    # international
    "CDG": {"city": "Paris", "name": "Paris Charles de Gaulle", "lat": 49.0097, "lon": 2.5479},
    "LHR": {"city": "London", "name": "London Heathrow", "lat": 51.4700, "lon": -0.4543},
    "FCO": {"city": "Rome", "name": "Rome Fiumicino", "lat": 41.8003, "lon": 12.2389},
    "BCN": {"city": "Barcelona", "name": "Barcelona El Prat", "lat": 41.2974, "lon": 2.0833},
    "DXB": {"city": "Dubai", "name": "Dubai International", "lat": 25.2532, "lon": 55.3657},
    "SIN": {"city": "Singapore", "name": "Singapore Changi", "lat": 1.3644, "lon": 103.9915},
    "BKK": {"city": "Bangkok", "name": "Suvarnabhumi", "lat": 13.6900, "lon": 100.7501},
    "HND": {"city": "Tokyo", "name": "Tokyo Haneda", "lat": 35.5494, "lon": 139.7798},
    "DPS": {"city": "Bali", "name": "Ngurah Rai International", "lat": -8.7482, "lon": 115.1670},
    "JFK": {"city": "New York", "name": "John F. Kennedy International", "lat": 40.6413, "lon": -73.7781},
    # hubs used for connections
    "DOH": {"city": "Doha", "name": "Hamad International", "lat": 25.2731, "lon": 51.6081},
    "AUH": {"city": "Abu Dhabi", "name": "Zayed International", "lat": 24.4330, "lon": 54.6511},
    "FRA": {"city": "Frankfurt", "name": "Frankfurt am Main", "lat": 50.0379, "lon": 8.5622},
    "IST": {"city": "Istanbul", "name": "Istanbul Airport", "lat": 41.2753, "lon": 28.7519},
}

CITY_ALIASES = {
    "bombay": "BOM",
    "mumbai": "BOM",
    "new delhi": "DEL",
    "delhi": "DEL",
    "bangalore": "BLR",
    "bengaluru": "BLR",
    "chennai": "MAA",
    "madras": "MAA",
    "hyderabad": "HYD",
    "kolkata": "CCU",
    "calcutta": "CCU",
    "ahmedabad": "AMD",
    "pune": "PNQ",
    "kochi": "COK",
    "cochin": "COK",
    "goa": "GOI",
    "jaipur": "JAI",
    "paris": "CDG",
    "london": "LHR",
    "rome": "FCO",
    "barcelona": "BCN",
    "dubai": "DXB",
    "singapore": "SIN",
    "bangkok": "BKK",
    "tokyo": "HND",
    "bali": "DPS",
    "denpasar": "DPS",
    "new york": "JFK",
    "nyc": "JFK",
    "doha": "DOH",
    "abu dhabi": "AUH",
    "frankfurt": "FRA",
    "istanbul": "IST",
}

CARRIERS = {
    "AI": "Air India",
    "6E": "IndiGo",
    "EK": "Emirates",
    "QR": "Qatar Airways",
    "EY": "Etihad Airways",
    "LH": "Lufthansa",
    "AF": "Air France",
    "BA": "British Airways",
    "SQ": "Singapore Airlines",
    "TG": "Thai Airways",
    "JL": "Japan Airlines",
    "AK": "AirAsia",
    "TK": "Turkish Airlines",
}
HUB_CARRIER = {"DXB": "EK", "DOH": "QR", "AUH": "EY", "FRA": "LH", "IST": "TK", "SIN": "SQ", "BKK": "TG"}

# city: centre, cost index, attractions (name, lat, lon, tags)
CITIES: dict[str, dict] = {
    "Paris": {
        "iata": "CDG",
        "center": (48.8566, 2.3522),
        "cost": 1.6,
        "attractions": [
            ("Eiffel Tower", 48.8584, 2.2945, ["architecture", "history"]),
            ("Louvre Museum", 48.8606, 2.3376, ["museums", "art"]),
            ("Musee d'Orsay", 48.8600, 2.3266, ["museums", "art"]),
            ("Notre-Dame Cathedral", 48.8530, 2.3499, ["history", "architecture"]),
            ("Sacre-Coeur Basilica", 48.8867, 2.3431, ["architecture"]),
            ("Arc de Triomphe", 48.8738, 2.2950, ["history"]),
            ("Le Marais", 48.8590, 2.3620, ["food", "shopping"]),
            ("Jardin du Luxembourg", 48.8462, 2.3372, ["nature", "family"]),
            ("Sainte-Chapelle", 48.8554, 2.3450, ["history", "art"]),
            ("Centre Pompidou", 48.8607, 2.3522, ["art", "museums"]),
            ("Galeries Lafayette", 48.8738, 2.3320, ["shopping"]),
            ("Canal Saint-Martin", 48.8710, 2.3650, ["nightlife", "food"]),
        ],
    },
    "London": {
        "iata": "LHR",
        "center": (51.5074, -0.1278),
        "cost": 1.7,
        "attractions": [
            ("British Museum", 51.5194, -0.1270, ["museums", "history"]),
            ("Tower of London", 51.5081, -0.0759, ["history"]),
            ("Westminster Abbey", 51.4993, -0.1273, ["history", "architecture"]),
            ("National Gallery", 51.5089, -0.1283, ["art", "museums"]),
            ("Borough Market", 51.5055, -0.0910, ["food"]),
            ("Tate Modern", 51.5076, -0.0994, ["art"]),
            ("Hyde Park", 51.5073, -0.1657, ["nature", "family"]),
            ("Camden Market", 51.5413, -0.1466, ["shopping", "nightlife"]),
            ("Natural History Museum", 51.4967, -0.1764, ["museums", "family"]),
            ("Covent Garden", 51.5117, -0.1240, ["shopping", "food"]),
            ("Shoreditch", 51.5265, -0.0780, ["nightlife"]),
            ("Greenwich Park", 51.4769, -0.0005, ["nature"]),
        ],
    },
    "Rome": {
        "iata": "FCO",
        "center": (41.9028, 12.4964),
        "cost": 1.3,
        "attractions": [
            ("Colosseum", 41.8902, 12.4922, ["history"]),
            ("Roman Forum", 41.8925, 12.4853, ["history"]),
            ("Pantheon", 41.8986, 12.4769, ["architecture", "history"]),
            ("Trevi Fountain", 41.9009, 12.4833, ["architecture"]),
            ("Vatican Museums", 41.9065, 12.4536, ["museums", "art"]),
            ("St. Peter's Basilica", 41.9022, 12.4539, ["architecture", "history"]),
            ("Trastevere", 41.8897, 12.4700, ["food", "nightlife"]),
            ("Villa Borghese", 41.9142, 12.4922, ["nature", "art"]),
            ("Piazza Navona", 41.8992, 12.4731, ["architecture"]),
            ("Campo de' Fiori", 41.8956, 12.4722, ["food"]),
            ("Spanish Steps", 41.9058, 12.4823, ["shopping"]),
        ],
    },
    "Barcelona": {
        "iata": "BCN",
        "center": (41.3874, 2.1686),
        "cost": 1.2,
        "attractions": [
            ("Sagrada Familia", 41.4036, 2.1744, ["architecture"]),
            ("Park Guell", 41.4145, 2.1527, ["architecture", "nature"]),
            ("Casa Batllo", 41.3916, 2.1649, ["architecture", "art"]),
            ("Gothic Quarter", 41.3833, 2.1777, ["history"]),
            ("La Boqueria", 41.3817, 2.1717, ["food"]),
            ("Barceloneta Beach", 41.3784, 2.1925, ["beaches"]),
            ("Picasso Museum", 41.3852, 2.1810, ["museums", "art"]),
            ("Montjuic", 41.3635, 2.1650, ["nature", "family"]),
            ("El Born", 41.3851, 2.1834, ["nightlife", "food"]),
            ("Passeig de Gracia", 41.3917, 2.1649, ["shopping"]),
            ("Camp Nou", 41.3809, 2.1228, ["family"]),
        ],
    },
    "Dubai": {
        "iata": "DXB",
        "center": (25.2048, 55.2708),
        "cost": 1.3,
        "attractions": [
            ("Burj Khalifa", 25.1972, 55.2744, ["architecture"]),
            ("The Dubai Mall", 25.1985, 55.2796, ["shopping", "family"]),
            ("Al Fahidi Historical Neighbourhood", 25.2637, 55.2972, ["history"]),
            ("Jumeirah Beach", 25.2040, 55.2410, ["beaches"]),
            ("Palm Jumeirah", 25.1124, 55.1390, ["beaches"]),
            ("Gold Souk", 25.2697, 55.2963, ["shopping"]),
            ("Dubai Marina", 25.0805, 55.1403, ["nightlife", "food"]),
            ("Museum of the Future", 25.2192, 55.2817, ["museums"]),
            ("Dubai Frame", 25.2352, 55.3004, ["architecture"]),
            ("Dubai Miracle Garden", 25.0600, 55.2440, ["nature", "family"]),
        ],
    },
    "Singapore": {
        "iata": "SIN",
        "center": (1.2903, 103.8519),
        "cost": 1.5,
        "attractions": [
            ("Gardens by the Bay", 1.2816, 103.8636, ["nature"]),
            ("Marina Bay Sands SkyPark", 1.2834, 103.8607, ["architecture"]),
            ("Sentosa Island", 1.2494, 103.8303, ["beaches", "family"]),
            ("Chinatown", 1.2836, 103.8443, ["food", "history"]),
            ("Little India", 1.3066, 103.8518, ["food", "shopping"]),
            ("Singapore Botanic Gardens", 1.3138, 103.8159, ["nature"]),
            ("National Gallery Singapore", 1.2905, 103.8515, ["art", "museums"]),
            ("Clarke Quay", 1.2906, 103.8465, ["nightlife"]),
            ("Orchard Road", 1.3048, 103.8318, ["shopping"]),
            ("Singapore Zoo", 1.4043, 103.7930, ["family", "nature"]),
            ("Lau Pa Sat", 1.2806, 103.8504, ["food"]),
        ],
    },
    "Bangkok": {
        "iata": "BKK",
        "center": (13.7563, 100.5018),
        "cost": 0.6,
        "attractions": [
            ("Grand Palace", 13.7500, 100.4913, ["history"]),
            ("Wat Pho", 13.7465, 100.4927, ["history"]),
            ("Wat Arun", 13.7437, 100.4889, ["architecture"]),
            ("Chatuchak Weekend Market", 13.7999, 100.5500, ["shopping"]),
            ("Yaowarat Chinatown", 13.7408, 100.5085, ["food"]),
            ("Lumphini Park", 13.7314, 100.5414, ["nature"]),
            ("Jim Thompson House", 13.7492, 100.5283, ["museums", "art"]),
            ("Khao San Road", 13.7590, 100.4974, ["nightlife"]),
            ("ICONSIAM", 13.7266, 100.5106, ["shopping"]),
            ("Asiatique The Riverfront", 13.7044, 100.5030, ["nightlife", "food"]),
        ],
    },
    "Tokyo": {
        "iata": "HND",
        "center": (35.6812, 139.7671),
        "cost": 1.4,
        "attractions": [
            ("Senso-ji Temple", 35.7148, 139.7967, ["history"]),
            ("Meiji Jingu", 35.6764, 139.6993, ["history", "nature"]),
            ("Shibuya Crossing", 35.6595, 139.7005, ["nightlife", "shopping"]),
            ("Tokyo National Museum", 35.7188, 139.7765, ["museums"]),
            ("teamLab Planets", 35.6491, 139.7897, ["art", "family"]),
            ("Tsukiji Outer Market", 35.6655, 139.7707, ["food"]),
            ("Shinjuku Gyoen", 35.6852, 139.7100, ["nature"]),
            ("Akihabara", 35.6984, 139.7731, ["shopping"]),
            ("Tokyo Skytree", 35.7101, 139.8107, ["architecture", "family"]),
            ("Ginza", 35.6717, 139.7650, ["shopping"]),
            ("Golden Gai", 35.6938, 139.7046, ["nightlife"]),
        ],
    },
    "Bali": {
        "iata": "DPS",
        "center": (-8.6500, 115.2167),
        "cost": 0.6,
        "attractions": [
            ("Uluwatu Temple", -8.8291, 115.0849, ["history"]),
            ("Tegallalang Rice Terraces", -8.4318, 115.2791, ["nature"]),
            ("Sacred Monkey Forest Sanctuary", -8.5188, 115.2585, ["nature", "family"]),
            ("Tanah Lot", -8.6212, 115.0868, ["history"]),
            ("Seminyak Beach", -8.6913, 115.1567, ["beaches"]),
            ("Ubud Art Market", -8.5069, 115.2625, ["shopping", "art"]),
            ("Tirta Empul", -8.4152, 115.3155, ["history"]),
            ("Nusa Dua Beach", -8.8007, 115.2343, ["beaches"]),
            ("Kuta Beach", -8.7184, 115.1686, ["beaches", "nightlife"]),
            ("Jimbaran Bay", -8.7790, 115.1650, ["food"]),
        ],
    },
    "Goa": {
        "iata": "GOI",
        "center": (15.4909, 73.8278),
        "cost": 0.5,
        "attractions": [
            ("Baga Beach", 15.5553, 73.7517, ["beaches", "nightlife"]),
            ("Calangute Beach", 15.5439, 73.7553, ["beaches"]),
            ("Fort Aguada", 15.4925, 73.7737, ["history"]),
            ("Basilica of Bom Jesus", 15.5009, 73.9116, ["history", "architecture"]),
            ("Anjuna Flea Market", 15.5733, 73.7400, ["shopping"]),
            ("Fontainhas Latin Quarter", 15.4970, 73.8310, ["architecture", "food"]),
            ("Chapora Fort", 15.6060, 73.7366, ["history"]),
            ("Palolem Beach", 15.0100, 74.0232, ["beaches"]),
            ("Dona Paula Viewpoint", 15.4549, 73.8040, ["nature"]),
            ("Dudhsagar Falls", 15.3144, 74.3143, ["nature"]),
        ],
    },
    "Jaipur": {
        "iata": "JAI",
        "center": (26.9124, 75.7873),
        "cost": 0.45,
        "attractions": [
            ("Amber Fort", 26.9855, 75.8513, ["history"]),
            ("Hawa Mahal", 26.9239, 75.8267, ["architecture"]),
            ("City Palace", 26.9258, 75.8237, ["history", "museums"]),
            ("Jantar Mantar", 26.9248, 75.8246, ["history"]),
            ("Nahargarh Fort", 26.9373, 75.8155, ["history", "nature"]),
            ("Albert Hall Museum", 26.9116, 75.8195, ["museums"]),
            ("Johari Bazaar", 26.9196, 75.8270, ["shopping"]),
            ("Jal Mahal", 26.9535, 75.8462, ["architecture"]),
            ("Chokhi Dhani", 26.7686, 75.8358, ["food", "family"]),
            ("Patrika Gate", 26.8418, 75.8030, ["architecture"]),
        ],
    },
    "New York": {
        "iata": "JFK",
        "center": (40.7549, -73.9840),
        "cost": 1.9,
        "attractions": [
            ("Central Park", 40.7829, -73.9654, ["nature", "family"]),
            ("The Metropolitan Museum of Art", 40.7794, -73.9632, ["museums", "art"]),
            ("Statue of Liberty", 40.6892, -74.0445, ["history"]),
            ("Times Square", 40.7580, -73.9855, ["nightlife", "shopping"]),
            ("Brooklyn Bridge", 40.7061, -73.9969, ["architecture"]),
            ("Museum of Modern Art", 40.7614, -73.9776, ["art"]),
            ("The High Line", 40.7480, -74.0048, ["nature"]),
            ("Chelsea Market", 40.7424, -74.0061, ["food"]),
            ("Empire State Building", 40.7484, -73.9857, ["architecture"]),
            ("American Museum of Natural History", 40.7813, -73.9740, ["museums", "family"]),
            ("9/11 Memorial & Museum", 40.7115, -74.0134, ["history"]),
            ("SoHo", 40.7233, -74.0030, ["shopping"]),
        ],
    },
}

# approximate FX: 1 INR = x units (offline only; live flight prices come back in the requested currency)
FX_PER_INR = {"INR": 1.0, "USD": 0.0118, "EUR": 0.0108, "GBP": 0.0093, "AED": 0.0434, "SGD": 0.0158, "JPY": 1.78}

LODGING_BASE_INR = {"budget": 3200, "mid": 7800, "luxury": 19500}
DAILY_SPEND_INR = 2800  # food, local transport and entry fees per traveller per day at cost index 1.0

_HOTEL_NAMES = {
    "budget": ["{c} Backpackers Inn", "Urban Nest Hostel {c}", "Citylight Budget Rooms"],
    "mid": ["{c} Central Suites", "The Courtyard Residency", "Riverside Boutique Stay"],
    "luxury": ["Grand {c} Palace Hotel", "The Meridian Collection {c}", "Skyline Signature Hotel"],
}
_RESTAURANTS = [
    ("{c} Kitchen House", ["restaurant"], 2),
    ("Street Bites Collective", ["street_food"], 1),
    ("The Spice Route", ["restaurant"], 2),
    ("Harbour Table", ["seafood_restaurant"], 3),
    ("Garden Cafe {c}", ["cafe"], 1),
    ("Atelier Fine Dining", ["fine_dining_restaurant"], 4),
]


def _h(*parts) -> float:
    """Deterministic pseudo-random number in [0, 1) from the inputs."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _offset(lat: float, lon: float, km: float, angle_deg: float) -> tuple[float, float]:
    dlat = km / 111.0 * math.cos(math.radians(angle_deg))
    dlon = km / (111.0 * math.cos(math.radians(lat))) * math.sin(math.radians(angle_deg))
    return round(lat + dlat, 6), round(lon + dlon, 6)


def city_key(name: str) -> str | None:
    n = name.strip().lower()
    for city in CITIES:
        if city.lower() == n:
            return city
    code = CITY_ALIASES.get(n) or (n.upper() if n.upper() in AIRPORTS else None)
    if code:
        return next((c for c, d in CITIES.items() if d["iata"] == code), None)
    return None


def resolve_airport(text: str) -> str | None:
    t = text.strip()
    if t.upper() in AIRPORTS:
        return t.upper()
    return CITY_ALIASES.get(t.lower())


def build_places(city: str) -> list[dict]:
    """All fixture places for a city in a Google-Places-like flat dict form."""
    data = CITIES[city]
    clat, clon = data["center"]
    slug = city.lower().replace(" ", "-")
    out = []
    for i, (name, lat, lon, tags) in enumerate(data["attractions"]):
        out.append(
            {
                "id": f"off-{slug}-a{i:02d}",
                "name": name,
                "category": "attraction",
                "lat": lat,
                "lon": lon,
                "rating": round(4.3 + 0.6 * _h(city, name), 1),
                "rating_count": int(2000 + 90000 * _h(name, "n")),
                "types": ["tourist_attraction", *tags],
                "price_level": None,
                "address": f"{name}, {city}",
            }
        )
    for tier, names in _HOTEL_NAMES.items():
        for j, tmpl in enumerate(names):
            name = tmpl.format(c=city)
            lat, lon = _offset(clat, clon, 0.4 + 2.2 * _h(city, name), 360 * _h(name, "a"))
            price = LODGING_BASE_INR[tier] * data["cost"] * (0.85 + 0.35 * _h(name, "p"))
            out.append(
                {
                    "id": f"off-{slug}-h{tier[0]}{j}",
                    "name": name,
                    "category": "lodging",
                    "lat": lat,
                    "lon": lon,
                    "rating": round({"budget": 3.9, "mid": 4.2, "luxury": 4.5}[tier] + 0.4 * _h(name, "r"), 1),
                    "rating_count": int(300 + 6000 * _h(name, "c")),
                    "types": ["lodging", tier],
                    "price_level": {"budget": 1, "mid": 2, "luxury": 4}[tier],
                    "nightly_price_inr": round(price, -1),
                    "address": f"{name}, {city}",
                }
            )
    for k, (tmpl, types, level) in enumerate(_RESTAURANTS):
        name = tmpl.format(c=city)
        lat, lon = _offset(clat, clon, 0.3 + 2.5 * _h(city, name), 360 * _h(name, "b"))
        out.append(
            {
                "id": f"off-{slug}-r{k}",
                "name": name,
                "category": "restaurant",
                "lat": lat,
                "lon": lon,
                "rating": round(4.0 + 0.8 * _h(name, "q"), 1),
                "rating_count": int(150 + 4000 * _h(name, "k")),
                "types": ["restaurant", *types],
                "price_level": level,
                "address": f"{name}, {city}",
            }
        )
    return out


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))
