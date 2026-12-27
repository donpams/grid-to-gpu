"""Candidate regions for the campus (docs/PLAN.md, locked 2026-11-08).

One place defines the region list so every loader and model uses the same set.

Two levels of geography:
- state: for data that really varies by state or grid (power price, interconnection queue).
- anchor county: for data that varies locally (natural hazards, water). Each region is anchored
  on the county where large data centers are built or planned. County names and FIPS codes are
  checked against FEMA's county file by the hazard loader, so a wrong code fails loudly.
"""

from typing import NamedTuple


class Anchor(NamedTuple):
    state: str
    county: str  # as FEMA's National Risk Index spells it
    fips: str    # 5-digit county FIPS, kept as text so leading zeros survive
    lat: float | None = None  # a representative site point, to 0.01 degree (~1 km)
    lon: float | None = None  # the water loader checks each point falls inside its county


ANCHORS: dict[str, Anchor] = {
    "Northern Virginia": Anchor("VA", "Loudoun", "51107", 39.04, -77.49),           # Ashburn
    "Columbus / New Albany": Anchor("OH", "Licking", "39089", 40.10, -82.70),       # New Albany / Jersey Twp
    "Atlanta": Anchor("GA", "Douglas", "13097", 33.76, -84.66),                     # Lithia Springs
    "Dallas-Fort Worth": Anchor("TX", "Dallas", "48113", 32.90, -96.75),            # Richardson / Garland
    "Abilene": Anchor("TX", "Taylor", "48441", 32.48, -99.75),
    "Phoenix": Anchor("AZ", "Maricopa", "04013", 33.45, -112.07),
    "Reno": Anchor("NV", "Storey", "32029", 39.55, -119.45),                        # Tahoe-Reno Industrial Center
    "Eagle Mountain": Anchor("UT", "Utah", "49049", 40.31, -112.01),
    "Council Bluffs / Des Moines": Anchor("IA", "Pottawattamie", "19155", 41.22, -95.87),
    "Omaha": Anchor("NE", "Sarpy", "31153", 41.15, -96.04),                         # Papillion
    "Quincy": Anchor("WA", "Grant", "53025", 47.23, -119.85),
    "Hillsboro": Anchor("OR", "Washington", "41067", 45.52, -122.99),
    "Chicago suburbs": Anchor("IL", "DuPage", "17043", 41.85, -88.10),
    "Memphis": Anchor("TN", "Shelby", "47157", 35.08, -90.07),
    "Cheyenne": Anchor("WY", "Laramie", "56021", 41.14, -104.82),
    "Ellendale": Anchor("ND", "Dickey", "38021", 46.00, -98.53),
    "Richland Parish": Anchor("LA", "Richland", "22083", 32.46, -91.70),
    "Mount Pleasant": Anchor("WI", "Racine", "55101", 42.70, -87.90),
    "Western Pennsylvania": Anchor("PA", "Indiana", "42063", 40.54, -79.16),       # Homer City campus
    "Albuquerque area": Anchor("NM", "Valencia", "35061", 34.81, -106.73),          # Los Lunas
}

# Region -> state, used by the state-level loaders.
REGIONS: dict[str, str] = {name: a.state for name, a in ANCHORS.items()}

# Unique states, sorted so API requests and outputs are reproducible.
STATES: list[str] = sorted(set(REGIONS.values()))
