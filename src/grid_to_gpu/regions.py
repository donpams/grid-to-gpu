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


ANCHORS: dict[str, Anchor] = {
    "Northern Virginia": Anchor("VA", "Loudoun", "51107"),
    "Columbus / New Albany": Anchor("OH", "Licking", "39089"),
    "Atlanta": Anchor("GA", "Douglas", "13097"),
    "Dallas-Fort Worth": Anchor("TX", "Dallas", "48113"),
    "Abilene": Anchor("TX", "Taylor", "48441"),
    "Phoenix": Anchor("AZ", "Maricopa", "04013"),
    "Reno": Anchor("NV", "Storey", "32029"),                    # Tahoe-Reno Industrial Center
    "Eagle Mountain": Anchor("UT", "Utah", "49049"),
    "Council Bluffs / Des Moines": Anchor("IA", "Pottawattamie", "19155"),
    "Omaha": Anchor("NE", "Sarpy", "31153"),
    "Quincy": Anchor("WA", "Grant", "53025"),
    "Hillsboro": Anchor("OR", "Washington", "41067"),
    "Chicago suburbs": Anchor("IL", "DuPage", "17043"),
    "Memphis": Anchor("TN", "Shelby", "47157"),
    "Cheyenne": Anchor("WY", "Laramie", "56021"),
    "Ellendale": Anchor("ND", "Dickey", "38021"),
    "Richland Parish": Anchor("LA", "Richland", "22083"),
    "Mount Pleasant": Anchor("WI", "Racine", "55101"),
    "Western Pennsylvania": Anchor("PA", "Indiana", "42063"),   # Homer City campus
    "Albuquerque area": Anchor("NM", "Valencia", "35061"),      # Los Lunas
}

# Region -> state, used by the state-level loaders.
REGIONS: dict[str, str] = {name: a.state for name, a in ANCHORS.items()}

# Unique states, sorted so API requests and outputs are reproducible.
STATES: list[str] = sorted(set(REGIONS.values()))
