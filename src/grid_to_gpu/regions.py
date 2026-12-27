"""Candidate regions for the campus (docs/PLAN.md, locked 2026-11-08).

One place defines the region list so every loader and model uses the same set.
Each region maps to the state whose data stands in for it. State-level data is
a proxy for a metro area; that limitation is stated in the README.
"""

REGIONS: dict[str, str] = {
    "Northern Virginia": "VA",
    "Columbus / New Albany": "OH",
    "Atlanta": "GA",
    "Dallas-Fort Worth": "TX",
    "Abilene": "TX",
    "Phoenix": "AZ",
    "Reno": "NV",
    "Eagle Mountain": "UT",
    "Council Bluffs / Des Moines": "IA",
    "Omaha": "NE",
    "Quincy": "WA",
    "Hillsboro": "OR",
    "Chicago suburbs": "IL",
    "Memphis": "TN",
    "Cheyenne": "WY",
    "Ellendale": "ND",
    "Richland Parish": "LA",
    "Mount Pleasant": "WI",
    "Western Pennsylvania": "PA",
    "Albuquerque area": "NM",
}

# Unique states, sorted so API requests and outputs are reproducible.
STATES: list[str] = sorted(set(REGIONS.values()))
