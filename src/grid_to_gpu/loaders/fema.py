"""Natural-hazard loss rates for each anchor county, from FEMA's National Risk Index (December 2025).

Source: FEMA's public ArcGIS feature service "National Risk Index Counties", the same data as
https://hazards.fema.gov/nri/data-resources (that site is often unreachable from outside the US).
No key needed.

Run:  uv run python -m grid_to_gpu.loaders.fema
Outputs
- data/raw/fema_nri_anchors.json        the service's response, untouched
- data/processed/fema_hazard.csv        one row per region

What it measures
- building_loss_rate_bp: expected annual building loss from all natural hazards, as basis points
  (hundredths of a percent) of the county's building value per year. A rate, not a dollar total:
  Maricopa's total loss is huge because Maricopa is huge, which says nothing about one campus.
  Week 3 multiplies the rate by the campus's own building value.
- building_loss_rate_ex_flood_bp: the same without inland flooding. Flooding dominates most
  counties, but a campus is deliberately sited outside the floodplain, so the county-wide figure
  overstates it. The model uses ex-flood as its base case and the full rate as the bad case.
- top_hazards: the three hazards with the largest share of building loss.

Checks (any failure stops the run)
- the data version is the one this code was written against
- every anchor county is returned exactly once, with the state and county name we expect
- building value is positive, losses are non-negative, and the hazard parts add up to the total
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

from grid_to_gpu.regions import ANCHORS, Anchor

URL = ("https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/"
       "National_Risk_Index_Counties/FeatureServer/0/query")
EXPECTED_VERSION = "December 2025"

# Hazards with a building-loss field. Drought has none (it hits agriculture only).
HAZARDS = {
    "AVLN": "avalanche", "CFLD": "coastal flooding", "CWAV": "cold wave", "ERQK": "earthquake",
    "HAIL": "hail", "HWAV": "heat wave", "HRCN": "hurricane", "ISTM": "ice storm",
    "LNDS": "landslide", "LTNG": "lightning", "IFLD": "inland flooding", "SWND": "strong wind",
    "TRND": "tornado", "TSUN": "tsunami", "VLCN": "volcanic activity", "WFIR": "wildfire",
    "WNTW": "winter weather",
}
BASE_FIELDS = ["STCOFIPS", "STATEABBRV", "COUNTY", "NRI_VER", "BUILDVALUE", "EAL_VALB", "EAL_RATNG"]
FIELDS = BASE_FIELDS + [f"{h}_EALB" for h in HAZARDS]
SUM_TOLERANCE = 0.01  # hazard parts must add up to the total within 1%

RAW_PATH = Path("data/raw/fema_nri_anchors.json")
OUT_PATH = Path("data/processed/fema_hazard.csv")


class FEMADataError(ValueError):
    """The hazard data doesn't look like what the model expects."""


def build_params(anchors: dict[str, Anchor]) -> dict:
    codes = ",".join(f"'{a.fips}'" for a in anchors.values())
    return {"where": f"STCOFIPS IN ({codes})", "outFields": ",".join(FIELDS),
            "returnGeometry": "false", "f": "json"}


def fetch(anchors: dict[str, Anchor] = ANCHORS) -> dict:
    r = requests.get(URL, params=build_params(anchors), timeout=60)
    r.raise_for_status()
    payload = r.json()
    if "error" in payload:  # ArcGIS reports bad queries with HTTP 200 and an error body
        raise FEMADataError(f"ArcGIS error: {payload['error']}")
    return payload


def parse(payload: dict, anchors: dict[str, Anchor] = ANCHORS) -> pd.DataFrame:
    if payload.get("exceededTransferLimit"):
        raise FEMADataError("response was cut off by the server's row limit")
    rows = [f["attributes"] for f in payload.get("features", [])]
    if not rows:
        raise FEMADataError("no counties returned")
    df = pd.DataFrame(rows)

    missing_fields = [c for c in FIELDS if c not in df.columns]
    if missing_fields:
        raise FEMADataError(f"missing fields {missing_fields}")

    versions = set(df["NRI_VER"])
    if versions != {EXPECTED_VERSION}:
        raise FEMADataError(f"data version {versions}, code written for {EXPECTED_VERSION!r}: "
                            "check FEMA's change notes before updating EXPECTED_VERSION")

    counts = df["STCOFIPS"].value_counts()
    dupes = sorted(counts[counts > 1].index)
    if dupes:
        raise FEMADataError(f"counties returned more than once: {dupes}")
    by_fips = df.set_index("STCOFIPS")

    out = []
    for region, a in anchors.items():
        if a.fips not in by_fips.index:
            raise FEMADataError(f"{region}: county {a.fips} not in FEMA data")
        row = by_fips.loc[a.fips]
        if row["STATEABBRV"] != a.state or row["COUNTY"] != a.county:
            raise FEMADataError(f"{region}: FIPS {a.fips} is {row['COUNTY']}, {row['STATEABBRV']} "
                                f"in FEMA data, expected {a.county}, {a.state}")
        value, total = row["BUILDVALUE"], row["EAL_VALB"]
        if not value or value <= 0:
            raise FEMADataError(f"{region}: building value {value}")
        # A hazard that can't happen in a county (tsunami in Iowa) is blank, which means zero loss.
        parts = {h: (row[f"{h}_EALB"] if pd.notna(row[f"{h}_EALB"]) else 0.0) for h in HAZARDS}
        if total < 0 or min(parts.values()) < 0:
            raise FEMADataError(f"{region}: negative expected loss")
        if total > 0 and abs(sum(parts.values()) / total - 1) > SUM_TOLERANCE:
            raise FEMADataError(f"{region}: hazard losses add to {sum(parts.values()):,.0f}, total is {total:,.0f}")

        ranked = sorted(parts.items(), key=lambda kv: kv[1], reverse=True)[:3]
        out.append({
            "region": region,
            "state": a.state,
            "county": a.county,
            "fips": a.fips,
            "nri_version": row["NRI_VER"],
            "building_loss_rate_bp": total / value * 1e4,
            "building_loss_rate_ex_flood_bp": (total - parts["IFLD"]) / value * 1e4,
            "top_hazards": "; ".join(f"{HAZARDS[h]} {v / total:.0%}" for h, v in ranked if v > 0) if total else "",
            "fema_eal_rating": row["EAL_RATNG"],
        })
    return pd.DataFrame(out).sort_values("building_loss_rate_ex_flood_bp").reset_index(drop=True)


def main() -> pd.DataFrame:
    payload = fetch()
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(json.dumps(payload, indent=1))
    df = parse(payload)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(OUT_PATH, index=False)
    print(f"FEMA National Risk Index, {EXPECTED_VERSION}. Expected annual building loss, "
          "basis points of building value per year (lowest ex-flood first):\n")
    show = df[["region", "county", "state", "building_loss_rate_ex_flood_bp", "building_loss_rate_bp", "top_hazards"]]
    print(show.round(1).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
