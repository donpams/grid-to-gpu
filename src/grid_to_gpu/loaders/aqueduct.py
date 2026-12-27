"""Water stress at each anchor site, from WRI Aqueduct 4.0 (baseline and 2050).

Source: WRI Aqueduct 4.0 (https://www.wri.org/aqueduct, CC BY 4.0, credit World Resources Institute),
served by Esri's public "Aqueduct 4.0 Water Risk" feature service. No key needed.

Run:  uv run python -m grid_to_gpu.loaders.aqueduct
Outputs
- data/raw/aqueduct_sites.json          the service's answers, untouched
- data/processed/aqueduct_water.csv     one row per region

What it measures
- Baseline water stress: water withdrawals as a share of renewable supply in the site's river
  sub-basin (HydroBASINS level 6). Score 0-5; 4+ means "extremely high" (>80%).
- 2050 water stress under WRI's business-as-usual scenario, because the campus runs 20+ years.
- needs_waterless_cooling: extremely high stress now or in 2050. Per the issue tree this is not a
  knock-out: it means the design assumes closed-loop or dry cooling, which Week 3 prices as
  higher capex and a worse PUE.

Checks (any failure stops the run)
- each site point lies inside its anchor county (asked of FEMA's county map)
- each point falls in exactly one basin, and the baseline and 2050 layers agree on which
- scores are within 0-5 and labels are present
- Aqueduct's 9999 placeholder (ratio undefined, e.g. arid basins with almost no local runoff)
  is never treated as a number: the raw value becomes blank and the row is flagged
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import requests

from grid_to_gpu.regions import ANCHORS, Anchor

AQUEDUCT = "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/aqueduct_water_risk/FeatureServer"
BASELINE_LAYER, FUTURE_LAYER = 1, 0
BASELINE_FIELDS = ["pfaf_id", "bws_raw", "bws_score", "bws_label"]
FUTURE_FIELDS = ["pfaf_id", "bau50_ws_x_r", "bau50_ws_x_s", "bau50_ws_x_l"]
COUNTIES = ("https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/"
            "National_Risk_Index_Counties/FeatureServer/0")
EXTREME_SCORE = 4.0       # Aqueduct's "extremely high" band starts at score 4 (>80% stress)
PLACEHOLDER = 9999        # Aqueduct's code for an undefined ratio

RAW_PATH = Path("data/raw/aqueduct_sites.json")
OUT_PATH = Path("data/processed/aqueduct_water.csv")


class AqueductDataError(ValueError):
    """The water data doesn't look like what the model expects."""


def point_query(layer_url: str, lat: float, lon: float, fields: list[str]) -> list[dict]:
    params = {"geometry": f"{lon},{lat}", "geometryType": "esriGeometryPoint", "inSR": "4326",
              "spatialRel": "esriSpatialRelIntersects", "outFields": ",".join(fields),
              "returnGeometry": "false", "f": "json"}
    r = requests.get(f"{layer_url}/query", params=params, timeout=60)
    r.raise_for_status()
    payload = r.json()
    if "error" in payload:  # ArcGIS reports bad queries with HTTP 200 and an error body
        raise AqueductDataError(f"ArcGIS error: {payload['error']}")
    return [f["attributes"] for f in payload.get("features", [])]


def fetch(anchors: dict[str, Anchor] = ANCHORS) -> dict:
    """Three answers per site: which county it is in, baseline stress, 2050 stress."""
    out = {}
    for region, a in anchors.items():
        if a.lat is None or a.lon is None:
            raise AqueductDataError(f"{region}: no site coordinates in regions.py")
        out[region] = {
            "county": point_query(COUNTIES, a.lat, a.lon, ["STCOFIPS", "COUNTY"]),
            "baseline": point_query(f"{AQUEDUCT}/{BASELINE_LAYER}", a.lat, a.lon, BASELINE_FIELDS),
            "future": point_query(f"{AQUEDUCT}/{FUTURE_LAYER}", a.lat, a.lon, FUTURE_FIELDS),
        }
    return out


def clean_raw(value) -> float:
    """A stress ratio, or NaN when Aqueduct has none (missing, negative or the 9999 placeholder)."""
    if value is None:
        return math.nan
    value = float(value)
    return math.nan if value < 0 or value >= PLACEHOLDER else value


def one(rows: list[dict], what: str, region: str) -> dict:
    if len(rows) != 1:
        raise AqueductDataError(f"{region}: site point matched {len(rows)} {what}, expected exactly 1")
    return rows[0]


def parse(answers: dict, anchors: dict[str, Anchor] = ANCHORS) -> pd.DataFrame:
    missing = sorted(set(anchors) - set(answers))
    if missing:
        raise AqueductDataError(f"no answers for {missing}")
    rows = []
    for region, a in anchors.items():
        ans = answers[region]
        county = one(ans["county"], "counties", region)
        if county["STCOFIPS"] != a.fips:
            raise AqueductDataError(f"{region}: site point ({a.lat}, {a.lon}) is in {county['COUNTY']} "
                                    f"({county['STCOFIPS']}), not {a.county} ({a.fips})")
        base = one(ans["baseline"], "baseline basins", region)
        fut = one(ans["future"], "2050 basins", region)
        if base["pfaf_id"] != fut["pfaf_id"]:
            raise AqueductDataError(f"{region}: baseline basin {base['pfaf_id']} != 2050 basin {fut['pfaf_id']}")
        for name, score, label in (("baseline", base["bws_score"], base["bws_label"]),
                                   ("2050", fut["bau50_ws_x_s"], fut["bau50_ws_x_l"])):
            if score is None or not 0 <= score <= 5:
                raise AqueductDataError(f"{region}: {name} score {score} outside 0-5")
            if not label:
                raise AqueductDataError(f"{region}: {name} label missing")

        raw_now, raw_2050 = clean_raw(base["bws_raw"]), clean_raw(fut["bau50_ws_x_r"])
        rows.append({
            "region": region,
            "basin_id": base["pfaf_id"],
            "stress_score_now": base["bws_score"],
            "stress_label_now": base["bws_label"],
            "stress_ratio_now": raw_now,
            "stress_score_2050": fut["bau50_ws_x_s"],
            "stress_label_2050": fut["bau50_ws_x_l"],
            "stress_ratio_2050": raw_2050,
            "ratio_undefined": math.isnan(raw_now) or math.isnan(raw_2050),
            "needs_waterless_cooling": max(base["bws_score"], fut["bau50_ws_x_s"]) >= EXTREME_SCORE,
        })
    return pd.DataFrame(rows).sort_values(["stress_score_2050", "stress_score_now"]).reset_index(drop=True)


def main() -> pd.DataFrame:
    answers = fetch()
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(json.dumps(answers, indent=1))
    df = parse(answers)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(OUT_PATH, index=False)
    print("WRI Aqueduct 4.0 water stress at each site (0-5; 4+ is extremely high), lowest 2050 stress first:\n")
    show = df[["region", "stress_score_now", "stress_score_2050", "stress_label_2050",
               "needs_waterless_cooling", "ratio_undefined"]]
    print(show.round(2).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
