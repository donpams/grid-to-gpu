"""EIA industrial electricity prices by state (Open Data API v2, electricity/retail-sales).

Run:  uv run python -m grid_to_gpu.loaders.eia
Needs EIA_API_KEY in .env (never committed).

Outputs
- data/raw/eia_industrial_prices.json   the API's response pages, untouched
- data/processed/eia_industrial_prices.csv   columns: state, year, price_usd_per_mwh

Why this loader is strict
- The API returns prices as strings ("9.49") in cents/kWh. A silent unit or type
  mistake would scale every opex number in the model, so units are checked exactly
  and prices must parse and fall in a plausible range.
- An error payload or a missing state-year raises instead of producing a thinner table.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import requests

from grid_to_gpu.regions import STATES

URL = "https://api.eia.gov/v2/electricity/retail-sales/data/"
EXPECTED_UNITS = "cents per kilowatt-hour"
PAGE_SIZE = 5000  # API maximum rows per JSON request
# Plausible US industrial price band in cents/kWh. Outside it, something is wrong
# (units, a bad row), so fail rather than model it.
MIN_CENTS, MAX_CENTS = 2.0, 50.0

RAW_PATH = Path("data/raw/eia_industrial_prices.json")
OUT_PATH = Path("data/processed/eia_industrial_prices.csv")


class EIADataError(ValueError):
    """The API response doesn't look like what the model expects."""


def build_params(api_key: str, states: list[str], start: int, end: int, offset: int = 0) -> dict:
    """Query parameters. requests encodes the [] in names, unlike raw curl."""
    return {
        "api_key": api_key,
        "frequency": "annual",
        "data[0]": "price",
        "facets[sectorid][]": "IND",
        "facets[stateid][]": states,
        "start": str(start),
        "end": str(end),
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "offset": offset,
        "length": PAGE_SIZE,
    }


def fetch_pages(api_key: str, states: list[str], start: int, end: int) -> list[dict]:
    """Download every page of results. Raises on HTTP errors or API error payloads."""
    pages, offset = [], 0
    while True:
        r = requests.get(URL, params=build_params(api_key, states, start, end, offset), timeout=60)
        payload = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
        if "error" in payload:
            raise EIADataError(f"EIA API error: {payload['error']}")
        r.raise_for_status()
        pages.append(payload)
        rows = payload["response"]["data"]
        total = int(payload["response"]["total"])
        offset += len(rows)
        if not rows or offset >= total:
            return pages


def parse(pages: list[dict], states: list[str], start: int, end: int) -> pd.DataFrame:
    """Turn API pages into a validated table: one row per (state, year)."""
    rows = [row for page in pages for row in page["response"]["data"]]
    if not rows:
        raise EIADataError("EIA returned no rows")
    df = pd.DataFrame(rows)

    bad_sector = df.loc[df["sectorid"] != "IND", "sectorid"].unique()
    if len(bad_sector):
        raise EIADataError(f"unexpected sectors {list(bad_sector)}")

    units = set(df["price-units"])
    if units != {EXPECTED_UNITS}:
        raise EIADataError(f"unexpected price units {units}; expected {EXPECTED_UNITS!r}")

    cents = pd.to_numeric(df["price"], errors="coerce")
    unparsed = df.loc[cents.isna(), ["stateid", "period", "price"]]
    if len(unparsed):
        raise EIADataError(f"non-numeric prices:\n{unparsed.to_string(index=False)}")
    out_of_range = df.loc[(cents < MIN_CENTS) | (cents > MAX_CENTS), ["stateid", "period", "price"]]
    if len(out_of_range):
        raise EIADataError(f"prices outside {MIN_CENTS}-{MAX_CENTS} cents/kWh:\n{out_of_range.to_string(index=False)}")

    out = pd.DataFrame({
        "state": df["stateid"],
        "year": df["period"].astype(int),
        # 1 cent/kWh = $10/MWh. The model works in $/MWh.
        "price_usd_per_mwh": cents * 10.0,
    })

    dupes = out[out.duplicated(["state", "year"], keep=False)]
    if len(dupes):
        raise EIADataError(f"duplicate state-years:\n{dupes.to_string(index=False)}")

    expected = pd.MultiIndex.from_product([sorted(states), range(start, end + 1)], names=["state", "year"])
    missing = expected.difference(pd.MultiIndex.from_frame(out[["state", "year"]]))
    if len(missing):
        raise EIADataError(f"missing state-years: {list(missing)}")
    extra = set(out["state"]) - set(states)
    if extra:
        raise EIADataError(f"states not requested: {sorted(extra)}")

    return out.sort_values(["state", "year"]).reset_index(drop=True)


def main(start: int = 2010, end: int = 2025) -> pd.DataFrame:
    from dotenv import load_dotenv

    load_dotenv()
    key = os.environ.get("EIA_API_KEY")
    if not key:
        raise SystemExit("EIA_API_KEY is not set. Add it to .env (see README).")

    pages = fetch_pages(key, STATES, start, end)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(json.dumps(pages, indent=1))

    df = parse(pages, STATES, start, end)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    latest = df[df["year"] == end].sort_values("price_usd_per_mwh")
    print(f"{len(df)} rows: {df['state'].nunique()} states x {start}-{end}")
    print(f"\n{end} industrial price, $/MWh (cheapest first):")
    print(latest[["state", "price_usd_per_mwh"]].to_string(index=False))
    return df


if __name__ == "__main__":
    main()
