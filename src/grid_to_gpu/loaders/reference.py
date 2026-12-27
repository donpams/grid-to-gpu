"""Hand-collected inputs: state tax policy, land prices and the fiber screen.

Run:  uv run python -m grid_to_gpu.loaders.reference
Inputs (in git, because no script can regenerate them; every row has a source and a check date)
- data/reference/state_tax_policy.csv
- data/reference/region_land_fiber.csv
Output: data/processed/site_factors.csv, one row per region

How to read it
- equipment_tax_pct_now: sales tax a NEW project would pay on servers today. A paused program counts
  as full tax: we don't assume a pause will lift. So does New Mexico's "negotiated" deal, because the
  incoming governor has pledged to stop new projects.
- pause: whether a statewide pause on new data centers is pledged by an incoming governor or in force.
- refresh_taxed: "yes" where only the first set of servers is exempt (Washington).
- equipment_tax_pct_lapsed: the full combined rate, for scenarios where the exemption is repealed.
- Combined rates use each state's AVERAGE local rate, not the exact rate at the site. Apart from
  Texas and Nevada, open exemptions are assumed to cover local tax as well.
- land_basis "market" is a published price range for data center land. "fallback" means none was
  found: the low end is state farmland and the high end the US median data center land sale.
  Fallback is probably too low for big metros such as Dallas and Hillsboro.
- fiber_screen "pass" means a large data center is operating or being built in the anchor county.
  That is indirect evidence of fiber, not a fiber survey.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from grid_to_gpu.regions import REGIONS, STATES

TAX_PATH = Path("data/reference/state_tax_policy.csv")
LAND_PATH = Path("data/reference/region_land_fiber.csv")
OUT_PATH = Path("data/processed/site_factors.csv")

FULL_TAX = {"paused", "closed"}
STATUSES = FULL_TAX | {"open", "invitation", "negotiated", "no_sales_tax"}
SITE_ACRES = 1000  # assumption: room to grow to 1 GW


class ReferenceDataError(ValueError):
    """A hand-entered table is incomplete or inconsistent."""


def need(ok, message: str) -> None:
    if not ok:
        raise ReferenceDataError(message)


def check_common(df: pd.DataFrame, key: str, expected: list[str], source_cols: list[str]) -> None:
    need(not df[key].duplicated().any(), f"duplicate {key} rows")
    need(set(df[key]) == set(expected), f"{key} mismatch: {sorted(set(df[key]) ^ set(expected))}")
    for c in source_cols:
        bad = df.loc[~df[c].fillna("").str.startswith("https://"), key].tolist()
        need(not bad, f"no source in {c} for {bad}")
    need(pd.to_datetime(df["checked_on"], errors="coerce").notna().all(), "missing or bad checked_on date")


def check_tax(tax: pd.DataFrame, states: list[str] = STATES) -> None:
    check_common(tax, "state", states, ["sources"])
    need(set(tax["exemption_status"]) <= STATUSES, "unknown exemption_status")
    need(tax["sales_tax_pct"].between(0, 12).all(), "sales tax outside 0-12%")
    need((tax["equipment_tax_pct_now"].between(0, tax["sales_tax_pct"])).all(),
         "tax on equipment is above the full rate, below zero or missing")
    full = tax["exemption_status"].isin(FULL_TAX)
    need((tax.loc[full, "equipment_tax_pct_now"] == tax.loc[full, "sales_tax_pct"]).all(),
         "a paused or closed program must carry the full rate")
    need(tax["refresh_taxed"].isin(["yes", "no"]).all(), "refresh_taxed must be yes or no")
    need(tax["pause"].isin(["none", "pledged", "in force"]).all(), "unknown pause")
    need(tax["repeal_pressure"].isin(["high", "low"]).all(), "repeal_pressure must be high or low")


def check_land(land: pd.DataFrame, regions: dict[str, str] = REGIONS) -> None:
    check_common(land, "region", list(regions), ["land_sources", "fiber_source"])
    need((land["state"] == land["region"].map(regions)).all(), "state does not match region")
    need((land["land_low_usd_per_acre"] > 0).all(), "land price must be positive")
    need((land["land_low_usd_per_acre"] <= land["land_high_usd_per_acre"]).all(), "land low above high")
    need(land["land_basis"].isin(["market", "fallback"]).all(), "unknown land_basis")
    need(land["fiber_screen"].isin(["pass", "unproven", "fail"]).all(), "unknown fiber_screen")


def build(tax: pd.DataFrame, land: pd.DataFrame) -> pd.DataFrame:
    check_tax(tax)
    check_land(land)
    df = land.merge(tax.drop(columns=["sources", "checked_on"]), on="state", validate="many_to_one")
    df = df.rename(columns={"sales_tax_pct": "equipment_tax_pct_lapsed"})
    for end in ("low", "high"):
        df[f"land_{end}_musd"] = df[f"land_{end}_usd_per_acre"] * SITE_ACRES / 1e6
    cols = ["region", "state", "exemption_status", "equipment_tax_pct_now", "equipment_tax_pct_lapsed",
            "apply_by", "benefit_ends", "refresh_taxed", "repeal_pressure", "pause", "land_low_musd", "land_high_musd",
            "land_basis", "fiber_screen"]
    return df[cols].sort_values(["equipment_tax_pct_now", "region"]).reset_index(drop=True)


def main() -> pd.DataFrame:
    df = build(pd.read_csv(TAX_PATH), pd.read_csv(LAND_PATH))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Tax on new servers today, land for {SITE_ACRES} acres ($M), and the fiber screen:\n")
    print(df.drop(columns=["apply_by", "benefit_ends", "refresh_taxed"]).round(2).to_string(index=False))
    return df


if __name__ == "__main__":
    main()
