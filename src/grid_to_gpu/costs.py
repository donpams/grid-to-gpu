"""Week 3 cost model: what a 300 MW campus costs to build and run in each region, in dollars.

Run the five loaders first, then:  uv run python -m grid_to_gpu.costs
Inputs: data/processed/*.csv, data/reference/cost_params.csv, data/reference/construction_index.csv
Output: data/processed/costs.csv, one row per region, $M

Up front
- facility: US average build cost x the region's construction cost factor (US Army Corps, Aug 2026)
- cooling_extra: added plant for sites that need waterless cooling
- land: midpoint of the land range
- it: servers and network, the same everywhere; it_tax: sales tax a new project would pay on them
Every year
- power: IT load x utilization x PUE x hours x state industrial price
- hazard: expected building damage (excluding inland flooding) x facility value
- property tax: the county's full bill, less any reduction, which usually runs out (see property_tax.csv)
- other: staff, maintenance and so on, the same everywhere

total_20yr adds it all up over 20 years, buying the servers again each time they wear out. It is
NOT discounted and ignores delay: Week 4 adds both. Its job is to show which lines matter.

Known gaps
- Property tax uses one source's county estimates, and outside Texas, Ohio and Nebraska its rates are
  scaled up from what homeowners pay. Treat each figure as good to about a quarter either way.
- Very expensive land (Northern Virginia) would add property tax that is not counted here.
- Sales tax covers servers and network only, not electrical or cooling plant, so sites without an
  exemption look slightly too cheap.
- Today's tax rules are held for 20 years. Georgia's and Virginia's exemptions have end dates; Week 4 handles them.
- The construction factor is for typical military buildings. A data center holds more nationally
  priced equipment, so real gaps between regions are probably smaller.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from grid_to_gpu.regions import REGIONS
from grid_to_gpu.scorecard import factors, load

REF = Path("data/reference")
OUT_PATH = Path("data/processed/costs.csv")
HOURS = 8766  # average year, including leap years
YEARS = 20
NEEDED = {"it_load_mw", "facility_musd_per_mw", "it_musd_per_mw", "it_life_years", "utilization", "pue",
          "other_opex_musd_per_mw_yr", "cooling_share_of_facility", "waterless_cooling_premium",
          "waterless_pue_penalty"}
VARIES = ["facility", "cooling_extra", "land", "it_tax", "power", "hazard", "property_tax_20yr"]
COUNTED = {"statutory", "precedent"}  # relief we count: guaranteed by law, or already given locally to a data center


class CostInputError(ValueError):
    """A cost input is missing, unsourced or out of range."""


def check_params(p: pd.DataFrame, needed: set[str] = NEEDED) -> dict[str, float]:
    if set(p["name"]) != needed or p["name"].duplicated().any():
        raise CostInputError(f"parameters missing, extra or repeated: {sorted(set(p['name']) ^ needed)}")
    bad = p.loc[~((p["low"] <= p["base"]) & (p["base"] <= p["high"]) & (p["low"] >= 0)), "name"].tolist()
    if bad:
        raise CostInputError(f"low <= base <= high fails for {bad}")
    if not p["kind"].isin(["sourced", "assumption", "decision"]).all():
        raise CostInputError("kind must be sourced, assumption or decision")
    unsourced = p.loc[(p["kind"] == "sourced") & ~p["sources"].fillna("").str.startswith("https://"), "name"].tolist()
    if unsourced:
        raise CostInputError(f"marked sourced but no source: {unsourced}")
    return dict(zip(p["name"], p["base"].astype(float)))


def check_index(ix: pd.DataFrame, regions: dict[str, str]) -> pd.Series:
    if set(ix["region"]) != set(regions) or ix["region"].duplicated().any():
        raise CostInputError("construction index does not cover each region exactly once")
    if not ix["area_cost_factor"].between(0.7, 1.4).all():
        raise CostInputError("construction factor outside 0.7-1.4")
    return ix.set_index("region")["area_cost_factor"]


def server_purchases(life: float, years: int = YEARS) -> int:
    """How many times servers are bought: at the start, then whenever a set wears out before the end."""
    n, t = 0, 0.0
    while t < years - 1e-9:
        n, t = n + 1, t + life
    return n


def property_tax(pt: pd.DataFrame, p: dict[str, float], regions: dict[str, str] = REGIONS) -> pd.DataFrame:
    """Full yearly property tax ($M) for our campus, and the reduction assumed in the base case.

    The source prices $11M/MW of facility and $30M/MW of servers. Of the facility, 55% is building
    (taxed at full value) and 45% plant (65% of cost on average); servers average 55% of cost.
    States that don't tax equipment tax only the building. We rescale to our own costs per MW.
    """
    if set(pt["region"]) != set(regions) or pt["region"].duplicated().any():
        raise CostInputError("property tax table does not cover each region exactly once")
    if not pt["sources"].fillna("").str.startswith("https://").all():
        raise CostInputError("property tax row without a source")
    if not (pt["full_tax_musd_per_100mw"].between(1, 100) & pt["relief_share"].between(0, 1)).all():
        raise CostInputError("property tax or relief share out of range")
    if not pt["relief_basis"].isin(COUNTED | {"possible", "threatened", "none"}).all() or not pt["equipment_taxed"].isin(["yes", "no"]).all():
        raise CostInputError("unknown relief_basis or equipment_taxed")
    d = pt.set_index("region")
    fac, it = p["facility_musd_per_mw"], p["it_musd_per_mw"]
    plant = 0.55 + 0.45 * 0.65
    scale = pd.Series(fac / 11, index=d.index).where(
        d["equipment_taxed"] == "no", (fac * plant + it * 0.55) / (11 * plant + 30 * 0.55))
    return pd.DataFrame({
        "property_full": d["full_tax_musd_per_100mw"] * p["it_load_mw"] / 100 * scale,
        "relief_share": d["relief_share"].where(d["relief_basis"].isin(COUNTED), 0.0),
        "relief_years": d["relief_years"].astype(float),
    })


def costs(f: pd.DataFrame, waterless: pd.Series, index: pd.Series, p: dict[str, float],
          prop: pd.DataFrame) -> pd.DataFrame:
    """f is scorecard.factors(): power price $/MWh, tax %, hazard bp, land $M."""
    mw = p["it_load_mw"]
    waterless = waterless.reindex(f.index).astype(bool)
    c = pd.DataFrame(index=f.index)
    c["facility"] = mw * p["facility_musd_per_mw"] * index.reindex(f.index)
    c["cooling_extra"] = c["facility"] * p["cooling_share_of_facility"] * p["waterless_cooling_premium"] * waterless
    c["land"] = f["land"]
    c["it"] = mw * p["it_musd_per_mw"]
    c["it_tax"] = c["it"] * f["server_tax"] / 100
    pue = p["pue"] + p["waterless_pue_penalty"] * waterless
    c["power"] = mw * p["utilization"] * pue * HOURS * f["power_price"] / 1e6
    c["hazard"] = (c["facility"] + c["cooling_extra"]) * f["hazard"] / 1e4
    prop = prop.reindex(f.index)
    c["property_tax_20yr"] = prop["property_full"] * (YEARS - prop["relief_share"] * prop["relief_years"].clip(upper=YEARS))
    c["other"] = mw * p["other_opex_musd_per_mw_yr"]
    if c.isna().any().any():
        raise CostInputError("a cost could not be computed for every region")

    c["upfront"] = c[["facility", "cooling_extra", "land", "it", "it_tax"]].sum(axis=1)
    c["yearly"] = c[["power", "hazard", "other"]].sum(axis=1)
    n = server_purchases(p["it_life_years"])
    c["total_20yr"] = (c[["facility", "cooling_extra", "land"]].sum(axis=1)
                       + n * (c["it"] + c["it_tax"]) + YEARS * c["yearly"] + c["property_tax_20yr"])
    c["above_cheapest_20yr"] = c["total_20yr"] - c["total_20yr"].min()
    return c.sort_values("total_20yr")


def spread(c: pd.DataFrame, p: dict[str, float]) -> pd.Series:
    """For each line that varies: 20-year gap between the dearest and cheapest region, $M."""
    times = {"it_tax": server_purchases(p["it_life_years"]), "power": YEARS, "hazard": YEARS}
    return pd.Series({k: (c[k].max() - c[k].min()) * times.get(k, 1) for k in VARIES}).sort_values(ascending=False)


def main() -> None:
    t = load()
    p = check_params(pd.read_csv(REF / "cost_params.csv"))
    ix = pd.read_csv(REF / "construction_index.csv")
    c = costs(factors(t), t["water"].set_index("region")["needs_waterless_cooling"], check_index(ix, REGIONS), p,
              property_tax(pd.read_csv(REF / "property_tax.csv"), p))
    c.round(2).to_csv(OUT_PATH, index_label="region")
    print(f"{p['it_load_mw']:.0f} MW campus, $M (undiscounted, cheapest 20-year total first):\n")
    print(c.drop(columns=["it", "other"]).round(0).astype(int).to_string())
    print("\n20-year gap between dearest and cheapest region, by line ($M):\n")
    print(spread(c, p).round(0).astype(int).to_string())
    print("\nThis is not the ranking to decide on: it ignores delay and discounting (Week 4).")


if __name__ == "__main__":
    main()
