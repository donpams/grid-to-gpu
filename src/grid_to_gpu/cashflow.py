"""Week 4: 20-year cash flow per region, with discounting, expiring tax breaks and the cost of delay.

Run the loaders first, then:  uv run python -m grid_to_gpu.cashflow
Outputs in data/processed: cashflow.csv (base case) and cashflow_scenarios.csv

Timeline, monthly, starting at the decision date
- month 0: buy the land. It is sold at the same price at the end, because land doesn't wear out.
- the last 31 months before power arrives: build, spending evenly
- power arrives after the region's estimated wait: buy servers and start running
- every 5 years: buy servers again, taxed under the rules in force on that date
- 20 years of operation, however late it starts. Property tax reductions run out on schedule.

How delay is priced
- Each running MW is worth what buyers pay for AI capacity on five-year contracts. A late site earns
  the same 20 years of value, just later, so delay costs the discounted profit, not the full revenue.
- This assumes servers are bought when power arrives. If they were bought early and sat idle,
  delay would cost far more.

Results
- npv: value minus cost in today's money, $M, before company income tax and borrowing
- irr: the discount rate at which npv would be zero
- cost_per_mw_yr: discounted cost over discounted MW-years. The value a site needs to break even.
- gap_from_cost / gap_from_delay: why a site trails the best one. The first is the gap if every
  site got power on the best site's date; the second is what its own date adds.

All figures are in constant 2026 dollars, so the discount rate is on top of inflation. Prices are held
flat for 20 years: today's compute prices reflect scarcity and could fall a lot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from grid_to_gpu.costs import REF, check_index, check_params, costs, property_tax
from grid_to_gpu.regions import REGIONS
from grid_to_gpu.scorecard import DATA, THIN_EVIDENCE, factors, load

DECISION = pd.Timestamp("2027-01-01")
FINANCE = {"discount_rate", "compute_value_musd_per_mw_yr", "construction_months", "operating_years"}
POLICIES = ("as written", "repeals pass", "pauses lift")


def tax_rate(site: pd.Series, date: pd.Timestamp, refresh: bool, policy: str = "as written") -> float:
    """Sales tax (%) on servers bought on this date."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    now, full = site["equipment_tax_pct_now"], site["equipment_tax_pct_lapsed"]
    if policy == "repeals pass" and site["repeal_pressure"] == "high":
        return full
    if policy == "pauses lift" and site["exemption_status"] == "paused":
        now = 0.0
    if refresh and site["refresh_taxed"] == "yes":
        return full
    ends = site["benefit_ends"]
    return full if pd.notna(ends) and date > pd.Timestamp(ends) else now


def cash_flow(cost: pd.Series, site: pd.Series, wait: float, p: dict[str, float],
              policy: str = "as written") -> tuple[np.ndarray, np.ndarray]:
    """Monthly (cost, running MW) for one region. Costs are positive; land comes back at the end."""
    start, build = round(wait), round(p["construction_months"])
    if start < build:
        raise ValueError(f"power arrives in {start} months, before a {build}-month build can finish")
    life, months = round(12 * p["it_life_years"]), round(12 * p["operating_years"])
    out = np.zeros(start + months + 1)
    out[0] += cost["land"]
    out[-1] -= cost["land"]
    out[start - build:start] += (cost["facility"] + cost["cooling_extra"]) / build
    for k, m in enumerate(range(start, start + months, life)):
        rate = tax_rate(site, DECISION + pd.DateOffset(months=m), k > 0, policy)
        out[m] += cost["it"] * (1 + rate / 100)
    out[start:start + months] += (cost["yearly"] + site["property_full"]) / 12
    relief = min(round(12 * site["relief_years"]), months)
    out[start:start + relief] -= site["property_full"] * site["relief_share"] / 12
    running = np.zeros_like(out)
    running[start:start + months] = p["it_load_mw"]
    return out, running


def pv(flow: np.ndarray, rate: float) -> float:
    return float(flow @ (1 + rate) ** (-np.arange(len(flow)) / 12))


def irr(flow: np.ndarray) -> float:
    """Yearly rate where the present value is zero, by bisection. NaN if there isn't one in 0-100%."""
    lo, hi = 0.0, 1.0
    if pv(flow, lo) <= 0 or pv(flow, hi) >= 0:
        return float("nan")
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if pv(flow, mid) > 0 else (lo, mid)
    return lo


def evaluate(c: pd.DataFrame, site: pd.DataFrame, wait: pd.Series, p: dict[str, float],
             policy: str = "as written") -> pd.DataFrame:
    r, value = p["discount_rate"], p["compute_value_musd_per_mw_yr"]

    def npv_at(region: str, months: float) -> float:
        cost, mw = cash_flow(c.loc[region], site.loc[region], months, p, policy)
        return pv(mw * value / 12 - cost, r)

    rows = {}
    for region in c.index:
        cost, mw = cash_flow(c.loc[region], site.loc[region], wait[region], p, policy)
        rows[region] = {
            "power_on": (DECISION + pd.DateOffset(months=round(wait[region]))).strftime("%Y-%m"),
            "npv": pv(mw * value / 12 - cost, r),
            "irr": irr(mw * value / 12 - cost),
            "cost_per_mw_yr": pv(cost, r) / pv(mw / 12, r),
        }
    out = pd.DataFrame.from_dict(rows, orient="index").sort_values("npv", ascending=False)
    best = out.index[0]
    out["gap"] = out["npv"].iloc[0] - out["npv"]
    out["gap_from_cost"] = [out["npv"].iloc[0] - npv_at(x, wait[best]) for x in out.index]
    out["gap_from_delay"] = out["gap"] - out["gap_from_cost"]
    return out


def month_of_delay(c: pd.DataFrame, site: pd.DataFrame, wait: pd.Series, p: dict[str, float], region: str) -> float:
    """What one more month of waiting costs this region, $M."""
    def npv(w: float) -> float:
        cost, mw = cash_flow(c.loc[region], site.loc[region], w, p)
        return pv(mw * p["compute_value_musd_per_mw_yr"] / 12 - cost, p["discount_rate"])
    return (npv(wait[region]) - npv(wait[region] + 12)) / 12


def scenarios(c: pd.DataFrame, site: pd.DataFrame, wait: pd.Series, thin: pd.Series, p: dict[str, float],
              ranges: pd.DataFrame) -> pd.DataFrame:
    """Rerun with one input changed at a time (and the two shakiest together)."""
    lo, hi = (ranges.set_index("name")[k] for k in ("low", "high"))
    typical = wait[~thin].median()
    slow = wait.where(~thin, wait.clip(lower=typical))
    no_deal = site.copy()
    deal = no_deal["exemption_status"] == "negotiated"
    no_deal.loc[deal, "equipment_tax_pct_now"] = no_deal.loc[deal, "equipment_tax_pct_lapsed"]
    no_deal["relief_share"] = no_deal["relief_share"].where(no_deal["relief_basis"] == "statutory", 0.0)
    keeps = site.copy()
    keeps.loc[deal, "equipment_tax_pct_now"] = 0.0
    keeps["relief_share"] = keeps["relief_share"].where(keeps["relief_basis"] != "threatened", keeps["relief_offered"])
    granted = site.copy()
    granted["relief_share"] = granted["relief_share"].where(granted["relief_basis"] != "possible", granted["relief_offered"])
    v, d = "compute_value_musd_per_mw_yr", "discount_rate"
    cases = {
        "base case": (site, wait, p, "as written"),
        f"compute worth ${lo[v]:.1f}M per MW-year": (site, wait, {**p, v: lo[v]}, "as written"),
        f"compute worth ${hi[v]:.1f}M per MW-year": (site, wait, {**p, v: hi[v]}, "as written"),
        f"discount rate {lo[d]:.0%}": (site, wait, {**p, d: lo[d]}, "as written"),
        f"discount rate {hi[d]:.0%}": (site, wait, {**p, d: hi[d]}, "as written"),
        "states under pressure repeal": (site, wait, p, "repeals pass"),
        "paused programs reopen": (site, wait, p, "pauses lift"),
        "negotiated deals fall through everywhere": (no_deal, wait, p, "as written"),
        "New Mexico still grants its deal": (keeps, wait, p, "as written"),
        "Memphis and Dallas also get property deals": (granted, wait, p, "as written"),
        f"thin-data regions wait {typical:.0f} months": (site, slow, p, "as written"),
        "no deals and longer waits": (no_deal, slow, p, "as written"),
    }
    rows = []
    for name, (s, w, q, policy) in cases.items():
        e = evaluate(c, s, w, q, policy)
        rows.append({"case": name, "best_npv": e["npv"].iloc[0],
                     **{f"no{i + 1}": f"{e.index[i]} ({-e['gap'].iloc[i]:+,.0f})" for i in range(1, 4)},
                     "no1": e.index[0], "last": f"{e.index[-1]} ({-e['gap'].iloc[-1]:+,.0f})"})
    return pd.DataFrame(rows)[["case", "best_npv", "no1", "no2", "no3", "no4", "last"]]


def prepare() -> tuple:
    t = load()
    cost_p = check_params(pd.read_csv(REF / "cost_params.csv"))
    ranges = pd.read_csv(REF / "finance_params.csv")
    p = {**cost_p, **check_params(ranges, FINANCE)}
    index = check_index(pd.read_csv(REF / "construction_index.csv"), REGIONS)
    f = factors(t)
    pt = pd.read_csv(REF / "property_tax.csv")
    prop = property_tax(pt, cost_p)
    c = costs(f, t["water"].set_index("region")["needs_waterless_cooling"], index, cost_p, prop)
    offers = pt.set_index("region")[["relief_basis", "relief_share"]].rename(columns={"relief_share": "relief_offered"})
    site = t["site"].set_index("region").join(prop).join(offers)
    evidence = pd.Series(REGIONS).map(t["wait"].set_index("state")["weight_on_state"])
    return c, site, f["time_to_power"], evidence < THIN_EVIDENCE, p, ranges


def main() -> None:
    c, site, wait, thin, p, ranges = prepare()
    out = evaluate(c, site, wait, p)
    out.round(4).to_csv(DATA / "cashflow.csv", index_label="region")
    sc = scenarios(c, site, wait, thin, p, ranges)
    sc.round(1).to_csv(DATA / "cashflow_scenarios.csv", index=False)

    show = out.copy()
    show["irr"] = (100 * show["irr"]).round(1).astype(str) + "%"
    show["cost_per_mw_yr"] = show["cost_per_mw_yr"].round(2)
    for k in ("npv", "gap", "gap_from_cost", "gap_from_delay"):
        show[k] = show[k].round(0).astype(int)
    print(f"Base case: {p['discount_rate']:.0%} discount rate, compute worth "
          f"${p['compute_value_musd_per_mw_yr']}M per MW-year. $M:\n")
    print(show.to_string())
    best = out.index[0]
    print(f"\nOne more month of waiting for power, at {best}, $M:")
    lim = ranges.set_index("name").loc["compute_value_musd_per_mw_yr"]
    for k in ("low", "base", "high"):
        m = month_of_delay(c, site, wait, {**p, "compute_value_musd_per_mw_yr": lim[k]}, best)
        print(f"  compute worth ${lim[k]:.1f}M per MW-year: {m:,.0f}")
    print("\nWhat changes the answer (gap to the winner in brackets, $M):\n")
    print(sc.round(0).to_string(index=False))


if __name__ == "__main__":
    main()
