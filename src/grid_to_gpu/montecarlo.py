"""Week 5 Monte Carlo: change every uncertain input at once, thousands of times, and count who wins.

Run the loaders first, then:  uv run python -m grid_to_gpu.montecarlo
Outputs in data/processed: montecarlo.csv, montecarlo_drivers.csv, montecarlo_views.csv

What varies
- For all sites together: compute value, discount rate, build and server cost, server life, utilization,
  PUE, national power price. These move every site, so they matter less to the ranking.
- For each state: typical wait (wider where data is thin), power price, sales tax rules.
- For each site: its own project's wait, construction cost, land, property tax and whether its deal comes through.
- Policy: a pledged or active statewide pause may add up to 18 months, the length drafted in New Mexico.
  New Mexico's sales and property tax breaks come from one bond deal, so they stand or fall together.

Ranges come from cost_params.csv, finance_params.csv and uncertainty.csv. The first five spreads in
uncertainty.csv are measured from data. The odds of tax changes are judgement, so main() also reruns
with every negotiated deal granted and with none.

How to read the results
- wins: share of draws where the site has the highest NPV
- avg_regret: on average, how much worse it is than whichever site turned out best, $M. Lower is safer.
- npv_p10 / p90: one draw in ten falls below / above this
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from grid_to_gpu.cashflow import DECISION, prepare
from grid_to_gpu.costs import HOURS, REF
from grid_to_gpu.regions import ANCHORS
from grid_to_gpu.scorecard import DATA, factors, load

DRAWS, SEED = 20_000, 11
MAX_PAUSE = 18  # months
LIVES, LIFE_ODDS = np.array([3, 4, 5, 6, 7]), np.array([1, 2, 3, 2, 1]) / 9
KINDS = {"measured", "assumption"}


def read_uncertainty(path=REF / "uncertainty.csv") -> dict[str, float]:
    u = pd.read_csv(path)
    if u["name"].duplicated().any() or not u["kind"].isin(KINDS).all() or not u["value"].between(0, 1).all():
        raise ValueError("uncertainty.csv has a repeated name, unknown kind or value outside 0-1")
    return dict(zip(u["name"], u["value"].astype(float)))


def months_until(date) -> float:
    """First month index at which a benefit ending on this date no longer applies. Infinity if it never ends."""
    if pd.isna(date):
        return np.inf
    d = pd.Timestamp(date)
    return (d.year - DECISION.year) * 12 + d.month - DECISION.month + 1


def npv(x: dict[str, np.ndarray]) -> np.ndarray:
    """Same cash flow as cashflow.py, written as formulas so it runs on thousands of draws at once."""
    d = (1 + x["rate"]) ** (-1 / 12)
    months = 240

    def annuity(n):  # value, at the start, of 1 a month for n months
        return (1 - d ** n) / (1 - d)

    start, build = x["start"], x["build"]
    on = d ** start
    cost = x["land"] * (1 - d ** (start + months))
    cost = cost + x["facility"] / build * d ** (start - build) * annuity(build)
    for k in range(int(np.ceil(months / (12 * np.min(x["life"]))))):
        m = start + 12 * x["life"] * k
        taxed = (m >= x["exempt_until"]) | (x["refresh_taxed"] if k else False)
        rate = np.where(taxed, x["tax_full"], x["tax_now"])
        cost = cost + np.where(12 * x["life"] * k < months, x["it"] * (1 + rate / 100) * d ** m, 0.0)
    cost = cost + on * annuity(months) * (x["yearly"] + x["property_full"]) / 12
    cost = cost - on * annuity(np.minimum(12 * x["relief_years"], months)) * x["property_full"] * x["relief_share"] / 12
    return on * annuity(months) * x["mw"] * x["value"] / 12 - cost


def simulate(inputs: dict, u: dict[str, float], draws: int = DRAWS, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """NPV for every draw (rows) and region (columns), plus the inputs drawn."""
    rng = np.random.default_rng(seed)
    r, p = inputs["ranges"], inputs["p"]
    site, f, evidence = inputs["site"], inputs["f"], inputs["evidence"]

    def tri(name):
        lo, base, hi = r.loc[name, ["low", "base", "high"]].astype(float)
        return np.full(draws, base) if lo == hi else rng.triangular(lo, base, hi, draws)

    def spread(sd):  # multiplier with median 1
        return np.exp(rng.normal(0, 1, draws) * sd)

    g = {"compute value": tri("compute_value_musd_per_mw_yr"), "discount rate": tri("discount_rate"),
         "build cost": tri("facility_musd_per_mw"), "server cost": tri("it_musd_per_mw"),
         "server life": rng.choice(LIVES, draws, p=LIFE_ODDS), "utilization": tri("utilization"),
         "PUE": tri("pue"), "other running costs": tri("other_opex_musd_per_mw_yr"),
         "national power price": spread(u["price_national_sd"]), "build time": np.round(tri("construction_months")),
         "waterless cooling cost": tri("waterless_cooling_premium"), "waterless energy penalty": tri("waterless_pue_penalty")}

    pause_odds = {"none": 0.0, "pledged": u["p_pause_pledged"], "in force": u["p_pause_in_force"]}
    state = {}
    for s in sorted(set(site["state"])):
        row = site[site["state"] == s].iloc[0]
        high = row["repeal_pressure"] == "high"
        thin = np.sqrt(1 - evidence[site.index[site["state"] == s][0]])
        state[s] = {"wait": spread(u["wait_state_sd"] * thin), "price": spread(u["price_state_sd"]),
                    "repeal": rng.random(draws) < u["p_repeal_high_pressure" if high else "p_repeal_low_pressure"],
                    "reopens": rng.random(draws) < u["p_paused_reopens"],
                    "invited": rng.random(draws) < u["p_invited"],
                    "pause": rng.uniform(0, MAX_PAUSE, draws) * (rng.random(draws) < pause_odds[row["pause"]])}

    odds = {"precedent": u["p_deal_precedent"], "possible": u["p_deal_possible"], "threatened": u["p_deal_threatened"],
            "statutory": u["p_deal_statutory"], "none": 0.0}
    mw, out, drawn = p["it_load_mw"], {}, dict(g)
    for region in site.index:
        q, st = site.loc[region], state[site.loc[region, "state"]]
        wait = f.loc[region, "time_to_power"] * st["wait"] * spread(u["wait_project_sd"]) + st["pause"]
        build = spread(u["construction_sd"])
        land = rng.uniform(q["land_low_musd"], q["land_high_musd"], draws)
        ptax = spread(u["property_tax_sd"])
        deal = rng.random(draws) < odds[q["relief_basis"]]

        now, full = q["equipment_tax_pct_now"], q["equipment_tax_pct_lapsed"]
        status = q["exemption_status"]
        if status == "negotiated":
            tax_now = np.where(deal, 0.0, full)
        elif status == "paused":
            tax_now = np.where(st["reopens"], 0.0, full)
        elif status == "invitation":
            tax_now = np.where(st["repeal"] | ~st["invited"], full, now)
        else:
            tax_now = np.where(st["repeal"], full, now)

        dry = bool(inputs["waterless"][region])
        facility = mw * g["build cost"] * inputs["index"][region] * build
        facility = facility * (1 + dry * p["cooling_share_of_facility"] * g["waterless cooling cost"])
        price = f.loc[region, "power_price"] * g["national power price"] * st["price"]
        power = mw * g["utilization"] * (g["PUE"] + dry * g["waterless energy penalty"]) * HOURS * price / 1e6
        out[region] = npv({
            "rate": g["discount rate"], "value": g["compute value"], "mw": mw, "life": g["server life"],
            "start": np.maximum(np.round(wait), g["build time"]), "build": g["build time"],
            "land": land, "facility": facility, "it": mw * g["server cost"],
            "tax_now": tax_now, "tax_full": full, "exempt_until": months_until(q["benefit_ends"]),
            "refresh_taxed": q["refresh_taxed"] == "yes",
            "yearly": power + facility * f.loc[region, "hazard"] / 1e4 + mw * g["other running costs"],
            "property_full": q["property_full"] * ptax, "relief_share": q["relief_offered"] * deal,
            "relief_years": q["relief_years"],
        })
        drawn |= {f"{region}: wait for power": wait, f"{region}: power price": price, f"{region}: construction": build,
                  f"{region}: land": land, f"{region}: property tax level": ptax, f"{region}: tax deal": deal * 1.0,
                  f"{region}: sales tax rate": tax_now, f"{region}: statewide pause": st["pause"]}
    return pd.DataFrame(out), drawn


def summarize(n: pd.DataFrame) -> pd.DataFrame:
    ranks = n.rank(axis=1, ascending=False)
    q = n.quantile([0.1, 0.5, 0.9])
    return pd.DataFrame({
        "wins": (ranks == 1).mean(), "top3": (ranks <= 3).mean(), "avg_regret": (n.rsub(n.max(axis=1), axis=0)).mean(),
        "npv_p10": q.loc[0.1], "npv_median": q.loc[0.5], "npv_p90": q.loc[0.9], "loses_money": (n < 0).mean(),
    }).sort_values("avg_regret")


def drivers(n: pd.DataFrame, drawn: dict, a: str, b: str) -> pd.DataFrame:
    """Which inputs decide between two sites: rank correlation with a's lead over b, and the swing it causes.

    swing = a's average lead when the input is in its top fifth minus when it is in its bottom fifth.
    """
    lead = n[a] - n[b]
    rows = []
    for name, x in drawn.items():
        if ":" in name and not name.startswith((a + ":", b + ":")):
            continue
        x = pd.Series(np.asarray(x, dtype=float))
        if x.nunique() < 2:
            continue
        lo, hi = (x.quantile(v) for v in (0.2, 0.8))
        low, high = (x <= lo, x >= hi) if hi > lo else (x == x.min(), x == x.max())
        rows.append({"input": name, "correlation": x.rank().corr(lead.rank()),
                     "swing": lead[high].mean() - lead[low].mean()})
    d = pd.DataFrame(rows)
    return d.reindex(d["swing"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def collect() -> dict:
    """Everything the simulation needs, from the same files as the base case."""
    _, site, _, _, p, fin = prepare()
    t = load()
    index = pd.read_csv(REF / "construction_index.csv").set_index("region")["area_cost_factor"]
    state = pd.Series({r: a.state for r, a in ANCHORS.items()})
    years = pd.read_csv(REF / "property_tax.csv").set_index("region")["relief_years"].astype(float)
    ranges = pd.concat([pd.read_csv(REF / "cost_params.csv"), fin]).set_index("name")
    return {"site": site.assign(state=state, relief_years=years), "f": factors(t), "p": p, "ranges": ranges, "index": index,
            "evidence": state.map(t["wait"].set_index("state")["weight_on_state"]),
            "waterless": t["water"].set_index("region")["needs_waterless_cooling"]}


def main() -> None:
    inputs, u = collect(), read_uncertainty()
    n, drawn = simulate(inputs, u)
    s = summarize(n)
    s.round(4).to_csv(DATA / "montecarlo.csv", index_label="region")

    show = s.copy()
    for k in ("wins", "top3", "loses_money"):
        show[k] = (100 * show[k]).round(0).astype(int).astype(str) + "%"
    for k in ("avg_regret", "npv_p10", "npv_median", "npv_p90"):
        show[k] = show[k].round(-1).astype(int)
    print(f"{len(n):,} draws, $M. Safest first (lowest average regret):\n")
    print(show.to_string())

    a, b = s.index[:2]
    d = drivers(n, drawn, a, b)
    d.round(4).to_csv(DATA / "montecarlo_drivers.csv", index=False)
    print(f"\nWhat decides {a} against {b}: swing in the lead, $M\n")
    print(d.head(8).round({"correlation": 2, "swing": 0}).to_string(index=False))

    deals = ("p_deal_precedent", "p_deal_possible", "p_deal_threatened")
    views = {"our odds": u, "every negotiated deal granted": {**u, **dict.fromkeys(deals, 1.0)},
             "no negotiated deals": {**u, **dict.fromkeys(deals, 0.0)},
             "no statewide pauses": {**u, "p_pause_pledged": 0.0, "p_pause_in_force": 0.0},
             "every site's wait known exactly": {**u, "wait_project_sd": 0.0, "wait_state_sd": 0.0}}
    rows = []
    for name, v in views.items():
        x = summarize(simulate(inputs, v)[0])
        rows.append({"view": name, **{f"no{i + 1}": f"{x.index[i]} ({x['wins'].iloc[i]:.0%} wins, "
                                      f"{x['avg_regret'].iloc[i]:,.0f} regret)" for i in range(3)}})
    v = pd.DataFrame(rows)
    v.to_csv(DATA / "montecarlo_views.csv", index=False)
    print("\nDo the judgement calls change the answer?\n")
    for _, r in v.iterrows():
        print(f"- {r['view']}:\n    {r['no1']}\n    {r['no2']}\n    {r['no3']}")


if __name__ == "__main__":
    main()
