"""Week 2 screening scorecard: a first weighted ranking of all regions, and how fragile it is.

Run the five loaders first, then:  uv run python -m grid_to_gpu.scorecard
Outputs in data/processed: scorecard.csv, scorecard_robustness.csv, scorecard_what_ifs.csv

The rules (weights, scoring, flags) were locked in docs/PLAN.md before any ranking was computed.
This is a screen, not the answer: it compares regions on points. Weeks 3-5 replace points with dollars.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from grid_to_gpu.regions import REGIONS

DATA = Path("data/processed")
PRICE_YEAR = 2025
WEIGHTS = {
    "power_price": 0.30, "time_to_power": 0.30, "server_tax": 0.15, "water": 0.10,
    "hazard": 0.05, "land": 0.05, "tax_repeal_risk": 0.05,
}
MAX_WAIT_MONTHS = 72     # the issue tree's 6-year power screen
THIN_EVIDENCE = 0.25     # below this weight, the wait is mostly the grid region's figure, not the state's
DRAWS, SEED = 100_000, 7


class ScorecardError(ValueError):
    """The inputs can't be combined into a fair comparison."""


def load(data: Path = DATA) -> dict[str, pd.DataFrame]:
    names = {"price": "eia_industrial_prices", "wait": "lbnl_time_to_power", "site": "site_factors",
             "water": "aqueduct_water", "hazard": "fema_hazard"}
    missing = [f"{n}.csv" for n in names.values() if not (data / f"{n}.csv").exists()]
    if missing:
        raise SystemExit(f"Missing {missing} in {data}. Run the loaders first.")
    return {k: pd.read_csv(data / f"{n}.csv") for k, n in names.items()}


def factors(t: dict[str, pd.DataFrame], regions: dict[str, str] = REGIONS) -> pd.DataFrame:
    """One row per region, one column per factor in real units, lower is better. Plus flags."""
    price = t["price"].query("year == @PRICE_YEAR").set_index("state")["price_usd_per_mwh"]
    wait = t["wait"].set_index("state")
    site, water, hazard = (t[k].set_index("region") for k in ("site", "water", "hazard"))
    state = pd.Series(regions)

    df = pd.DataFrame(index=state.index)
    df["power_price"] = state.map(price)
    df["time_to_power"] = state.map(wait["wait_months_est"])
    df["server_tax"] = site["equipment_tax_pct_now"]
    df["water"] = water[["stress_score_now", "stress_score_2050"]].max(axis=1)
    df["hazard"] = hazard["building_loss_rate_ex_flood_bp"]
    df["land"] = site[["land_low_musd", "land_high_musd"]].mean(axis=1)
    at_stake = site["equipment_tax_pct_lapsed"] - site["equipment_tax_pct_now"]
    df["tax_repeal_risk"] = at_stake.where(site["repeal_pressure"] == "high", 0.0)
    if df.isna().any().any():
        raise ScorecardError(f"missing inputs:\n{df[df.isna().any(axis=1)]}")

    flags = {
        "slow power": df["time_to_power"] > MAX_WAIT_MONTHS,
        "thin wait data": state.map(wait["weight_on_state"]) < THIN_EVIDENCE,
        "fiber unproven": site["fiber_screen"].reindex(df.index) != "pass",
        "needs waterless cooling": water["needs_waterless_cooling"].reindex(df.index).astype(bool),
    }
    df["flags"] = ["; ".join(n for n, f in flags.items() if f[r]) for r in df.index]
    return df


def to_points(f: pd.DataFrame, method: str = "gap") -> pd.DataFrame:
    """0-100 per factor, 100 is best. "gap" keeps distances; "rank" keeps only the order."""
    x = f[list(WEIGHTS)].astype(float)
    if method == "rank":
        x = x.rank(method="average")
    elif method != "gap":
        raise ScorecardError(f"unknown method {method!r}")
    spread = x.max() - x.min()
    return 100 * (x.max() - x) / spread.where(spread > 0, np.inf)


def total(points: pd.DataFrame, weights: dict[str, float] = WEIGHTS) -> pd.Series:
    if set(weights) != set(points.columns) or min(weights.values()) < 0 or abs(sum(weights.values()) - 1) > 1e-9:
        raise ScorecardError("weights must cover every factor, be non-negative and sum to 1")
    return points @ pd.Series(weights)


def flip_points(points: pd.DataFrame, weights: dict[str, float] = WEIGHTS) -> pd.DataFrame:
    """Move one weight at a time (the others share the rest in proportion). When does the winner change?

    Scores are straight lines in the moved weight, so each crossing is solved exactly.
    """
    winner = total(points, weights).idxmax()
    rows = []
    for k, w in weights.items():
        rest = sum(points[j] * v for j, v in weights.items() if j != k) / (1 - w)
        # lead of the winner over each rival at weight x:  a + b*x
        a = rest[winner] - rest.drop(winner)
        b = (points.loc[winner, k] - points[k].drop(winner)) - a
        cross = (-a / b.where(b != 0)).dropna()
        eps = 1e-9  # a tie exactly at 0% or 100% is not a change of winner
        below, above = cross[(cross > eps) & (cross < w)], cross[(cross > w) & (cross < 1 - eps)]
        rows.append({
            "factor": k, "weight": w,
            "winner_holds_down_to": below.max() if len(below) else 0.0,
            "then_below": below.idxmax() if len(below) else "",
            "winner_holds_up_to": above.min() if len(above) else 1.0,
            "then_above": above.idxmin() if len(above) else "",
        })
    return pd.DataFrame(rows)


def random_weights(points: pd.DataFrame, draws: int = DRAWS, seed: int = SEED) -> pd.DataFrame:
    """Share of random weightings each region wins or places top 5. Every mix of weights is equally likely."""
    w = np.random.default_rng(seed).dirichlet(np.ones(points.shape[1]), size=draws)
    scores = w @ points.to_numpy().T
    order = np.argsort(-scores, axis=1)
    n = len(points)
    return pd.DataFrame({
        "wins_random_weights": np.bincount(order[:, 0], minlength=n) / draws,
        "top5_random_weights": np.bincount(order[:, :5].ravel(), minlength=n) / draws,
    }, index=points.index)


def what_ifs(t: dict[str, pd.DataFrame], regions: dict[str, str] = REGIONS) -> pd.DataFrame:
    """Rescore with the two shakiest inputs replaced. Added after the first ranking, because its
    winner turned out to depend on both. It changes no rule or weight in the main score."""
    base = factors(t, regions)
    site = t["site"].set_index("region")
    thin = pd.Series(regions).map(t["wait"].set_index("state")["weight_on_state"]) < THIN_EVIDENCE
    typical = base.loc[~thin, "time_to_power"].median()
    deal = site.index[site["exemption_status"] == "negotiated"]

    slow = base.copy()
    slow.loc[thin, "time_to_power"] = slow.loc[thin, "time_to_power"].clip(lower=typical)
    taxed = base.copy()
    taxed.loc[deal, "server_tax"] = site.loc[deal, "equipment_tax_pct_lapsed"]
    both = slow.copy()
    both.loc[deal, "server_tax"] = taxed.loc[deal, "server_tax"]

    cases = {"base case": base,
             f"thin-data regions wait {typical:.0f} months, like the well-measured ones": slow,
             "negotiated tax deal is not granted": taxed, "both": both}
    rows = []
    for name, f in cases.items():
        s = total(to_points(f)).sort_values(ascending=False)
        rows.append({"case": name, **{f"no{i + 1}": f"{s.index[i]} ({s.iloc[i]:.0f})" for i in range(4)}})
    return pd.DataFrame(rows)


def build(t: dict[str, pd.DataFrame], regions: dict[str, str] = REGIONS) -> tuple[pd.DataFrame, pd.DataFrame]:
    f = factors(t, regions)
    pts = to_points(f)
    out = pts.add_suffix("_pts")
    out.insert(0, "score", total(pts))
    out.insert(1, "rank", out["score"].rank(ascending=False, method="min").astype(int))
    out["rank_by_order"] = total(to_points(f, "rank")).rank(ascending=False, method="min").astype(int)
    out = out.join(random_weights(pts)).join(f)
    return out.sort_values("score", ascending=False).rename_axis("region"), flip_points(pts)


def main() -> None:
    t = load()
    out, flips = build(t)
    cases = what_ifs(t)
    out.round(4).to_csv(DATA / "scorecard.csv")
    flips.round(4).to_csv(DATA / "scorecard_robustness.csv", index=False)
    cases.to_csv(DATA / "scorecard_what_ifs.csv", index=False)
    show = out[["rank", "score", "rank_by_order", "wins_random_weights", "top5_random_weights", "flags"]].copy()
    for c in ("wins_random_weights", "top5_random_weights"):
        show[c] = (100 * show[c]).round(0).astype(int).astype(str) + "%"
    show.columns = ["rank", "score", "rank_by_order", "wins", "top5", "flags"]
    print("Scorecard (100 = best on every factor). wins/top5 = share of random weightings:\n")
    print(show.round(1).to_string())
    print(f"\nHow far one weight can move before {out.index[0]} loses first place:\n")
    print(flips.round(2).to_string(index=False))
    print("\nTop four if the shakiest inputs are wrong:\n")
    for _, r in cases.iterrows():
        print(f"- {r['case']}:\n    " + ", ".join(r[f"no{i}"] for i in range(1, 5)))


if __name__ == "__main__":
    main()
