"""Week 6: tipping points, the value of a backup site, and docs/RECOMMENDATION.md.

Run the loaders first, then:  uv run python -m grid_to_gpu.recommend
Every number in the document is computed here. If the leading site or best backup changes, the run
stops, because the written argument would no longer match the numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from grid_to_gpu.cashflow import cash_flow, prepare, pv
from grid_to_gpu.montecarlo import collect, months_until, npv, read_uncertainty, simulate, summarize
from grid_to_gpu.scorecard import DATA

LEAD, BACKUP = "Richland Parish", "Memphis"
DOC = Path("docs/RECOMMENDATION.md")


def site_npv(c, site, p, region: str, wait: float, **changes) -> float:
    """Base-case NPV of one site at a given wait, with any of its site facts changed."""
    q = site.loc[region].copy()
    for k, v in changes.items():
        q[k] = v
    cost, mw = cash_flow(c.loc[region], q, wait, p)
    return pv(mw * p["compute_value_musd_per_mw_yr"] / 12 - cost, p["discount_rate"])


def latest_wait(target: float, value_at, lo: int, hi: int = 150) -> int | None:
    """Longest wait (whole months) at which a site is still worth at least the target. None if never."""
    ok = [m for m in range(lo, hi + 1) if value_at(m) >= target]
    return max(ok) if ok else None


def what_must_be_true(c, site, wait, p, lead: str) -> pd.DataFrame:
    """For every other site: the one change that would make it match the leader."""
    target = site_npv(c, site, p, lead, wait[lead])
    build = round(p["construction_months"])
    rows = []
    for r in c.index:
        if r == lead:
            continue
        w = latest_wait(target, lambda m, r=r: site_npv(c, site, p, r, m), build)
        rows.append({"region": r, "gap_musd": target - site_npv(c, site, p, r, wait[r]),
                     "wait_now": round(wait[r]), "wait_needed": w})
    return pd.DataFrame(rows).sort_values("gap_musd").reset_index(drop=True)


def visible_npv(inputs: dict, drawn: dict, know_dates: bool) -> pd.DataFrame:
    """What the client could work out before committing: tax outcomes are known, power dates maybe, the rest is not."""
    site, p, f = inputs["site"], inputs["p"], inputs["f"]
    c = prepare()[0]
    draws = len(drawn["discount rate"])
    out = {}
    for r in site.index:
        q = site.loc[r]
        wait = drawn[f"{r}: wait for power"] if know_dates else np.full(draws, np.median(drawn[f"{r}: wait for power"]))
        build = round(p["construction_months"])
        out[r] = npv({
            "rate": np.full(draws, p["discount_rate"]), "value": p["compute_value_musd_per_mw_yr"], "mw": p["it_load_mw"],
            "life": np.full(draws, p["it_life_years"]), "start": np.maximum(np.round(wait), build), "build": build,
            "land": c.loc[r, "land"], "facility": c.loc[r, "facility"] + c.loc[r, "cooling_extra"], "it": c.loc[r, "it"],
            "tax_now": drawn[f"{r}: sales tax rate"], "tax_full": q["equipment_tax_pct_lapsed"],
            "exempt_until": months_until(q["benefit_ends"]), "refresh_taxed": q["refresh_taxed"] == "yes",
            "yearly": c.loc[r, "yearly"], "property_full": q["property_full"],
            "relief_share": q["relief_offered"] * drawn[f"{r}: tax deal"], "relief_years": q["relief_years"],
        })
    return pd.DataFrame(out)


def backup_values(actual: pd.DataFrame, seen: pd.DataFrame, lead: str) -> pd.Series:
    """Average gain from holding each backup: pick whichever of the two looks better, against always building at the lead."""
    gains = {r: np.where(seen[r] > seen[lead], actual[r] - actual[lead], 0.0).mean() for r in actual if r != lead}
    return pd.Series(gains).sort_values(ascending=False)


def analyse() -> dict:
    c, site, wait, _, p, _ = prepare()
    inputs, u = collect(), read_uncertainty()
    actual, drawn = simulate(inputs, u)
    mc = summarize(actual)
    lead = mc.index[0]
    taxes = backup_values(actual, visible_npv(inputs, drawn, False), lead)
    dates = backup_values(actual, visible_npv(inputs, drawn, True), lead)
    at = lambda **k: site_npv(c, site, p, lead, wait[lead], **k)
    base = at()
    no_exempt = {"equipment_tax_pct_now": site.loc[lead, "equipment_tax_pct_lapsed"]}
    backup = dates.index[0]
    target = site_npv(c, site, p, backup, wait[backup])
    lo = round(p["construction_months"])
    slack = lambda **k: latest_wait(target, lambda m: site_npv(c, site, p, lead, m, **k), lo)
    seen = visible_npv(inputs, drawn, True)
    return {"c": c, "site": site, "wait": wait, "p": p, "mc": mc, "lead": lead, "backup": backup, "base": base,
            "loss_exempt": base - at(**no_exempt), "loss_pilot": base - at(relief_share=0.0),
            "slack_all": slack(), "slack_no_exempt": slack(**no_exempt), "slack_no_pilot": slack(relief_share=0.0),
            "backup_wait": round(wait[backup]), "taxes": taxes, "dates": dates,
            "switch": float((seen[backup] > seen[lead]).mean()), "needs": what_must_be_true(c, site, wait, p, lead)}


def write(a: dict) -> str:
    if (a["lead"], a["backup"]) != (LEAD, BACKUP):
        raise SystemExit(f"Lead and backup are now {a['lead']} and {a['backup']}. Rewrite the argument in recommend.py first.")
    b = lambda x: f"${x / 1000:,.1f}B"
    mc, land = a["mc"], a["c"]["land"]
    late = lambda m: (f"up to {m - a['backup_wait']} months later than Memphis's" if m and m >= a["backup_wait"]
                      else f"at least {a['backup_wait'] - m} months earlier than Memphis's" if m else "not enough at any date")
    needs = a["needs"].head(8)
    rows = "\n".join(
        f"| {r.region} | {b(r.gap_musd)} | " + (f"{int(r.wait_needed)} months (now {r.wait_now})" if pd.notna(r.wait_needed)
        else f"No date is early enough (now {r.wait_now})") + " |" for r in needs.itertuples())
    top = "\n".join(f"| {r} | {m.wins:.0%} | {m.top3:.0%} | {b(m.avg_regret)} |" for r, m in
                    pd.concat([mc.head(6), mc.tail(3)]).iterrows())
    return f"""# Recommendation: where to build the 300 MW campus

*Generated by `src/grid_to_gpu/recommend.py`. Policy facts checked 27 December 2026.*

**Lead with Richland Parish, Louisiana. Hold Memphis as a live backup. Don't commit to either until the tax terms are signed and the utility has given a firm power date.**

## Why Richland Parish
- **Best base case.** It is worth {b(a['base'])} in today's money, {b(needs.gap_musd.iloc[0])} more than the next site.
- **Best across 20,000 simulated futures.** It has the lowest average shortfall against whichever site turns out best ({b(mc.avg_regret.iloc[0])}).
- **It isn't a sure thing.** It ranks first in only {mc.wins.iloc[0]:.0%} of those futures. That is why the backup matters.

| Site | Ranks first | In top three | Average shortfall vs the best site |
|---|---|---|---|
{top}

## What to pin down before committing
| Term | What losing it costs | Richland Parish still beats Memphis if its power date is |
|---|---|---|
| Everything as assumed | | {late(a['slack_all'])} |
| State sales tax exemption (invitation-only since October 2026) | {b(a['loss_exempt'])} | {late(a['slack_no_exempt'])} |
| Parish property tax deal like Meta's | {b(a['loss_pilot'])} | {late(a['slack_no_pilot'])} |

The sales tax exemption is the term that matters most. Without it, Memphis is the better site unless Richland Parish gets power well ahead.

## What the backup is worth
If the client learns the tax outcomes first and then picks the better site, holding Memphis adds {b(a['taxes'][BACKUP])} on average. With firm power dates as well, it adds {b(a['dates'][BACKUP])}, and Memphis is chosen {a['switch']:.0%} of the time. The second figure is an upper limit, because a utility's promised date can still slip. Buying Memphis's land early would tie up about ${land[BACKUP]:,.0f}M, most of it recoverable.

## What would have to be true for another site to win
| Site | Behind by | Or it would need power within |
|---|---|---|
{rows}

**Albuquerque** is the one to watch. It would lead if New Mexico still granted its bond deal, but the incoming governor has pledged to pause new large projects on her first day, and 2027 bills would limit or bar those bonds.

## What to do next
1. **Now:** ask Louisiana Economic Development for an invitation to the exemption. The law requires $200M to be invested by 1 July 2029.
2. **Now:** file power requests with Entergy Louisiana and with Memphis's utility on the same day, and ask each for a firm date.
3. **Next:** negotiate property tax terms with both. Memphis's standard deal is worth asking for, though no large data center there is known to have it.
4. **Then:** commit using the table above. Revisit New Mexico after its 2027 session.

## What this analysis can't see
- **Who gets the power.** Meta is building in Richland Parish, and most new generation approved there is for Meta. Whether a second 300 MW customer can be served, and when, is the biggest open question.
- **Room to grow to 1 GW** was not scored.
- **Wait times** come from power plants joining the grid, not from data centers. Memphis has no completed large projects in the data, so its wait is a regional average.
- **Local politics in Tennessee.** At least nine cities and counties there have adopted pauses. Check Memphis and Shelby County before spending money.
- **Odds of tax deals and pauses** are our judgement, not data.
- **Returns** assume today's compute prices for 20 years. Trust the gaps between sites more than the totals.

## Policy sources
- New Mexico: [Santa Fe New Mexican](https://www.santafenewmexican.com/news/local_news/new-mexico-lawmakers-draft-data-center-ground-rules-for-2027-session/article_dedace49-fa9d-41de-9b7d-cf0a5aa62e05.html), [Alston & Bird on incoming governors](https://www.alston.com/en/insights/publications/2026/12/2026-elections-mean-data-center-development)
- Louisiana: [new exemption conditions](https://929thelake.com/ixp/36/p/louisiana-data-center-tax-break-landry/), [power approval for Meta](https://louisianai.com/briefs/2026-12-17-feature-louisiana-psc-approves-entergy-plan-for-meta-data-center-power)
- All states: [Brownstein data center tracker](https://www.bhfs.com/data-center-tracker/)
- Every other input is sourced row by row in `data/reference/`.
"""


def main() -> None:
    a = analyse()
    a["needs"].round(1).to_csv(DATA / "tipping_points.csv", index=False)
    pd.DataFrame({"tax_outcomes_known": a["taxes"], "power_dates_known_too": a["dates"]}).round(1).to_csv(
        DATA / "backup_value.csv", index_label="backup")
    print("Value of each backup to the lead site, $M:\n")
    print(pd.DataFrame({"taxes known": a["taxes"], "dates too": a["dates"]}).sort_values("dates too", ascending=False).head(6).round(0).to_string())
    DOC.write_text(write(a))
    print(f"\nWrote {DOC}")


if __name__ == "__main__":
    main()
