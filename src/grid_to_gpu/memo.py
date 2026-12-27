"""Week 7: write the one-page investment memo, docs/INVESTMENT_MEMO.md, from the model's outputs.

Run recommend.py first, then:  uv run python -m grid_to_gpu.memo
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from grid_to_gpu.cashflow import month_of_delay
from grid_to_gpu.recommend import BACKUP, LEAD, analyse
from grid_to_gpu.scorecard import DATA

OUT = Path("docs/INVESTMENT_MEMO.md")


def write(a: dict, cash: pd.DataFrame, cost: pd.DataFrame, low_value: float, low_price: float) -> str:
    if (a["lead"], a["backup"]) != (LEAD, BACKUP):
        raise SystemExit(f"Lead and backup are now {a['lead']} and {a['backup']}. Rewrite the memo's argument first.")
    b = lambda musd: f"${musd / 1000:,.1f}B"
    p, mc, pair = a["p"], a["mc"], (LEAD, BACKUP)
    price = p["compute_value_musd_per_mw_yr"]
    row = lambda label, f: f"| {label} | " + " | ".join(f(r) for r in pair) + " |"
    date = lambda r: pd.Period(cash.power_on[r]).strftime("%B %Y")
    lose = [f"{mc.loses_money[r]:.0%}" for r in pair]
    losses = f"Each loses money in {lose[0]}." if lose[0] == lose[1] else f"They lose money in {lose[0]} and {lose[1]}."
    month = month_of_delay(a["c"], a["site"], a["wait"], p, LEAD)
    return f"""# Investment memo: {p['it_load_mw']:.0f} MW AI campus

Godwin Pammichukwu Emefiele, December 27, 2026. Independent, public data only.

**Choose Richland Parish, Louisiana, as the lead site and keep Memphis as a live backup.** Approve tax negotiations now, and file power requests with both utilities on the same day. Hold the {b(cost.upfront[LEAD])} build until three terms are signed.

## Returns

| Measure | {LEAD} | {BACKUP} |
|---|---|---|
{row("Up-front cost, first servers included", lambda r: b(cost.upfront[r]))}
{row("Present value over 20 years", lambda r: b(cash.npv[r]))}
{row("Annual return, above inflation", lambda r: f"{cash.irr[r]:.0%}")}
{row("Break-even compute price per MW-year", lambda r: f"${cash.cost_per_mw_yr[r]:.1f}M")}

The model prices compute at ${price:.1f}M per MW-year. At ${low_price:.1f}M, {LEAD}'s value drops to {b(low_value)}. A {1 - cash.cost_per_mw_yr[LEAD] / price:.0%} fall wipes it out. Returns are before income tax and debt.

## Terms to sign before building

1. **State sales tax exemption, worth {b(a['loss_exempt'])}.** It is by invitation and requires $200M invested by July 1, 2029. Without it, Memphis is better unless {LEAD} gets power at least {a['backup_wait'] - a['slack_no_exempt']} months sooner.
2. **Parish property tax deal like Meta's, worth {b(a['loss_pilot'])}.**
3. **Firm power date from Entergy, no more than {a['slack_all'] - a['backup_wait']} months after Memphis's.** The model expects power in {date(LEAD)}, and each month of delay costs about ${month:,.0f}M.

## Main risks

- **Power may not be available.** Most new plants approved there are for Meta. Can a second large customer be served? Ask this first.
- **The lead is narrow.** {LEAD} ranks first in {mc.wins[LEAD]:.0%} of 20,000 simulated futures, and Memphis in {mc.wins[BACKUP]:.0%}. {losses} Odds of tax deals are judgement, not data.
"""


def main() -> None:
    a = analyse()
    read = lambda f: pd.read_csv(DATA / f, index_col=0)
    low = pd.read_csv("data/reference/finance_params.csv", index_col="name").low["compute_value_musd_per_mw_yr"]
    case = read("cashflow_scenarios.csv").loc[f"compute worth ${float(low):.1f}M per MW-year"]
    if case.no1 != LEAD:
        raise SystemExit("The lead no longer wins when compute prices are low. Rewrite the memo's risks first.")
    OUT.write_text(write(a, read("cashflow.csv"), read("costs.csv"), case.best_npv, float(low)))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
