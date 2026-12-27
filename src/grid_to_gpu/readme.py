"""Week 7: write README.md and its chart from the model's outputs.

Run recommend.py first, then:  uv run python -m grid_to_gpu.readme
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from grid_to_gpu.recommend import BACKUP, LEAD, analyse
from grid_to_gpu.scorecard import DATA

OUT, CHART = Path("README.md"), Path("docs/images/average-shortfall.png")
INK, MUTED, LEAD_C, BACK_C, REST_C = "#13233A", "#5F6B7E", "#C84B0C", "#1D62B0", "#A9B4C2"


def chart(mc: pd.DataFrame, path: Path = CHART) -> None:
    """Average shortfall for all 20 regions, best at the top."""
    d = mc.sort_values("avg_regret", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 7.4), dpi=160)
    colors = [{LEAD: LEAD_C, BACKUP: BACK_C}.get(r, REST_C) for r in d.index]
    ax.barh(d.index, d.avg_regret / 1000, color=colors, height=.68)
    for y, (r, v) in enumerate(d.avg_regret.items()):
        ax.text(v / 1000 + .07, y, f"${v / 1000:.1f}B", va="center", fontsize=10.5, color=INK,
                fontweight="bold" if r in (LEAD, BACKUP) else "normal")
    for t, r in zip(ax.get_yticklabels(), d.index):
        t.set(color=INK, fontsize=11, fontweight="bold" if r in (LEAD, BACKUP) else "normal")
    ax.set_xlim(0, d.avg_regret.max() / 1000 * 1.1)
    ax.xaxis.set_visible(False)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.margins(y=.01)
    fig.text(.02, .965, f"{LEAD} is the best bet across 20,000 simulated futures", fontsize=15, fontweight="bold", color=INK)
    fig.text(.02, .932, "Average value lost against whichever site turns out best. Lower is better.", fontsize=11, color=MUTED)
    fig.subplots_adjust(left=.27, right=.98, top=.91, bottom=.02)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def write(a: dict, scenarios: pd.DataFrame) -> str:
    if (a["lead"], a["backup"]) != (LEAD, BACKUP):
        raise SystemExit(f"Lead and backup are now {a['lead']} and {a['backup']}. Rewrite the README's argument first.")
    b = lambda musd: f"${musd / 1000:,.1f}B"
    mc, p = a["mc"], a["p"]
    return f"""# Grid to GPU

**Where in the US should a hyperscaler build its next {p['it_load_mw']:.0f} MW AI training campus, and how confident can we be?**

**Answer: lead with Richland Parish, Louisiana, and hold Memphis as a live backup.** Commit only once the tax terms are signed and the utility gives a firm power date. Confidence is moderate: Richland Parish ranks first in {mc.wins[LEAD]:.0%} of simulated futures, ahead of Memphis at {mc.wins[BACKUP]:.0%}.

![Average value lost against the best site, for 20 US regions. Richland Parish is lowest at {b(mc.avg_regret[LEAD])}, then Memphis at {b(mc.avg_regret[BACKUP])}. Northern Virginia is highest at {b(mc.avg_regret['Northern Virginia'])}.]({CHART.as_posix()})

## Read more
- [Investment memo](docs/INVESTMENT_MEMO.md): one page
- [Slide deck](docs/grid-to-gpu-deck.pptx): 10 slides
- [Recommendation](docs/RECOMMENDATION.md): the decision rule, tipping points and policy sources
- [Plan](docs/PLAN.md): the rules set before scoring, and what changed along the way

## What I found
- **Taxes and power dates decide it.** Losing Louisiana's sales tax exemption costs {b(a['loss_exempt'])} and hands the lead to Memphis, unless Richland Parish gets power at least {a['backup_wait'] - a['slack_no_exempt']} months sooner.
- **The largest hub is the worst choice here.** Northern Virginia trails Richland Parish by {b(a['needs'].set_index('region').gap_musd['Northern Virginia'])} in the base case, mostly because of land and property tax, plus a longer wait for power.
- **The lead survives most changes.** Richland Parish stays first in {(scenarios.no1 == LEAD).sum()} of {len(scenarios)} scenarios.
- **Policy can overturn a model.** Albuquerque led until I checked New Mexico's politics before writing the recommendation. Its tax deal is now threatened, so the base case no longer counts on it.

## How it works
1. **Scorecard.** Seven weighted factors for 20 regions. I fixed the weights before computing any score, though I had already seen the input data.
2. **Cash flow.** A monthly model over 20 years, covering land, construction, servers, power, taxes and the cost of delay.
3. **Simulation.** 20,000 futures that vary waits, taxes, prices, costs and state pauses on new data centers.

The loaders stop with an error if a source changes its units, version or coverage. The documents are written by scripts, which refuse to run if the winning sites change.

## What it can't tell you
- **Whether the power is available.** Most new generation approved in Richland Parish is for Meta. Whether a second large customer can be served is the biggest open question.
- **True waits for a data center.** The wait times come from power plants joining the grid. Memphis has no completed large projects in the data, so its figure is a regional average.
- **The real odds of a tax deal or a pause.** Those are my judgement.
- **Future compute prices.** Today's are held flat for 20 years, so trust the gaps between sites more than the totals. Returns are before income tax and debt.
- **Factors I planned but didn't score:** room to grow to 1 GW, carbon intensity, grid reliability, local climate and labor supply.

## Run it
You need [uv](https://docs.astral.sh/uv/) and a free [EIA API key](https://www.eia.gov/opendata/register.php).

```bash
git clone https://github.com/donpams/grid-to-gpu.git
cd grid-to-gpu
uv sync
uv run pytest                          # works without any downloads
echo "EIA_API_KEY=your-key" > .env     # ignored by git
```

Download `LBNL_Ix_Queue_Data_File_thru2025.xlsx` from [Berkeley Lab](https://emp.lbl.gov/queues) into `data/raw/`, because the site blocks scripted downloads. Then run everything:

```bash
uv run grid-to-gpu
```

## Data
| Source | Used for |
|---|---|
| [EIA](https://www.eia.gov/opendata/) | Industrial power prices |
| [Berkeley Lab, Queued Up](https://emp.lbl.gov/queues) (CC BY 4.0, with GridTracker) | Waits for power |
| [FEMA National Risk Index](https://hazards.fema.gov/nri/) | Natural hazards |
| [WRI Aqueduct 4.0](https://www.wri.org/aqueduct) (CC BY 4.0) | Water stress |
| State law, public filings and news, sourced row by row in [`data/reference/`](data/reference) | Taxes, land, fiber, costs and compute prices |

Policy facts were checked on December 27, 2026. This is an independent project using public data only. It is not investment advice.
"""


def main() -> None:
    a = analyse()
    chart(a["mc"])
    OUT.write_text(write(a, pd.read_csv(DATA / "cashflow_scenarios.csv", index_col=0)))
    print(f"Wrote {OUT} and {CHART}")


if __name__ == "__main__":
    main()
