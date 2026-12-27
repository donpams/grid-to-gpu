# Grid to GPU

**Where in the US should a hyperscaler build its next 300 MW AI training campus, and how confident can we be?**

**Answer: lead with Richland Parish, Louisiana, and hold Memphis as a live backup.** Commit only once the tax terms are signed and the utility gives a firm power date. Confidence is moderate: Richland Parish ranks first in 31% of simulated futures, ahead of Memphis at 19%.

![Average value lost against the best site, for 20 US regions. Richland Parish is lowest at $1.5B, then Memphis at $1.7B. Northern Virginia is highest at $7.0B.](docs/images/average-shortfall.png)

## Read more
- [Investment memo](docs/INVESTMENT_MEMO.md): one page
- [Slide deck](docs/grid-to-gpu-deck.pptx): 10 slides
- [Recommendation](docs/RECOMMENDATION.md): the decision rule, tipping points and policy sources
- [Plan](docs/PLAN.md): the rules set before scoring, and what changed along the way

## What I found
- **Taxes and power dates decide it.** Losing Louisiana's sales tax exemption costs $1.4B and hands the lead to Memphis, unless Richland Parish gets power at least 9 months sooner.
- **The largest hub is the worst choice here.** Northern Virginia trails Richland Parish by $5.7B in the base case, mostly because of land and property tax, plus a longer wait for power.
- **The lead survives most changes.** Richland Parish stays first in 10 of 12 scenarios.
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
