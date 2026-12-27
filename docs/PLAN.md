# AI Campus Siting — Project Plan (Week 0 draft, 2026-11-08)

**Question:** Where in the US should a hyperscaler build its next AI training campus, and how confident can we be in that answer?

**Status:** Weeks 1-6 complete (2026-12-27). The recommendation is in [RECOMMENDATION.md](RECOMMENDATION.md). Week 7: the deck and [memo](INVESTMENT_MEMO.md) are done. Next: the README.

## Ground rules
- Public data only. No employer content.
- About 5 hrs/week.
- Every number traces back to a source file and a script. No hand-typed figures.
- Every recommendation states what would change it.

## Framing (draft defaults; confirm in Week 0)
- **Client:** a hyperscaler choosing a site for its own use, not a developer leasing space.
  - Why: revenue barely depends on location for a training campus (latency doesn't matter), so the decision comes down to cost, speed, and risk.
- **Campus:**
  - 300 MW of IT load in phase 1, with land and power headroom to reach 1 GW
  - Liquid-cooled GPU halls
  - Latency-insensitive (training, not inference)
- **Decision metrics:**
  1. Levelized cost per MW-year of IT capacity over 20 years (capex + opex, discounted)
  2. Time-to-power: months until the grid or on-site generation can deliver 300 MW
  3. Value of speed: each month of delay costs idle GPUs and lost compute. Converting delay into dollars lets metrics 1 and 2 combine into one NPV.
  4. Risk: water stress, climate hazards, and regulatory or political exposure
- **Candidates:** about 20 named regions (draft list below).

## Draft candidate regions (edit freely)
Northern Virginia (Loudoun/Prince William) · Columbus/New Albany OH · Atlanta GA · Dallas–Fort Worth TX · Abilene TX · Phoenix AZ · Reno NV · Eagle Mountain UT · Council Bluffs/Des Moines IA · Omaha NE · Quincy WA · Hillsboro OR · Chicago suburbs IL · Memphis TN · Cheyenne WY · Ellendale ND · Richland Parish LA · Mount Pleasant WI · western Pennsylvania · New Mexico (Albuquerque area)

## Repo
- Name: `grid-to-gpu`
- Stack: Python with uv, pandas, numpy, pytest, matplotlib/plotly
- Deliverables are listed under Weeks 7–8.

## Weekly plan
- **Week 0 — Framing.** Confirm client, campus size, metrics, and region list. Build the issue tree (MECE: power · water · land & permitting · connectivity · incentives & tax · climate & hazard · workforce). Set up the repo.
- **Week 1 — Data.** One loader per source, each with validation checks that fail loudly. Candidate sources:
  - EIA: industrial electricity prices, generation mix, carbon intensity
  - LBNL: interconnection-queue data (as a proxy for time-to-power)
  - WRI Aqueduct: water stress
  - FEMA National Risk Index: climate and natural hazards
  - State data-center tax incentives
  - Land cost proxy
  - Fiber/backbone proxy
  - Verify every source's current edition before using it.
- **Week 2 — Screening scorecard.** Weighted multi-criteria score for all regions, plus a weight-sensitivity check: for each region, what weights would make it #1? This guards against tuning the weights to reach a preferred answer.
- **Week 3 — Cost model.**
  - Capex: shell, electrical, and cooling, adjusted by a regional construction-cost index
  - Opex: power dominates (IT MW × 8,760 h × PUE × $/MWh); also water, labor, and property tax net of incentives
- **Week 4 — Financial model.** A 20-year discounted cash flow per region. Outputs: levelized cost per MW-year, NPV including the value of speed, and payback.
- **Week 5 — Uncertainty.** Monte Carlo over power price, time-to-power, construction cost, discount rate, and GPU utilization. A tornado chart shows which inputs move the ranking most.
- **Week 6 — Recommendation.** Identify which sites are robust (top 3 in most scenarios) and which are fragile. Then answer: "What would have to be true for site X to win?"
- **Week 7 — Communication.**
  - A 10-slide consulting-style deck (action titles, one message per slide)
  - A one-page investment memo
  - A README
- **Week 8 — Polish.**
  - Optional interactive scenario page (move the sliders, watch the ranking change)
  - A "what could go wrong with this analysis" writeup
  - A LinkedIn post

## Decisions (locked 2026-11-08)
1. **Client:** a hyperscaler siting its own campus. The objective is cost + speed + risk, not lease IRR.
2. **Campus:** 300 MW of IT load in phase 1, expandable to 1 GW.
3. **Regions:** the draft list of 20, unchanged for now. Final cut comes after the hard screens in Week 1.
4. **Centerpiece:** deck + financial model. The interactive page is optional, in Week 8.

**Known soft spot:** the value-of-speed input ($ lost per MW per month of delay) has no good public source. It will be a scenario input with a stated low/base/high range, never a single hidden number. The deck must show whether the ranking survives across that range.

## Scorecard rules (locked 2026-12-27, before any ranking was computed)
The input data had been seen by then, but no combined score had.

| Factor | Measure (lower is better) | Weight |
|---|---|---|
| Power price | 2025 state industrial price, $/MWh | 30% |
| Time-to-power | Estimated months from request to operation | 30% |
| Tax on servers | Rate a new project pays today | 15% |
| Water stress | Worse of the current and 2050 scores | 10% |
| Natural hazards | Building loss rate excluding inland flooding | 5% |
| Land cost | Midpoint of the low and high estimates | 5% |
| Risk of losing the tax break | Percentage points of tax that would be added, if there is high repeal pressure; otherwise 0 | 5% |

- **Scoring:** each factor runs from 100 (best of the 20) to 0 (worst), in proportion to the gap. The total is the weighted average.
- **No double counting:** a state that has already lost its tax break is penalized under "tax on servers" only. It has nothing left to lose.
- **Screens are flags in Week 2, not removals:** the fiber and 6-year power evidence is indirect, so a region that fails is marked and stays visible.
- **Robustness checks:** move each weight alone until the winner changes; draw random weightings; rescore using ranks instead of gaps.

## Value of speed (resolved 2026-12-27)
The soft spot above now has a public source: prices paid for AI capacity on five-year contracts, in $M per MW-year. Low 9.7 (Microsoft-IREN, 2025), base 13.3 (OpenAI-Oracle), high 22 (IREN, Nov 2026). A month of delay costs the discounted profit lost, not the full revenue. The discount rate is 8% after inflation, tested at 6% and 10%.

## Property tax (added 2026-12-27)
Added before the Monte Carlo because it is the largest cost gap between sites. The base case counts a reduction only if state law guarantees it or a data center in that county already has one. Memphis and Dallas therefore pay full tax in the base case.

## Policy update (2026-12-27)
A check before writing the recommendation found that New Mexico's incoming governor has pledged a day-one pause on large data centers, and that 2027 bills target the bonds behind its tax breaks. The base case stopped counting that deal, and the lead moved from Albuquerque to Richland Parish. The same check made Louisiana's exemption invitation-only, raised Iowa's repeal risk and added possible statewide pauses to the Monte Carlo.
