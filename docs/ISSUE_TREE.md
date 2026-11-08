# Issue Tree — AI Campus Siting

**Governing question:** Which US region minimizes the risk-adjusted 20-year cost of delivering 300 MW of AI training capacity (expandable to 1 GW), counting the cost of delay?

The analysis has two stages, the same way site-selection consultants work:
1. **Hard screens (pass/fail).** These remove regions that can't work at all. They are set *before* looking at the data, so they can't be tuned to favor a site. (This is the same idea as Bird Strike Radar's airport-selection rule: choose on eligibility, never on the outcome.)
2. **Scored factors.** Regions that pass are compared on cost, speed and risk. These feed the scorecard (Week 2) and the cash-flow model (Weeks 3–5).

---

## 1. Power — will it get 300 MW, how soon, and at what price?
- **Screen:** a credible path to 300 MW within 6 years, either through the grid or on-site generation.
- **Scored:**
  - Industrial power price ($/MWh) — EIA
  - Time-to-power proxy: interconnection-queue backlog and typical wait in that grid region — LBNL
  - Expansion headroom to 1 GW
  - Carbon intensity of local generation, for corporate climate targets — EIA
- **Why it leads:** power is about 60–70% of operating cost and is the main schedule risk.

## 2. Water & cooling — can it be cooled without a water fight?
- **Screen:** not in the highest water-stress category, unless the design assumes closed-loop or dry cooling (which carries a cost penalty).
- **Scored:**
  - Baseline water stress — WRI Aqueduct
  - Climate: cooling-degree days, which affect PUE — NOAA

## 3. Land & permitting — can it be built here on schedule?
- **Scored:**
  - Land cost proxy
  - Regional construction-cost index
  - Permitting and local-opposition signals, such as moratoria or zoning fights reported in news (qualitative score)

## 4. Incentives & tax — what does the state give back or take?
- **Scored:**
  - Sales-tax exemption on servers and equipment (large, because GPUs are refreshed every 4–5 years)
  - Property-tax treatment
  - Incentive durability: sunset dates, recent repeal attempts

## 5. Connectivity — is fiber good enough?
- **Screen only:** reachable from long-haul fiber. Training traffic doesn't need low latency, so this is pass/fail rather than scored.

## 6. Hazard & resilience — what could take it offline?
- **Scored:**
  - Expected annual loss from natural hazards — FEMA National Risk Index
  - Grid reliability (outage frequency/duration) — EIA

## 7. Workforce — can it be staffed during construction and operation?
- **Scored, low weight:** electricians and construction labor within commuting range — BLS

---

## How the branches reach the decision
- Power price, PUE (from climate), water, tax and labor → **opex**
- Construction cost and land → **capex**
- Time-to-power × value of speed → **delay cost**
- Hazards → **expected loss** and a **risk flag**
- Total: **levelized cost per MW-year** and **NPV**, compared across regions under uncertainty (Week 5)

## MECE check
- **Mutually exclusive:** each cost lands in exactly one branch.
  - Climate affects cooling (branch 2) but not hazard risk (branch 6). Branch 6 uses expected loss from events only.
  - Grid reliability (branch 6) is kept separate from time-to-power (branch 1).
- **Collectively exhaustive:** anything not covered (latency to users, end-customer demand) is excluded deliberately. Both are irrelevant for a training campus and are stated in the README as out of scope.
