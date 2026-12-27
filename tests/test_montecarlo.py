"""Tests for the Monte Carlo, on two made-up sites (no processed data files needed)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from grid_to_gpu.cashflow import cash_flow, pv
from grid_to_gpu.montecarlo import drivers, months_until, npv, read_uncertainty, simulate, summarize

REF = Path(__file__).parents[1] / "data" / "reference"
CERTAIN = {**dict.fromkeys(["wait_project_sd", "wait_state_sd", "price_state_sd", "price_national_sd",
                            "construction_sd", "property_tax_sd", "p_repeal_high_pressure", "p_repeal_low_pressure",
                            "p_paused_reopens", "p_pause_pledged", "p_pause_in_force"], 0.0),
           **dict.fromkeys(["p_deal_precedent", "p_deal_statutory", "p_deal_possible", "p_deal_threatened", "p_invited"], 1.0)}


@pytest.mark.parametrize("life", [3, 5, 7])
@pytest.mark.parametrize("ends,refresh", [(None, "no"), ("2031-12-31", "no"), (None, "yes")])
def test_formula_matches_the_month_by_month_model(life, ends, refresh):
    p = {"it_load_mw": 100, "it_life_years": life, "construction_months": 24, "operating_years": 20}
    cost = pd.Series({"facility": 1000.0, "cooling_extra": 0.0, "land": 50.0, "it": 2000.0, "yearly": 120.0})
    site = pd.Series({"exemption_status": "open", "equipment_tax_pct_now": 1.0, "equipment_tax_pct_lapsed": 9.0,
                      "benefit_ends": ends, "refresh_taxed": refresh, "repeal_pressure": "low",
                      "property_full": 12.0, "relief_share": 0.75, "relief_years": 10.0})
    spent, mw = cash_flow(cost, site, 40, p)
    fast = npv({"rate": np.array([0.08]), "value": 12.0, "mw": 100, "life": np.array([life]), "start": np.array([40]),
                "build": np.array([24]), "land": 50.0, "facility": 1000.0, "it": 2000.0, "tax_now": 1.0, "tax_full": 9.0,
                "exempt_until": months_until(ends), "refresh_taxed": refresh == "yes", "yearly": 120.0,
                "property_full": 12.0, "relief_share": 0.75, "relief_years": 10.0})[0]
    assert fast == pytest.approx(pv(mw * 12.0 / 12 - spent, 0.08))


def test_benefit_end_month():
    assert months_until("2031-12-31") == 60   # January 2032 is the first taxed month
    assert months_until(None) == np.inf


@pytest.fixture
def inputs():
    r = ["good", "bad"]
    site = pd.DataFrame({"state": ["AA", "BB"], "repeal_pressure": ["low", "low"], "land_low_musd": [10.0, 10.0],
                         "land_high_musd": [10.0, 10.0], "relief_basis": ["precedent", "none"], "relief_offered": [1.0, 0.0],
                         "relief_years": [30.0, 0.0], "property_full": [50.0, 50.0], "equipment_tax_pct_now": [0.0, 0.0],
                         "equipment_tax_pct_lapsed": [8.0, 8.0], "exemption_status": ["negotiated", "open"],
                         "benefit_ends": [None, None], "refresh_taxed": ["no", "no"], "pause": ["none", "none"]}, index=r)
    ranges = pd.concat([pd.read_csv(REF / "cost_params.csv"), pd.read_csv(REF / "finance_params.csv")]).set_index("name")
    both = lambda *v: pd.Series(v, index=r)
    return {"site": site, "ranges": ranges, "p": ranges["base"].astype(float).to_dict(), "index": both(1.0, 1.0),
            "f": pd.DataFrame({"time_to_power": [48.0, 48.0], "power_price": [70.0, 70.0], "hazard": [1.0, 1.0]}, index=r),
            "evidence": both(0.1, 0.9), "waterless": both(False, False)}


def test_same_seed_same_answer(inputs):
    u = read_uncertainty()
    a, b = (simulate(inputs, u, draws=200, seed=3)[0] for _ in range(2))
    pd.testing.assert_frame_equal(a, b)


def test_only_the_deal_separates_these_sites(inputs):
    n, _ = simulate(inputs, CERTAIN, draws=500)
    assert (n["good"] > n["bad"]).all()                        # deal always granted: no property tax
    n, _ = simulate(inputs, {**CERTAIN, "p_deal_precedent": 0.0}, draws=500)
    assert (n["good"] < n["bad"]).all()                        # deal lost: sales tax and property tax both bite


def test_thin_data_means_wider_waits(inputs):
    u = {**CERTAIN, "wait_state_sd": 0.3}
    _, x = simulate(inputs, u, draws=5000)
    assert np.std(np.log(x["good: wait for power"])) > 2 * np.std(np.log(x["bad: wait for power"]))
    assert np.median(x["good: wait for power"]) == pytest.approx(48, rel=0.03)


def test_a_pause_only_ever_adds_delay(inputs):
    inputs["site"].loc["bad", "pause"] = "pledged"
    _, x = simulate(inputs, {**CERTAIN, "p_pause_pledged": 1.0}, draws=2000)
    assert (x["good: wait for power"] == 48).all()
    assert x["bad: wait for power"].min() >= 48 and x["bad: wait for power"].max() <= 66


def test_not_being_invited_means_full_sales_tax(inputs):
    inputs["site"].loc["bad", "exemption_status"] = "invitation"
    _, x = simulate(inputs, {**CERTAIN, "p_invited": 0.0}, draws=100)
    assert (x["bad: sales tax rate"] == 8.0).all()


def test_summary_and_drivers(inputs):
    n, x = simulate(inputs, {**CERTAIN, "p_deal_precedent": 0.5}, draws=2000)
    s = summarize(n)
    assert s["wins"].sum() == pytest.approx(1)
    assert (s["avg_regret"] >= 0).all()
    d = drivers(n, x, "good", "bad")
    assert d["swing"].abs().is_monotonic_decreasing
    assert set(d["input"].head(2)) == {"good: tax deal", "good: sales tax rate"}


def test_uncertainty_table_is_labelled():
    u = pd.read_csv(REF / "uncertainty.csv")
    assert set(u["kind"]) == {"measured", "assumption"}
    assert all(k == "assumption" for k in u.loc[u["name"].str.startswith("p_"), "kind"])   # odds are judgement
    assert set(read_uncertainty()) == set(CERTAIN)
