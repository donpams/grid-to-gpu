"""Tests for the cash flow, on made-up regions with round numbers, plus the real parameter table."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from grid_to_gpu.cashflow import FINANCE, cash_flow, evaluate, irr, month_of_delay, pv, tax_rate
from grid_to_gpu.costs import check_params

REF = Path(__file__).parents[1] / "data" / "reference"
P = {"it_load_mw": 100, "it_life_years": 5, "construction_months": 24, "operating_years": 20,
     "discount_rate": 0.08, "compute_value_musd_per_mw_yr": 12}


def site(**over):
    s = {"exemption_status": "open", "equipment_tax_pct_now": 0.0, "equipment_tax_pct_lapsed": 10.0,
         "benefit_ends": None, "refresh_taxed": "no", "repeal_pressure": "low",
         "property_full": 0.0, "relief_share": 0.0, "relief_years": 0.0}
    return pd.Series({**s, **over})


COST = pd.Series({"facility": 1000.0, "cooling_extra": 200.0, "land": 50.0, "it": 2000.0, "yearly": 120.0})


def test_payments_land_in_the_right_months():
    cost, mw = cash_flow(COST, site(), 36, P)
    assert cost[0] == 50 and cost[1:12].sum() == 0         # land first, then nothing
    assert cost[12:36].sum() == pytest.approx(1200)        # 24-month build ends as power arrives
    assert cost[36] == pytest.approx(2000 + 10)            # servers plus a month of running costs
    assert mw[:36].sum() == 0 and (mw[36:276] == 100).all() and mw[276] == 0
    # land is recovered, so it nets to zero before discounting; servers are bought four times
    assert cost.sum() == pytest.approx(1200 + 4 * 2000 + 20 * 120)


def test_power_before_the_build_can_finish_fails():
    with pytest.raises(ValueError, match="before a 24-month build"):
        cash_flow(COST, site(), 12, P)


@pytest.mark.parametrize("over,date,refresh,policy,rate", [
    ({}, "2031-01-01", False, "as written", 0),
    ({"benefit_ends": "2031-12-31"}, "2031-07-01", False, "as written", 0),    # Georgia, first servers
    ({"benefit_ends": "2031-12-31"}, "2036-07-01", True, "as written", 10),    # Georgia, refresh
    ({"refresh_taxed": "yes"}, "2030-07-01", False, "as written", 0),          # Washington, first servers
    ({"refresh_taxed": "yes"}, "2035-07-01", True, "as written", 10),          # Washington, refresh
    ({"repeal_pressure": "high"}, "2031-01-01", False, "repeals pass", 10),
    ({"exemption_status": "paused", "equipment_tax_pct_now": 10.0}, "2031-01-01", False, "as written", 10),
    ({"exemption_status": "paused", "equipment_tax_pct_now": 10.0}, "2031-01-01", False, "pauses lift", 0),
])
def test_tax_rules(over, date, refresh, policy, rate):
    assert tax_rate(site(**over), pd.Timestamp(date), refresh, policy) == rate


def test_unknown_policy_fails():
    with pytest.raises(ValueError, match="policy"):
        tax_rate(site(), pd.Timestamp("2031-01-01"), False, "wishful")


def test_present_value_and_irr():
    flow = np.zeros(13)
    flow[0], flow[12] = -100, 110
    assert pv(flow, 0.10) == pytest.approx(0)
    assert irr(flow) == pytest.approx(0.10)
    assert np.isnan(irr(np.array([-100.0] + [0.0] * 12)))


def two_sites():
    c = pd.DataFrame([COST, COST], index=["soon", "late"])
    s = pd.DataFrame([site(), site()], index=["soon", "late"])
    return c, s, pd.Series({"soon": 36, "late": 60})


def test_identical_sites_differ_only_by_delay():
    e = evaluate(*two_sites(), P)
    assert e.index[0] == "soon"
    assert e.loc["late", "gap_from_cost"] == pytest.approx(0)
    assert e.loc["late", "gap_from_delay"] == pytest.approx(e.loc["late", "gap"]) and e.loc["late", "gap"] > 0


def test_gap_splits_exactly():
    c, s, w = two_sites()
    c.loc["late", "facility"] = 1500
    row = evaluate(c, s, w, P).loc["late"]
    assert row["gap_from_cost"] > 0
    assert row["gap_from_cost"] + row["gap_from_delay"] == pytest.approx(row["gap"])


def test_value_equal_to_break_even_cost_gives_zero_npv():
    c, s, w = two_sites()
    even = evaluate(c, s, w, P).loc["late", "cost_per_mw_yr"]
    assert evaluate(c, s, w, {**P, "compute_value_musd_per_mw_yr": even}).loc["late", "npv"] == pytest.approx(0, abs=1e-6)


def test_delay_costs_more_when_compute_is_worth_more():
    c, s, w = two_sites()
    low, high = (month_of_delay(c, s, w, {**P, "compute_value_musd_per_mw_yr": v}, "soon") for v in (10, 20))
    assert 0 < low < high


def test_real_finance_table_passes():
    p = check_params(pd.read_csv(REF / "finance_params.csv"), FINANCE)
    assert p["discount_rate"] == 0.08 and p["compute_value_musd_per_mw_yr"] == 13.3


def test_property_relief_runs_out():
    plain, _ = cash_flow(COST, site(), 36, P)
    cost, _ = cash_flow(COST, site(property_full=12.0, relief_share=0.75, relief_years=10.0), 36, P)
    extra = cost - plain
    assert extra[36:156] == pytest.approx(np.full(120, 0.25))   # a quarter of $1M a month for ten years
    assert extra[156:276] == pytest.approx(np.full(120, 1.0))   # then the full bill
