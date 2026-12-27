"""Tests for the cost model: hand-checked arithmetic, plus checks on the real reference tables."""

from pathlib import Path

import pandas as pd
import pytest

from grid_to_gpu.costs import CostInputError, check_index, check_params, costs, property_tax, server_purchases, spread
from grid_to_gpu.regions import REGIONS

REF = Path(__file__).parents[1] / "data" / "reference"


@pytest.fixture
def real():
    return pd.read_csv(REF / "cost_params.csv"), pd.read_csv(REF / "construction_index.csv")


P = {"it_load_mw": 100, "facility_musd_per_mw": 10, "it_musd_per_mw": 20, "it_life_years": 5, "utilization": 0.5,
     "pue": 1.2, "other_opex_musd_per_mw_yr": 0.1, "cooling_share_of_facility": 0.1,
     "waterless_cooling_premium": 0.5, "waterless_pue_penalty": 0.1}
F = pd.DataFrame({"power_price": [50.0, 100.0], "server_tax": [0.0, 5.0], "hazard": [10.0, 0.0], "land": [7.0, 100.0]},
                 index=["wet", "dry"])


PROP = pd.DataFrame({"property_full": [10.0, 20.0], "relief_share": [0.0, 0.5], "relief_years": [0.0, 30.0]},
                    index=["wet", "dry"])


def result():
    return costs(F, pd.Series({"wet": False, "dry": True}), pd.Series({"wet": 1.0, "dry": 1.2}), P, PROP)


def test_lines_match_hand_arithmetic():
    c = result()
    wet, dry = c.loc["wet"], c.loc["dry"]
    assert wet["facility"] == pytest.approx(1000) and dry["facility"] == pytest.approx(1200)
    assert wet["cooling_extra"] == 0 and dry["cooling_extra"] == pytest.approx(60)   # 1200 x 10% x 50%
    assert dry["it_tax"] == pytest.approx(100)                                       # 5% of 2,000
    assert wet["power"] == pytest.approx(100 * 0.5 * 1.2 * 8766 * 50 / 1e6)
    assert dry["power"] == pytest.approx(100 * 0.5 * 1.3 * 8766 * 100 / 1e6)
    assert wet["hazard"] == pytest.approx(1.0)                                       # 10 bp of $1,000M


def test_20_year_total_buys_servers_four_times():
    dry = result().loc["dry"]
    assert dry["total_20yr"] == pytest.approx(1200 + 60 + 100 + 4 * 2100 + 20 * (dry["power"] + 10) + 200)  # half of 20 x 20


@pytest.mark.parametrize("life,n", [(5, 4), (3, 7), (7, 3), (20, 1)])
def test_server_purchases(life, n):
    assert server_purchases(life) == n


def test_spread_scales_repeating_costs():
    s = spread(result(), P)
    assert s["it_tax"] == pytest.approx(400) and s["land"] == pytest.approx(93)


def test_real_tables_pass_and_every_assumption_is_labelled(real):
    p, ix = real
    check_params(p)
    assert len(check_index(ix, REGIONS)) == 20
    assert set(p.loc[p["kind"] == "assumption", "name"]) == {"waterless_cooling_premium", "waterless_pue_penalty"}


def test_construction_factors_agree_with_a_data_center_index(real):
    """Seven of our markets have an independent data center index (Turner & Townsend, US average $12.08/W)."""
    ix = real[1].dropna(subset=["tt_usd_per_watt"])
    gap = (ix["area_cost_factor"] - ix["tt_usd_per_watt"] / 12.08).abs()
    assert len(ix) >= 7 and gap.max() < 0.15
    assert ix["area_cost_factor"].corr(ix["tt_usd_per_watt"]) > 0.8


def test_bad_parameters_fail(real):
    p = real[0]
    with pytest.raises(CostInputError, match="missing"):
        check_params(p.iloc[1:])
    with pytest.raises(CostInputError, match="low <= base"):
        check_params(p.assign(low=p["base"] + 1))
    with pytest.raises(CostInputError, match="no source"):
        check_params(p.assign(sources=None))


def test_bad_index_fails(real):
    ix = real[1]
    with pytest.raises(CostInputError, match="exactly once"):
        check_index(ix.iloc[1:], REGIONS)
    with pytest.raises(CostInputError, match="outside"):
        check_index(ix.assign(area_cost_factor=114), REGIONS)


def test_property_tax_scales_and_counts_only_proven_relief(real):
    pt = pd.read_csv(REF / "property_tax.csv")
    p = check_params(real[0])
    full = property_tax(pt, p)
    # Ohio taxes buildings only, so it scales with facility cost: 10.2 x 3 x 11.4/11
    assert full.loc["Columbus / New Albany", "property_full"] == pytest.approx(10.2 * 3 * 11.4 / 11)
    assert full.loc["Memphis", "relief_share"] == 0            # offered, but no data center has got it
    assert full.loc["Albuquerque area", "relief_share"] == 0   # deal is under political threat
    assert full.loc["Richland Parish", "relief_share"] == 0.7
    # the source's own costs must give back the source's own bill
    same = property_tax(pt, {**p, "facility_musd_per_mw": 11, "it_musd_per_mw": 30, "it_load_mw": 100})
    assert same["property_full"].to_dict() == pytest.approx(pt.set_index("region")["full_tax_musd_per_100mw"].to_dict())


def test_loudoun_server_tax_matches_the_countys_own_rate():
    """$4.15 per $100 on ~32% of cost for $30M/MW is $39.8M; the rest of the $58.5M is building and plant."""
    pt = pd.read_csv(REF / "property_tax.csv").set_index("region")
    servers = 0.0415 * 0.32 * 3000
    assert 0.6 < servers / pt.loc["Northern Virginia", "full_tax_musd_per_100mw"] < 0.8


def test_bad_property_table_fails(real):
    pt, p = pd.read_csv(REF / "property_tax.csv"), check_params(real[0])
    with pytest.raises(CostInputError, match="exactly once"):
        property_tax(pt.iloc[1:], p)
    with pytest.raises(CostInputError, match="without a source"):
        property_tax(pt.assign(sources=None), p)
    with pytest.raises(CostInputError, match="out of range"):
        property_tax(pt.assign(relief_share=70), p)
