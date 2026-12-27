"""Tests for the scorecard, on a small made-up set of three regions (no data files needed)."""

import pandas as pd
import pytest

from grid_to_gpu.scorecard import (
    WEIGHTS, ScorecardError, build, factors, flip_points, random_weights, to_points, total, what_ifs,
)

REG = {"A": "AA", "B": "BB", "C": "CC"}


@pytest.fixture
def t():
    s, r = list(REG.values()), list(REG)
    return {
        "price": pd.DataFrame({"state": s * 2, "year": [2024] * 3 + [2025] * 3,
                               "price_usd_per_mwh": [1, 1, 1, 50, 60, 100]}),
        "wait": pd.DataFrame({"state": s, "wait_months_est": [40, 50, 80], "weight_on_state": [0.0, 0.9, 0.8]}),
        "site": pd.DataFrame({"region": r, "equipment_tax_pct_now": [0, 0, 8], "equipment_tax_pct_lapsed": [7, 6, 8],
                              "repeal_pressure": ["low", "high", "high"], "land_low_musd": [1, 1, 100],
                              "land_high_musd": [3, 3, 300], "fiber_screen": ["pass", "unproven", "pass"],
                              "exemption_status": ["negotiated", "open", "paused"]}),
        "water": pd.DataFrame({"region": r, "stress_score_now": [1, 0, 3], "stress_score_2050": [2, 0, 5],
                               "needs_waterless_cooling": [False, False, True]}),
        "hazard": pd.DataFrame({"region": r, "building_loss_rate_ex_flood_bp": [2, 4, 6]}),
    }


def test_factors_use_the_right_inputs(t):
    f = factors(t, REG)
    assert f.loc["A", "power_price"] == 50          # 2025, not 2024
    assert f.loc["A", "water"] == 2                 # the worse of now and 2050
    assert f.loc["C", "land"] == 200                # midpoint
    # B could lose 6 points; C has already lost its break; A faces no pressure
    assert f["tax_repeal_risk"].tolist() == [0, 6, 0]
    assert f["flags"].tolist() == ["thin wait data", "fiber unproven", "slow power; needs waterless cooling"]


def test_points_run_from_100_best_to_0_worst(t):
    p = to_points(factors(t, REG))
    assert p["power_price"].tolist() == [100, 80, 0]
    assert to_points(factors(t, REG), "rank")["power_price"].tolist() == [100, 50, 0]


def test_a_factor_that_is_equal_everywhere_does_not_break_scoring(t):
    f = factors(t, REG).assign(hazard=3.0)
    assert (to_points(f)["hazard"] == 0).all()


def test_locked_weights_and_bad_weights(t):
    assert sum(WEIGHTS.values()) == pytest.approx(1)
    p = to_points(factors(t, REG))
    with pytest.raises(ScorecardError):
        total(p, {**WEIGHTS, "water": 0.5})
    with pytest.raises(ScorecardError):
        total(p, {"water": 1.0})


def test_flip_point_really_is_where_the_winner_changes(t):
    p = to_points(factors(t, REG))
    winner = total(p).idxmax()
    row = flip_points(p).set_index("factor").loc["water"]
    x = row["winner_holds_up_to"]
    assert WEIGHTS["water"] < x < 1

    def winner_at(w):
        scale = (1 - w) / (1 - WEIGHTS["water"])
        return total(p, {k: w if k == "water" else v * scale for k, v in WEIGHTS.items()}).idxmax()

    assert winner_at(x - 0.01) == winner
    assert winner_at(x + 0.01) == row["then_above"] != winner


def test_random_weight_shares_add_up(t):
    p = pd.concat([to_points(factors(t, REG))] * 2, keys=["x", "y"])  # six rows, so top 5 means something
    r = random_weights(p, draws=2000)
    assert r["wins_random_weights"].sum() == pytest.approx(1)
    assert r["top5_random_weights"].sum() == pytest.approx(5)


def test_what_ifs_hit_only_the_shaky_region(t):
    def fourth(df, key, name):
        return pd.concat([df, df[df[key] == ("BB" if key == "state" else "B")].assign(**{key: name})])
    t["site"].loc[0, "equipment_tax_pct_now"] = 7   # A's deal is not counted in the base case
    t4 = {k: fourth(v, "state", "DD") if "state" in v else fourth(v, "region", "D") for k, v in t.items()}
    c = what_ifs(t4, {**REG, "D": "DD"}).set_index("case")
    score = lambda case: int(c.loc[case].str.extract(r"A \((\d+)\)")[0].dropna().iloc[0])
    assert len(c) == 4
    assert score("New Mexico still grants its tax deal") > score("base case")


def test_missing_input_fails(t):
    t["hazard"] = t["hazard"].iloc[:2]
    with pytest.raises(ScorecardError, match="missing inputs"):
        factors(t, REG)


def test_build_ranks_every_region(t):
    out, flips = build({**t}, REG)
    assert out["rank"].tolist() == [1, 2, 3] and len(flips) == len(WEIGHTS)
