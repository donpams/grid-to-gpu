"""Tests for the LBNL time-to-power loader, on small hand-built tables (no Excel file needed)."""

import pandas as pd
import pytest

from grid_to_gpu.loaders.lbnl import (
    LBNLDataError, active_backlog_gw, build, check_columns, completed_waits, home_regions, pooled_wait,
)


def project(state, region, status="operational", q="2019-01-01", on="2023-01-01", mw=100.0):
    return {"state": state, "region": region, "q_status": status,
            "q_date": pd.Timestamp(q) if q else pd.NaT, "on_date": pd.Timestamp(on) if on else pd.NaT,
            "mw_1": mw, "mw_2": None, "mw_3": None}


def table(rows):
    return pd.DataFrame(rows)


def test_wait_is_months_from_request_to_operation():
    waits, counts = completed_waits(table([project("TX", "ERCOT", q="2020-01-01", on="2024-01-01")]))
    assert counts == {"small": 0, "impossible": 0}
    assert waits["wait_months"].iloc[0] == pytest.approx(48, abs=0.1)


def test_impossible_waits_are_dropped_and_counted():
    rows = [project("TX", "ERCOT", q="2024-01-01", on="2022-01-01"),   # online before it asked
            project("TX", "ERCOT", q="1990-01-01", on="2022-01-01"),   # 32-year wait
            project("TX", "ERCOT")]
    waits, counts = completed_waits(table(rows))
    assert counts["impossible"] == 2 and len(waits) == 1


def test_small_projects_are_excluded_and_counted():
    rows = [project("MT", "West", mw=4.0),        # fast-track size
            project("MT", "West", mw=20.0),       # at the threshold: still small
            project("MT", "West", mw=None),       # unknown size: can't show it is large
            project("MT", "West", mw=150.0)]
    waits, counts = completed_waits(table(rows))
    assert counts["small"] == 3 and len(waits) == 1


def test_hybrid_capacity_is_summed_before_the_size_test():
    row = project("TX", "ERCOT", mw=15.0)
    row["mw_2"] = 10.0  # 15 MW solar + 10 MW battery = 25 MW, a large project
    waits, counts = completed_waits(table([row]))
    assert counts["small"] == 0 and len(waits) == 1


def test_only_operational_projects_in_window_count():
    rows = [project("TX", "ERCOT", status="withdrawn"),
            project("TX", "ERCOT", status="active", on=None),
            project("TX", "ERCOT", q="2010-01-01", on="2015-01-01"),     # before 2018
            project("TX", "ERCOT", on=None),                             # operational but no date
            project("TX", "ERCOT")]
    waits, _ = completed_waits(table(rows))
    assert len(waits) == 1


def test_home_region_is_the_most_common_one():
    rows = [project("IL", "PJM")] * 3 + [project("IL", "MISO")]
    assert home_regions(table(rows), ["IL"])["IL"] == "PJM"


def test_state_with_no_requests_at_all_fails():
    with pytest.raises(LBNLDataError, match="no queue requests"):
        home_regions(table([project("TX", "ERCOT")]), ["TX", "WY"])


def region_waits(region, months, n):
    return pd.DataFrame({"state": ["XX"] * n, "region": [region] * n, "wait_months": [months] * n})


def test_state_without_completions_gets_its_region_median():
    waits = region_waits("West", 60.0, 50)
    out = pooled_wait(waits, pd.Series({"WY": "West"}), ["WY"], k=20)
    row = out.iloc[0]
    assert row["n_completed"] == 0 and row["weight_on_state"] == 0
    assert row["wait_months_est"] == pytest.approx(60.0)


def test_one_project_barely_moves_the_estimate():
    waits = pd.concat([region_waits("West", 60.0, 50),
                       pd.DataFrame({"state": ["WA"], "region": ["West"], "wait_months": [30.0]})])
    row = pooled_wait(waits, pd.Series({"WA": "West"}), ["WA"], k=20).iloc[0]
    # region median stays 60 (51 values, 50 of them 60); w = 1/21
    assert row["weight_on_state"] == pytest.approx(1 / 21)
    assert row["wait_months_est"] == pytest.approx(30 / 21 + 60 * 20 / 21)


def test_lots_of_evidence_mostly_keeps_the_state_median():
    waits = pd.concat([region_waits("ERCOT", 60.0, 50),
                       pd.DataFrame({"state": ["TX"] * 380, "region": ["ERCOT"] * 380, "wait_months": [40.0] * 380})])
    row = pooled_wait(waits, pd.Series({"TX": "ERCOT"}), ["TX"], k=20).iloc[0]
    assert row["weight_on_state"] == pytest.approx(380 / 400)
    assert abs(row["wait_months_est"] - 40.0) < 1.0


def test_region_with_no_completions_fails():
    with pytest.raises(LBNLDataError, match="no completed projects"):
        pooled_wait(region_waits("PJM", 50.0, 5), pd.Series({"WY": "West"}), ["WY"])


def test_backlog_counts_only_active_capacity_in_gw():
    rows = [project("TX", "ERCOT", status="active", on=None, mw=1500.0),
            project("TX", "ERCOT", status="withdrawn", mw=9000.0)]
    gw = active_backlog_gw(table(rows), ["TX", "WY"])
    assert gw["TX"] == pytest.approx(1.5) and gw["WY"] == 0


def test_missing_column_fails():
    with pytest.raises(LBNLDataError, match="missing columns"):
        check_columns(table([project("TX", "ERCOT")]).drop(columns="on_date"))


def test_build_end_to_end_on_a_tiny_table():
    rows = [project("TX", "ERCOT")] * 3 + [project("WY", "West", status="active", on=None)] + \
           [project("NV", "West", q="2018-01-01", on="2024-01-01")] * 2
    out, counts = build(table(rows), states=["TX", "WY"], k=20)
    assert counts == {"small": 0, "impossible": 0}
    assert set(out["state"]) == {"TX", "WY"}
    wy = out.set_index("state").loc["WY"]
    assert wy["n_completed"] == 0 and wy["wait_months_est"] == pytest.approx(72, abs=0.2)
