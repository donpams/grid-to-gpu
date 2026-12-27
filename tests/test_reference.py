"""Tests for the hand-collected tables: the real files must pass, and typical typing mistakes must not."""

from pathlib import Path

import pandas as pd
import pytest

from grid_to_gpu.loaders.reference import ReferenceDataError, build

REF = Path(__file__).parents[1] / "data" / "reference"


@pytest.fixture
def tables():
    return pd.read_csv(REF / "state_tax_policy.csv"), pd.read_csv(REF / "region_land_fiber.csv")


def test_real_tables_build_one_row_per_region(tables):
    df = build(*tables).set_index("region")
    assert len(df) == 20
    assert df.loc["Chicago suburbs", "equipment_tax_pct_now"] == 8.98   # paused, so full rate
    assert df.loc["Abilene", "equipment_tax_pct_now"] == 1.95           # Texas local tax only
    assert df.loc["Northern Virginia", "land_low_musd"] == 2000         # $2M x 1,000 acres


def break_cell(df, key, name, col, value):
    df = df.astype({col: object})
    df.loc[df[key] == name, col] = value
    return df


@pytest.mark.parametrize("col,value,match", [
    ("equipment_tax_pct_now", 0.0, "full rate"),       # paused program entered as exempt
    ("equipment_tax_pct_now", None, "missing"),
    ("sources", None, "no source"),
    ("exemption_status", "pausd", "unknown exemption_status"),
    ("checked_on", "", "checked_on"),
])
def test_bad_tax_entries_fail(tables, col, value, match):
    tax, land = tables
    with pytest.raises(ReferenceDataError, match=match):
        build(break_cell(tax, "state", "IL", col, value), land)


@pytest.mark.parametrize("col,value,match", [
    ("state", "GA", "does not match"),
    ("land_low_usd_per_acre", 9_000_000, "low above high"),
    ("fiber_source", None, "no source"),
])
def test_bad_land_entries_fail(tables, col, value, match):
    tax, land = tables
    with pytest.raises(ReferenceDataError, match=match):
        build(tax, break_cell(land, "region", "Northern Virginia", col, value))


def test_missing_state_fails(tables):
    tax, land = tables
    with pytest.raises(ReferenceDataError, match="mismatch"):
        build(tax[tax["state"] != "OH"], land)
