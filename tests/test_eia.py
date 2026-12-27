"""Tests for the EIA loader. No network: they run on a saved copy of a real response.

The fixture is the Virginia industrial response returned by the API on 2026-11-09.
"""

import copy
import json
from pathlib import Path

import pytest

from grid_to_gpu.loaders.eia import EIADataError, build_params, parse
from grid_to_gpu.regions import REGIONS, STATES

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "eia_va_ind_2023_2025.json").read_text())


def pages(mutate=None):
    p = copy.deepcopy(FIXTURE)
    if mutate:
        mutate(p["response"]["data"])
    return [p]


def test_parses_real_response_and_converts_units():
    df = parse(pages(), ["VA"], 2023, 2025)
    assert list(df.columns) == ["state", "year", "price_usd_per_mwh"]
    assert df["year"].tolist() == [2023, 2024, 2025]
    # 9.49 cents/kWh = $94.90/MWh
    assert df["price_usd_per_mwh"].tolist() == pytest.approx([89.2, 89.9, 94.9])


def test_wrong_units_fail():
    def m(rows):
        rows[0]["price-units"] = "dollars per megawatt-hour"
    with pytest.raises(EIADataError, match="units"):
        parse(pages(m), ["VA"], 2023, 2025)


def test_non_numeric_price_fails():
    def m(rows):
        rows[1]["price"] = None
    with pytest.raises(EIADataError, match="non-numeric"):
        parse(pages(m), ["VA"], 2023, 2025)


def test_implausible_price_fails():
    def m(rows):
        rows[2]["price"] = "949"  # a $/MWh-looking value in a cents field
    with pytest.raises(EIADataError, match="outside"):
        parse(pages(m), ["VA"], 2023, 2025)


def test_missing_year_fails():
    with pytest.raises(EIADataError, match="missing"):
        parse(pages(), ["VA"], 2022, 2025)


def test_missing_state_fails():
    with pytest.raises(EIADataError, match="missing"):
        parse(pages(), ["VA", "OH"], 2023, 2025)


def test_duplicate_row_fails():
    def m(rows):
        rows.append(dict(rows[0]))
    with pytest.raises(EIADataError, match="duplicate"):
        parse(pages(m), ["VA"], 2023, 2025)


def test_wrong_sector_fails():
    def m(rows):
        rows[0]["sectorid"] = "RES"
    with pytest.raises(EIADataError, match="sectors"):
        parse(pages(m), ["VA"], 2023, 2025)


def test_empty_response_fails():
    with pytest.raises(EIADataError, match="no rows"):
        parse(pages(lambda rows: rows.clear()), ["VA"], 2023, 2025)


def test_params_request_every_state_as_a_list():
    p = build_params("k", STATES, 2010, 2025)
    assert p["facets[stateid][]"] == STATES
    assert p["facets[sectorid][]"] == "IND"


def test_region_list_matches_plan():
    assert len(REGIONS) == 20
    assert len(STATES) == 19  # Texas hosts two regions


def test_anchor_fips_are_five_digits_and_match_their_state():
    from grid_to_gpu.regions import ANCHORS

    # first two digits of a county FIPS are the state's code
    state_fips = {"VA": "51", "OH": "39", "GA": "13", "TX": "48", "AZ": "04", "NV": "32", "UT": "49",
                  "IA": "19", "NE": "31", "WA": "53", "OR": "41", "IL": "17", "TN": "47", "WY": "56",
                  "ND": "38", "LA": "22", "WI": "55", "PA": "42", "NM": "35"}
    for name, a in ANCHORS.items():
        assert len(a.fips) == 5 and a.fips.isdigit(), name
        assert a.fips[:2] == state_fips[a.state], name
    assert len({a.fips for a in ANCHORS.values()}) == 20  # no two regions share a county
