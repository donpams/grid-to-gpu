"""Tests for the FEMA hazard loader, on hand-built responses shaped like the ArcGIS service's."""

import pytest

from grid_to_gpu.loaders.fema import FIELDS, HAZARDS, FEMADataError, build_params, parse
from grid_to_gpu.regions import Anchor

TWO = {"Northern Virginia": Anchor("VA", "Loudoun", "51107"), "Reno": Anchor("NV", "Storey", "32029")}


def county(fips, state, name, value=1e9, flood=600_000.0, fire=300_000.0, quake=100_000.0, version="December 2025"):
    a = {f: None for f in FIELDS}  # hazards that can't happen there come back blank
    a.update(STCOFIPS=fips, STATEABBRV=state, COUNTY=name, NRI_VER=version, BUILDVALUE=value,
             EAL_RATNG="Relatively Low", IFLD_EALB=flood, WFIR_EALB=fire, ERQK_EALB=quake)
    a["EAL_VALB"] = (flood or 0) + (fire or 0) + (quake or 0)
    return a


def payload(*rows):
    return {"features": [{"attributes": r} for r in rows]}


def good():
    return payload(county("51107", "VA", "Loudoun"), county("32029", "NV", "Storey", flood=100_000.0))


def test_rates_are_basis_points_of_building_value():
    df = parse(good(), TWO).set_index("county")
    # $1.0M loss on $1B of buildings = 0.1% = 10 bp
    assert df.loc["Loudoun", "building_loss_rate_bp"] == pytest.approx(10.0)
    assert df.loc["Loudoun", "building_loss_rate_ex_flood_bp"] == pytest.approx(4.0)


def test_top_hazards_are_ranked_shares():
    df = parse(good(), TWO).set_index("county")
    assert df.loc["Loudoun", "top_hazards"] == "inland flooding 60%; wildfire 30%; earthquake 10%"
    assert df.loc["Storey", "top_hazards"].startswith("wildfire 60%")


def test_sorted_by_ex_flood_rate():
    assert parse(good(), TWO)["county"].tolist() == ["Loudoun", "Storey"]


def test_blank_hazard_counts_as_zero():
    df = parse(payload(county("51107", "VA", "Loudoun", fire=None, quake=None),
                       county("32029", "NV", "Storey")), TWO).set_index("county")
    assert df.loc["Loudoun", "building_loss_rate_ex_flood_bp"] == 0


def test_wrong_version_fails():
    p = payload(county("51107", "VA", "Loudoun", version="March 2023"), county("32029", "NV", "Storey"))
    with pytest.raises(FEMADataError, match="version"):
        parse(p, TWO)


def test_missing_county_fails():
    with pytest.raises(FEMADataError, match="not in FEMA data"):
        parse(payload(county("51107", "VA", "Loudoun")), TWO)


def test_fips_pointing_at_the_wrong_county_fails():
    p = payload(county("51107", "VA", "Fairfax"), county("32029", "NV", "Storey"))
    with pytest.raises(FEMADataError, match="expected Loudoun"):
        parse(p, TWO)


def test_duplicate_county_fails():
    p = payload(county("51107", "VA", "Loudoun"), county("51107", "VA", "Loudoun"), county("32029", "NV", "Storey"))
    with pytest.raises(FEMADataError, match="more than once"):
        parse(p, TWO)


def test_parts_not_adding_up_fails():
    bad = county("51107", "VA", "Loudoun")
    bad["EAL_VALB"] *= 2
    with pytest.raises(FEMADataError, match="add to"):
        parse(payload(bad, county("32029", "NV", "Storey")), TWO)


def test_zero_building_value_fails():
    with pytest.raises(FEMADataError, match="building value"):
        parse(payload(county("51107", "VA", "Loudoun", value=0), county("32029", "NV", "Storey")), TWO)


def test_truncated_response_fails():
    p = good()
    p["exceededTransferLimit"] = True
    with pytest.raises(FEMADataError, match="cut off"):
        parse(p, TWO)


def test_missing_field_fails():
    rows = [county("51107", "VA", "Loudoun"), county("32029", "NV", "Storey")]
    for r in rows:
        del r["HAIL_EALB"]
    with pytest.raises(FEMADataError, match="missing fields"):
        parse(payload(*rows), TWO)


def test_real_response_for_all_20_anchors_parses():
    """The actual service response for our anchors, saved 2026-12-27."""
    import json
    from pathlib import Path

    from grid_to_gpu.regions import ANCHORS

    real = json.loads((Path(__file__).parent / "fixtures" / "fema_nri_anchors_dec2025.json").read_text())
    df = parse(real, ANCHORS)
    assert len(df) == 20 and set(df["region"]) == set(ANCHORS)
    assert (df["building_loss_rate_ex_flood_bp"] <= df["building_loss_rate_bp"]).all()
    loudoun = df.set_index("county").loc["Loudoun"]
    assert loudoun["building_loss_rate_bp"] == pytest.approx(46021784.43631177 / 65192755215 * 1e4)


def test_query_asks_for_every_anchor_and_every_hazard():
    p = build_params(TWO)
    assert p["where"] == "STCOFIPS IN ('51107','32029')"
    assert all(f"{h}_EALB" in p["outFields"] for h in HAZARDS)
    assert "DRGT_EALB" not in p["outFields"]  # drought has no building-loss field
