"""Tests for the water-stress loader, on hand-built answers shaped like the ArcGIS service's."""

import math

import pytest

from grid_to_gpu.loaders.aqueduct import AqueductDataError, clean_raw, parse
from grid_to_gpu.regions import Anchor

SITES = {"Northern Virginia": Anchor("VA", "Loudoun", "51107", 39.04, -77.49),
         "Quincy": Anchor("WA", "Grant", "53025", 47.23, -119.85)}


def site(fips, name, basin, raw, score, label, raw50=None, score50=None, label50=None, basin50=None):
    return {"county": [{"STCOFIPS": fips, "COUNTY": name}],
            "baseline": [{"pfaf_id": basin, "bws_raw": raw, "bws_score": score, "bws_label": label}],
            "future": [{"pfaf_id": basin50 or basin, "bau50_ws_x_r": raw if raw50 is None else raw50,
                        "bau50_ws_x_s": score if score50 is None else score50,
                        "bau50_ws_x_l": label50 or label}]}


def answers(**over):
    a = {"Northern Virginia": site("51107", "Loudoun", 731801, 0.056, 0.16, "Low (<10%)"),
         "Quincy": site("53025", "Grant", 782614, 9999, 5.0, "Extremely High (>80%)")}
    a.update(over)
    return a


def test_real_shapes_parse_and_flag_extreme_stress():
    df = parse(answers(), SITES).set_index("region")
    assert not df.loc["Northern Virginia", "needs_waterless_cooling"]
    assert df.loc["Quincy", "needs_waterless_cooling"]
    assert df.index.tolist() == ["Northern Virginia", "Quincy"]  # lowest 2050 stress first


def test_placeholder_9999_never_becomes_a_number():
    df = parse(answers(), SITES).set_index("region")
    assert math.isnan(df.loc["Quincy", "stress_ratio_now"])
    assert df.loc["Quincy", "ratio_undefined"]
    assert df.loc["Northern Virginia", "stress_ratio_now"] == pytest.approx(0.056)


def test_clean_raw_rules():
    assert clean_raw(0.4) == 0.4
    assert math.isnan(clean_raw(9999)) and math.isnan(clean_raw(-1)) and math.isnan(clean_raw(None))


def test_extreme_only_in_2050_still_flags():
    a = answers(**{"Northern Virginia": site("51107", "Loudoun", 731801, 0.4, 3.1, "High (40-80%)",
                                             raw50=0.96, score50=4.6, label50="Extremely high (>80%)")})
    assert parse(a, SITES).set_index("region").loc["Northern Virginia", "needs_waterless_cooling"]


def test_site_outside_its_county_fails():
    a = answers(**{"Northern Virginia": site("51059", "Fairfax", 731801, 0.056, 0.16, "Low (<10%)")})
    with pytest.raises(AqueductDataError, match="not Loudoun"):
        parse(a, SITES)


def test_point_on_two_basins_fails():
    a = answers()
    a["Quincy"]["baseline"].append(dict(a["Quincy"]["baseline"][0]))
    with pytest.raises(AqueductDataError, match="exactly 1"):
        parse(a, SITES)


def test_point_in_no_basin_fails():
    a = answers()
    a["Quincy"]["future"] = []
    with pytest.raises(AqueductDataError, match="matched 0"):
        parse(a, SITES)


def test_layers_disagreeing_on_basin_fails():
    a = answers(**{"Quincy": site("53025", "Grant", 782614, 9999, 5.0, "Extremely High (>80%)", basin50=111111)})
    with pytest.raises(AqueductDataError, match="basin"):
        parse(a, SITES)


def test_score_out_of_range_fails():
    a = answers(**{"Quincy": site("53025", "Grant", 782614, 0.5, 7.0, "?")})
    with pytest.raises(AqueductDataError, match="outside 0-5"):
        parse(a, SITES)


def test_every_anchor_has_a_plausible_site_point():
    from grid_to_gpu.regions import ANCHORS

    for name, a in ANCHORS.items():
        assert a.lat is not None and a.lon is not None, name
        assert 24 < a.lat < 50 and -125 < a.lon < -66, name  # lower 48 states


def test_missing_region_fails():
    a = answers()
    del a["Quincy"]
    with pytest.raises(AqueductDataError, match="no answers"):
        parse(a, SITES)
