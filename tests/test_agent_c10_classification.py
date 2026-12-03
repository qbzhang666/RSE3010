"""Chapter 10 tools of the book agent (rock mass classification) against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees. Where the
book prints the equation but no number, the comment says the value is derived from that equation.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

SANDSTONE = dict(ucs_mpa=110, rqd_pct=68, condition="slightly_rough_highly_weathered", groundwater_condition="wet")


@pytest.mark.parametrize("ucs,is50,r_ucs,r_is", [
    # Ch 10, tab:classification-input-data and tab:rmr_strength; sec:classification-field-record: the point load
    # indices of the mudstone and limestone fall one band above their UCS; fig:rmr-sandstone: sandstone R1 = 12
    (265, 12.2, 15, 15),     # granite
    (110, 5.3, 12, 12),      # sandstone
    (27, 2.3, 4, 7),         # mudstone, one band above
    (85, 5.0, 7, 12),        # limestone, one band above
])
def test_r1_four_rocks(ucs, is50, r_ucs, r_is):
    r = core.call("rmr_strength_rating", {"ucs_mpa": ucs, "is50_mpa": is50})
    assert (r["r1_from_ucs"], r["r1_from_point_load"]) == (r_ucs, r_is)
    assert r["r1"] == r_ucs and r["governed_by"] == "ucs"      # "the uniaxial strength governs the rating"
    assert core.call("rmr_strength_rating", {"is50_mpa": is50})["r1"] == r_is


def test_priest_hudson_sandstone():
    # Ch 10, sec:rmr-system: RQD 68 -> lambda = 11.52 joints/m, s = 0.087 m, in the 0.06-0.2 m band (R3 = 8,
    # fig:rmr-sandstone caption)
    r = core.call("rqd_joint_frequency", {"rqd_pct": 68})
    assert r["frequency_per_m"] == pytest.approx(11.52, abs=0.005)
    assert r["spacing_m"] == pytest.approx(0.087, abs=0.0005)
    assert r["r3"] == 8


def test_priest_hudson_validity_limits():
    # Ch 10, sec:rmr-system: valid for 6 < lambda < 16, "RQD between about 51 % and 88 %"
    assert core.call("rqd_joint_frequency", {"rqd_pct": 52})["frequency_per_m"] < 16
    assert core.call("rqd_joint_frequency", {"rqd_pct": 88})["frequency_per_m"] > 6
    for rqd in (95, 40):
        with pytest.raises(core.ToolError, match="6 < lambda < 16.*rough guide"):
            core.call("rqd_joint_frequency", {"rqd_pct": rqd})


def test_shared_band_limit_rqd_90():
    # Ch 10, sec:rmr-system: "an RQD of 90 % rates 20"
    r = core.call("rmr_from_field_data", {**SANDSTONE, "rqd_pct": 90, "spacing_m": 0.5})
    assert r["r2"] == 20


def test_sandstone_rmr():
    # Ch 10, fig:rmr-sandstone caption and sec:classification-field-record: R1 12, R2 13, R3 8, R4 20, R5 7,
    # basic RMR 60; sec:geological-strength-index: RMR'89 = 68, GSI = 63; tab:rmr_classes: 41-60 is Class III
    r = core.call("rmr_from_field_data", SANDSTONE)
    assert [r[k] for k in ("r1", "r2", "r3", "r4", "r5")] == [12, 13, 8, 20, 7]
    assert r["rmr_basic"] == 60 and r["rmr89_dry"] == 68 and r["gsi"] == 63
    assert r["rmr_class"] == "III"
    r = core.call("rmr_from_field_data", {**{k: v for k, v in SANDSTONE.items() if k != "groundwater_condition"},
                                          "inflow_per_10m_l_min": 15})
    assert r["r5"] == 7        # sec:classification-field-record: wet, 10-25 L/min per 10 m, R5 = 7


def test_limestone_pressure_ratio():
    # Ch 10, sec:classification-field-record: u = 70 x 9.81 = 687 kPa (0.69 MPa), sigma_1 = 2.0 x 0.027 x 80 =
    # 4.32 MPa, u/sigma_1 = 0.16, R5 = 7; Jw categories C and D (0.5 or 0.33); fig:rmr-ratings caption
    r = core.call("rmr_groundwater_from_pressure", {"depth_m": 80, "water_table_depth_m": 10, "k": 2.0,
                                                    "unit_weight_kn_m3": 27})
    assert r["u_mpa"] == pytest.approx(0.687, abs=0.0005)
    assert r["sigma1_mpa"] == pytest.approx(4.32, abs=0.005)
    assert r["u_over_sigma1"] == pytest.approx(0.16, abs=0.005)
    assert r["r5"] == 7
    assert r["jw_options"] == {"C": 0.5, "D": 0.33}


def test_jw_band_above_1_mpa_is_two_ranges():
    # Ch 10, tab:jw: above 1.0 MPa categories E (0.2-0.1) and F (0.1-0.05) are ranges, not point values.
    # u = 9.81 x 200 / 1000 = 1.96 MPa (derived from u = gamma_w (z - z_w), sec:classification-field-record)
    r = core.call("rmr_groundwater_from_pressure", {"depth_m": 200, "water_table_depth_m": 0, "k": 1.0,
                                                    "unit_weight_kn_m3": 27})
    assert r["u_mpa"] == pytest.approx(1.962, abs=0.001)
    assert r["jw_category"] == "E or F"
    assert r["jw_options"] == {"E": [0.1, 0.2], "F": [0.05, 0.1]}


def test_limestone_r5_by_ratio():
    # Ch 10, fig:rmr-ratings caption: R5 = 15 only for u/sigma_1 = 0; the limestone's 0.16 rates 7
    base = {"ucs_mpa": 85, "rqd_pct": 52, "spacing_m": 0.06, "condition": "slickensided_or_gouge_under_5mm_or_separation_1_5mm"}
    assert core.call("rmr_from_field_data", {**base, "u_over_sigma1": 0.16})["r5"] == 7
    assert core.call("rmr_from_field_data", {**base, "u_over_sigma1": 0})["r5"] == 15


@pytest.mark.parametrize("rmr,cls,desc", [
    # Ch 10, tab:rmr_classes; sandstone basic 60 (fig:rmr-sandstone) and RMR'89 68
    (60, "III", "Fair"), (68, "II", "Good"), (81, "I", "Excellent"), (21, "IV", "Poor"), (20, "V", "Very poor"),
    # non-integer values between the printed integer ranges: "<21" is V, 21-40 IV, 61-80 II
    (20.5, "V", "Very poor"), (40.5, "IV", "Poor"), (80.5, "II", "Good"),
])
def test_rmr_class(rmr, cls, desc):
    r = core.call("rmr_class", {"rmr": rmr})
    assert (r["rmr_class"], r["description"]) == (cls, desc)


def test_rmr_class_strength_ranges():
    # Ch 10, tab:rmr_classes: Class III cohesion 200-300 kPa, friction 25-35 deg; Class I > 400 kPa, > 45 deg
    r = core.call("rmr_class", {"rmr": 60})
    assert (r["cohesion_min_kpa"], r["cohesion_max_kpa"], r["friction_min_deg"], r["friction_max_deg"]) == (200, 300, 25, 35)
    r = core.call("rmr_class", {"rmr": 90})
    assert (r["cohesion_min_kpa"], r["cohesion_max_kpa"], r["friction_min_deg"]) == (400, None, 45)


def test_q_value_and_rqd_percentage():
    # Ch 10, sec:q-system: Q = (RQD/Jn)(Jr/Ja)(Jw/SRF); derived from that eq.: 70/4 x 3/1 x 1/2.5 = 21.0, Good
    # (tab:q_quality, 10-40). "the decimal form returns a Q value one hundred times too small"
    args = {"rqd_pct": 70, "jn": 4, "jr": 3, "ja": 1, "jw": 1, "srf": 2.5}
    r = core.call("q_system_value", args)
    assert r["q"] == pytest.approx(21.0, rel=1e-9)
    assert (r["block_size"], r["inter_block_shear"], r["active_stress"]) == pytest.approx((17.5, 3.0, 0.4))
    assert r["quality"] == "Good"
    assert r["q_prime"] == pytest.approx(52.5)
    rd = core.call("q_system_value", {**args, "rqd_pct": 0.70})
    assert r["q"] / rd["q"] == pytest.approx(100.0)
    assert any("percentage" in n for n in rd["notes"])


def test_q_quotient_extremes():
    # Ch 10, fig:q-quotient-ranges: RQD/Jn from 10/20 to 100/0.5, Jr/Ja from 0.5/20 to 4/0.75,
    # Jw/SRF from 0.05/400 to 1/0.5
    lo = core.call("q_system_value", {"rqd_pct": 10, "jn": 20, "jr": 0.5, "ja": 20, "jw": 0.05, "srf": 400})
    hi = core.call("q_system_value", {"rqd_pct": 100, "jn": 0.5, "jr": 4, "ja": 0.75, "jw": 1, "srf": 0.5})
    assert (lo["block_size"], lo["inter_block_shear"], lo["active_stress"]) == pytest.approx((0.5, 0.025, 0.000125))
    assert (hi["block_size"], hi["inter_block_shear"], hi["active_stress"]) == pytest.approx((200, 4 / 0.75, 2.0))
    assert lo["quality"] == "Exceptionally poor" and hi["quality"] == "Exceptionally good"


@pytest.mark.parametrize("q,quality", [
    # Ch 10, tab:q_quality; Q = 5 of the station cavern (Ch 15, sec:station-cavern-example) lies in 4-10
    (5, "Fair"), (4, "Fair"), (0.05, "Extremely poor"), (500, "Exceptionally good"), (1.5, "Poor"), (8, "Fair"),
])
def test_q_class(q, quality):
    assert core.call("q_system_class", {"q": q})["quality"] == quality


@pytest.mark.parametrize("ratio,band,srf_min,srf_max", [
    # Ch 10, tab:srf category (b): > 200 -> 2.5; 200-10 -> 1.0; 10-5 -> 0.5-2; 5-3 -> 5-50; 3-2 -> 50-200;
    # < 2 -> 200-400
    (250, "> 200", 2.5, 2.5), (50, "200-10", 1.0, 1.0), (7, "10-5", 0.5, 2), (4, "5-3", 5, 50),
    (2.5, "3-2", 50, 200), (1.5, "< 2", 200, 400),
])
def test_srf_stress_band_rows(ratio, band, srf_min, srf_max):
    r = core.call("q_system_srf_stress_band", {"sigma_ci_mpa": ratio * 10.0, "sigma1_insitu_mpa": 10.0})
    assert (r["ratio_band"], r["srf_min"], r["srf_max"]) == (band, srf_min, srf_max)


def test_srf_granite_major_insitu_stress():
    # Ch 10, tab:classification-input-data (granite sigma_ci 265 MPa, 780 m, k = 3.2), Ch 11 tab:intact_project_data
    # (gamma 27 kN/m3) and tab:srf. Derived from sec:srf (sigma_1^IS is the major in-situ stress):
    # sigma_1 = 3.2 x 0.027 x 780 = 67.4 MPa, 265 / 67.4 = 3.93 -> row 5-3, SRF 5-50.
    # The vertical stress 21.06 MPa would give 12.6 -> row 200-10, SRF 1.0.
    r = core.call("q_system_srf_stress_band", {"sigma_ci_mpa": 265, "sigma1_insitu_mpa": 3.2 * 0.027 * 780})
    assert r["ratio"] == pytest.approx(3.93, abs=0.005)
    assert (r["ratio_band"], r["srf_min"], r["srf_max"]) == ("5-3", 5, 50)
    r = core.call("q_system_srf_stress_band", {"sigma_ci_mpa": 265, "sigma1_insitu_mpa": 0.027 * 780})
    assert (r["ratio_band"], r["srf_min"], r["srf_max"]) == ("200-10", 1.0, 1.0)


def test_gsi_from_rmr89_sandstone():
    # Ch 10, sec:geological-strength-index: RMR'89 = 60 - 7 + 15 = 68, GSI = 63; "entering the basic rating
    # directly would give 55"
    r = core.call("gsi_from_rmr89", {"rmr_basic": 60, "r5": 7})
    assert (r["rmr89_dry"], r["gsi"]) == (68, 63)
    assert core.call("gsi_from_rmr89", {"rmr89_dry": 60})["gsi"] == 55


def test_gsi_from_q_prime():
    # Appendix E, tab:gsi text: GSI = 9 ln Q' + 44, Q' = (RQD/Jn)(Jr/Ja); derived from that eq.:
    # Q' = 68/4 x 1.5/2 = 12.75, GSI = 9 ln 12.75 + 44 = 66.9
    r = core.call("gsi_from_q_prime", {"rqd_pct": 68, "jn": 4, "jr": 1.5, "ja": 2})
    assert r["q_prime"] == pytest.approx(12.75)
    assert r["gsi"] == pytest.approx(66.9, abs=0.05)
    assert core.call("gsi_from_q_prime", {"q_prime": 1.0})["gsi"] == pytest.approx(44.0)


def test_gsi_joint_correlations():
    # Ch 10, fig:gsi-correlations caption: sandstone Jcond89 = 20 and RQD 68 give 64
    r = core.call("gsi_from_joint_correlations", {"rqd_pct": 68, "jcond89": 20})
    assert r["gsi_jcond"] == pytest.approx(64, abs=0.5)
    assert r["gsi_jr_ja"] is None
    # derived from the eq. in sec:geological-strength-index: Jr/Ja = 2, RQD 68 -> 52 x 2/3 + 34 = 68.7
    r = core.call("gsi_from_joint_correlations", {"rqd_pct": 68, "jr": 2, "ja": 1})
    assert r["gsi_jr_ja"] == pytest.approx(68.67, abs=0.01)


def test_gsi_chart_range():
    # Appendix E, tab:gsi: blocky with good surfaces 65-80; disintegrated, poor 15-30
    r = core.call("gsi_range_from_structure", {"structure": "blocky", "surface": "very_good"})
    assert (r["gsi_min"], r["gsi_max"]) == (65, 80)
    r = core.call("gsi_range_from_structure", {"structure": "disintegrated", "surface": "very_poor"})
    assert (r["gsi_min"], r["gsi_max"]) == (15, 30)


def test_refusals():
    # point load below 1 MPa has no rating (tab:rmr_strength)
    with pytest.raises(core.ToolError, match="below 1 MPa"):
        core.call("rmr_strength_rating", {"is50_mpa": 0.6})
    with pytest.raises(core.ToolError, match="ucs_mpa"):
        core.call("rmr_strength_rating", {})
    # GSI = RMR'89 - 5 holds for RMR'89 > 23 (Appendix E)
    with pytest.raises(core.ToolError, match="> 23"):
        core.call("gsi_from_rmr89", {"rmr89_dry": 19})
    # the basic rating alone cannot be converted to RMR'89
    with pytest.raises(core.ToolError, match="r5"):
        core.call("gsi_from_rmr89", {"rmr_basic": 60})
    with pytest.raises(core.ToolError, match="not both"):
        core.call("gsi_from_rmr89", {"rmr89_dry": 68, "rmr_basic": 60, "r5": 7})
    # groundwater: exactly one input
    with pytest.raises(core.ToolError, match="exactly one groundwater"):
        core.call("rmr_from_field_data", {**SANDSTONE, "inflow_per_10m_l_min": 15})
    # spacing estimated from an RQD outside the Priest-Hudson range
    with pytest.raises(core.ToolError, match="measure the spacing"):
        core.call("rmr_from_field_data", {**SANDSTONE, "rqd_pct": 95})
    # Q needs all six parameters (SRF is never assumed)
    with pytest.raises(core.ToolError, match="srf"):
        core.call("q_system_value", {"rqd_pct": 70, "jn": 4, "jr": 3, "ja": 1, "jw": 1})
    with pytest.raises(core.ToolError, match="q_prime"):
        core.call("gsi_from_q_prime", {"rqd_pct": 68, "jn": 4})
    with pytest.raises(core.ToolError, match="not both"):
        core.call("gsi_from_q_prime", {"q_prime": 10, "rqd_pct": 68, "jn": 4, "jr": 1.5, "ja": 2})
    # GSI = 9 ln Q' + 44 outside the GSI scale (GSI = 100 is intact rock, Ch 12): 9 ln 1000 + 44 = 106.2,
    # 9 ln 0.001 + 44 = -18.2 (derived from the eq. in Appendix E)
    for qp in (1000, 0.001):
        with pytest.raises(core.ToolError, match="outside the GSI scale"):
            core.call("gsi_from_q_prime", {"q_prime": qp})
    # RMR'89 = 12 - 4 + 15 = 23, not > 23 (Appendix E): every rating at its minimum
    with pytest.raises(core.ToolError, match="> 23"):
        core.call("gsi_from_rmr89", {"rmr_basic": 12, "r5": 4})
    with pytest.raises(core.ToolError, match="jr and ja"):
        core.call("gsi_from_joint_correlations", {"rqd_pct": 68, "jr": 2})
    with pytest.raises(core.ToolError, match="does not occur"):
        core.call("gsi_range_from_structure", {"structure": "intact_or_massive", "surface": "fair"})
    # RQD is a percentage between 0 and 100 (schema bound)
    with pytest.raises(core.ToolError, match="rqd_pct"):
        core.call("rqd_joint_frequency", {"rqd_pct": 168})
    assert math.isfinite(core.call("rqd_joint_frequency", {"rqd_pct": 68})["spacing_m"])
