"""Chapter 24 tools of the book agent (shafts, caverns and multiple openings) against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees. Where the
book prints no number, the value is derived by hand from an equation or criterion the book prints, and the comment
says so.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402


# --- elliptical openings ---------------------------------------------------------------------------------------

def test_ellipse_harmonic_k2():
    # App D, sec:elliptical: "A cavern in a field with k = 2 is best made twice as wide as it is high, when crown
    # and wall both carry 3 p0"
    r = core.call("ellipse_boundary_stress", {"sigma_v_mpa": 10, "k": 2, "width_m": 24, "height_m": 12})
    assert r["sigma_crown_mpa"] == pytest.approx(30.0)
    assert r["sigma_wall_mpa"] == pytest.approx(30.0)
    assert r["harmonic_w_over_h"] == pytest.approx(2.0)


def test_ellipse_rotated_k2():
    # App D, sec:elliptical: "the same cavern rotated through ninety degrees carries a crown stress of 9 p0";
    # fig:elliptical-stress data (crown_k2 = 9, wall_k2 = 0 at W/H = 0.5)
    r = core.call("ellipse_boundary_stress", {"sigma_v_mpa": 1, "k": 2, "width_m": 12, "height_m": 24})
    assert r["crown_factor"] == pytest.approx(9.0)
    assert r["wall_factor"] == pytest.approx(0.0, abs=1e-9)
    assert r["peak_location"] == "crown"


@pytest.mark.parametrize("w,h,crown,wall", [
    # App D, Table tab:shape-factors, hydrostatic field: wide W/H = 2 crown 1.0 sidewall 4.0; tall W/H = 1/2 crown
    # 4.0 sidewall 1.0; circular 2.0 and 2.0
    (2, 1, 1.0, 4.0),
    (1, 2, 4.0, 1.0),
    (1, 1, 2.0, 2.0),
])
def test_ellipse_shape_factors(w, h, crown, wall):
    r = core.call("ellipse_boundary_stress", {"sigma_v_mpa": 1, "k": 1, "width_m": w, "height_m": h})
    assert r["crown_factor"] == pytest.approx(crown, abs=0.05)
    assert r["wall_factor"] == pytest.approx(wall, abs=0.05)


def test_ellipse_circle_is_kirsch():
    # App D, sec:kirsch-appendix: crown p0(3k - 1), wall p0(3 - k); k = 0.5 gives 0.5 and 2.5 (fig:shaft-stress)
    r = core.call("ellipse_boundary_stress", {"sigma_v_mpa": 1, "k": 0.5, "width_m": 6, "height_m": 6,
                                              "profile": "circular"})
    assert (r["crown_factor"], r["wall_factor"]) == pytest.approx((0.5, 2.5))


def test_cavern_orientation():
    # Ch 24, sec:cavern-applications-orientation: an axis parallel to sigma_H loads the section with sigma_h and
    # minimises the crown peak. Derived by hand from the App D sec:elliptical expressions with W/H = 0.5,
    # sigma_v = 10, sigma_H = 20, sigma_h = 10: parallel k = 1, crown 10(1 x 5 - 1) = 40 MPa; perpendicular k = 2,
    # crown 10(2 x 5 - 1) = 90 MPa (the 9 p0 of App D)
    r = core.call("cavern_section_stress", {"sigma_v_mpa": 10, "sigma_hmax_mpa": 20, "sigma_hmin_mpa": 10,
                                            "axis_to_sigma_hmax_deg": 0, "width_m": 15, "height_m": 30})
    assert r["sigma_across_mpa"] == pytest.approx(10.0)
    assert r["sigma_crown_mpa"] == pytest.approx(40.0)
    assert r["crown_axis_perpendicular_mpa"] == pytest.approx(90.0)
    r = core.call("cavern_section_stress", {"sigma_v_mpa": 10, "sigma_hmax_mpa": 20, "sigma_hmin_mpa": 10,
                                            "axis_to_sigma_hmax_deg": 90, "width_m": 15, "height_m": 30})
    assert r["sigma_crown_mpa"] == pytest.approx(90.0)


def test_cavern_oblique_axis():
    # Derived by hand: standard stress transformation (not printed in the book) with the App D sec:elliptical
    # expressions: beta = 30 deg, sigma_across = 20 x 0.25 + 10 x 0.75 = 12.5 MPa, k = 1.25, W/H = 0.5:
    # crown 10(1.25 x 5 - 1) = 52.5 MPa, wall 10(1 + 1 - 1.25) = 7.5 MPa
    r = core.call("cavern_section_stress", {"sigma_v_mpa": 10, "sigma_hmax_mpa": 20, "sigma_hmin_mpa": 10,
                                            "axis_to_sigma_hmax_deg": 30, "width_m": 15, "height_m": 30})
    assert r["sigma_across_mpa"] == pytest.approx(12.5)
    assert r["sigma_along_mpa"] == pytest.approx(17.5)
    assert r["sigma_crown_mpa"] == pytest.approx(52.5)
    assert r["sigma_wall_mpa"] == pytest.approx(7.5)


def test_ellipse_notes():
    # fig:elliptical-stress plots W/H from 0.5 to 4 (classic_figures.py elliptical, figures/ch24/elliptical-stress.csv)
    r = core.call("ellipse_boundary_stress", {"sigma_v_mpa": 1, "k": 1, "width_m": 3, "height_m": 10})
    assert any("outside the range" in n for n in r["notes"])
    r = core.call("ellipse_boundary_stress", {"sigma_v_mpa": 1, "k": 1, "width_m": 5, "height_m": 10})
    assert not any("outside the range" in n for n in r["notes"])
    # k = 0: no harmonic ellipse (W/H = k from App D sec:elliptical has no meaning)
    r = core.call("ellipse_boundary_stress", {"sigma_v_mpa": 1, "k": 0, "width_m": 5, "height_m": 10})
    assert "harmonic_w_over_h" not in r
    assert any("no harmonic" in n for n in r["notes"])


# --- shafts ----------------------------------------------------------------------------------------------------

def test_shaft_wall_stress():
    # Ch 24, fig:shaft-stress (sigma_h = 0.5 sigma_H): peak 3 sigma_H - sigma_h = 2.5 sigma_H perpendicular to
    # sigma_H, least 3 sigma_h - sigma_H = 0.5 sigma_H in line with it (labels on the figure)
    r = core.call("shaft_wall_stress", {"sigma_hmax_mpa": 20, "sigma_hmin_mpa": 10, "sigma_hmax_azimuth_deg": 45})
    assert r["sigma_theta_max_mpa"] == pytest.approx(50.0)
    assert r["sigma_theta_min_mpa"] == pytest.approx(10.0)
    # peak perpendicular to sigma_H (caption): 45 + 90 = 135 deg
    assert r["spalling_azimuth_deg"] == pytest.approx(135.0)
    assert r["wall_tension"] is False


def test_shaft_base_heave_ratio():
    # Ch 13, sec:face-stability-analysis face example, applied to the shaft base by analogy (Ch 24
    # sec:soft-ground-shafts prints no shaft-base number; it cites Broms and Bennermark 1967 for base heave):
    # gamma 20 kN/m3, depth 15 m, overburden 300 kPa; N <= 6 needs s_u >= 50 kPa
    r = core.call("shaft_base_heave", {"depth_m": 15, "gamma_kn_m3": 20, "su_kpa": 50})
    assert r["overburden_kpa"] == pytest.approx(300.0)
    assert r["stability_ratio"] == pytest.approx(6.0)
    assert r["su_required_kpa"] == pytest.approx(50.0)
    assert r["heave_likely"] is False
    # derived by hand from the same ratio: s_u = 40 kPa gives N = 300/40 = 7.5, above the critical 6
    r = core.call("shaft_base_heave", {"depth_m": 15, "gamma_kn_m3": 20, "su_kpa": 40})
    assert r["stability_ratio"] == pytest.approx(7.5)
    assert r["heave_likely"] is True


def test_shaft_base_uplift():
    # Ch 24, sec:soft-ground-shafts and fig:shaft-base-stability: uplift where the water pressure beneath the plug
    # exceeds its weight. Derived by hand from that criterion: t = 4 m, gamma = 20 kN/m3, h_w = 11.5 m,
    # gamma_w = 9.81 kN/m3 (App E): FoS = 80/112.8 = 0.709
    r = core.call("shaft_base_uplift", {"plug_thickness_m": 4, "plug_gamma_kn_m3": 20, "head_above_plug_base_m": 11.5})
    assert r["fos"] == pytest.approx(80 / (9.81 * 11.5), rel=1e-9)
    assert r["uplift_likely"] is True
    assert r["t_balance_m"] == pytest.approx(9.81 * 11.5 / 20, rel=1e-9)
    # "water removed from the shaft is weight no longer resisting uplift": 3.5 m of water left in raises the FoS
    r2 = core.call("shaft_base_uplift", {"plug_thickness_m": 4, "plug_gamma_kn_m3": 20, "head_above_plug_base_m": 11.5,
                                         "water_in_shaft_m": 3.5})
    assert r2["fos"] > r["fos"]


# --- interaction -----------------------------------------------------------------------------------------------

def test_zone_of_influence():
    # Ch 24, fig:zone-of-influence caption: p0(a/r)^2 falls to 5 per cent at d = 1.74 D
    r = core.call("opening_zone_of_influence", {"diameter_m": 10})
    assert r["zone_clear_over_diameter"] == pytest.approx(1.74, abs=0.005)
    assert r["zone_clear_distance_m"] == pytest.approx(17.4, abs=0.05)
    # at the bound itself the disturbance is the threshold (derived from the same expression)
    r = core.call("opening_zone_of_influence", {"diameter_m": 10, "clear_distance_m": r["zone_clear_distance_m"]})
    assert r["disturbance_pct"] == pytest.approx(5.0)
    # exact bound from the printed expression: (sqrt(20) - 1)/2 = 1.736 (tools/figs/f9.py zone_of_influence, d5)
    r = core.call("opening_zone_of_influence", {"diameter_m": 12})
    assert r["zone_clear_distance_m"] == pytest.approx(20.83, abs=0.01)


def test_twin_openings_interact():
    # Ch 24, sec:zone-influence-shadows: openings closer than about 1.74 D interact (fig:zone-of-influence)
    r = core.call("opening_zone_of_influence", {"diameter_m": 12, "clear_distance_m": 15})
    assert r["interact"] is True
    r = core.call("opening_zone_of_influence", {"diameter_m": 12, "clear_distance_m": 25})
    assert r["interact"] is False


@pytest.mark.parametrize("e,ratio", [
    # Ch 24, sec:pillar-stress-strength and fig:pillar-stress: twice the overburden at e = 0.5, five times at 0.8
    (0.5, 2.0),
    (0.8, 5.0),
])
def test_pillar_stress_ratio(e, ratio):
    r = core.call("pillar_tributary_stress", {"depth_m": 200, "unit_weight_kn_m3": 25, "extraction_ratio": e})
    assert r["stress_ratio"] == pytest.approx(ratio)
    assert r["pillar_stress_mpa"] == pytest.approx(5.0 * ratio)


def test_pillar_layout_drawn():
    # Ch 24, fig:pillar-stress caption prints e = 0.61 for the layout drawn (w = 10, b = 6 in tools/figs/f9.py
    # pillar_stress; the drawing labels only w and b)
    r = core.call("pillar_tributary_stress", {"depth_m": 300, "unit_weight_kn_m3": 26, "pillar_width_m": 10,
                                              "room_width_m": 6})
    assert r["extraction_ratio"] == pytest.approx(0.61, abs=0.005)
    # strip pillars: e = b/(w + b), derived from the definition of e (plan area excavated)
    r = core.call("pillar_tributary_stress", {"depth_m": 300, "unit_weight_kn_m3": 26, "layout": "strip",
                                              "pillar_width_m": 6, "room_width_m": 6})
    assert r["extraction_ratio"] == pytest.approx(0.5)
    # rectangular pillars: derived from the same definition, w = 10, l = 20, b = 6:
    # e = 1 - 200/(16 x 26) = 0.519
    r = core.call("pillar_tributary_stress", {"depth_m": 300, "unit_weight_kn_m3": 26, "layout": "rectangular",
                                              "pillar_width_m": 10, "pillar_length_m": 20, "room_width_m": 6})
    assert r["extraction_ratio"] == pytest.approx(1 - 200 / (16 * 26))
    assert r["extraction_ratio"] == pytest.approx(0.519, abs=0.0005)


def test_pillar_fos():
    # App F sec:seq-pillar step 5: FS = strength/stress (derived: 30/20 = 1.5); step 7: W/H below about 1.5 is
    # potentially violent
    r = core.call("pillar_factor_of_safety", {"pillar_stress_mpa": 20, "pillar_strength_mpa": 30, "width_m": 8,
                                              "height_m": 6.4, "target_fos": 1.6})
    assert r["fos"] == pytest.approx(1.5)
    assert r["w_over_h"] == pytest.approx(1.25)
    assert r["post_peak"] == "potentially_violent"
    assert r["meets_target"] is False
    r = core.call("pillar_factor_of_safety", {"pillar_stress_mpa": 20, "pillar_strength_mpa": 30, "width_m": 12,
                                              "height_m": 4})
    assert r["post_peak"] == "load_carrying_after_yield"
    # step 4: strength "well below sigma_ci": 70 of 120 MPa gives a FoS (70/20 = 3.5) with a note
    r = core.call("pillar_factor_of_safety", {"pillar_stress_mpa": 20, "pillar_strength_mpa": 70, "ucs_mpa": 120})
    assert r["fos"] == pytest.approx(3.5)
    assert any("well below" in n for n in r["notes"])


# --- refusals --------------------------------------------------------------------------------------------------

def test_refusals():
    with pytest.raises(core.ToolError, match="corner"):
        core.call("ellipse_boundary_stress", {"sigma_v_mpa": 10, "k": 1.5, "width_m": 20, "height_m": 30,
                                              "profile": "rectangular"})
    with pytest.raises(core.ToolError, match="W = H"):
        core.call("ellipse_boundary_stress", {"sigma_v_mpa": 10, "k": 1.5, "width_m": 20, "height_m": 30,
                                              "profile": "circular"})
    with pytest.raises(core.ToolError, match="swapped"):
        core.call("cavern_section_stress", {"sigma_v_mpa": 10, "sigma_hmax_mpa": 8, "sigma_hmin_mpa": 12,
                                            "axis_to_sigma_hmax_deg": 0, "width_m": 20, "height_m": 40})
    with pytest.raises(core.ToolError, match="swapped"):
        core.call("shaft_wall_stress", {"sigma_hmax_mpa": 5, "sigma_hmin_mpa": 10})
    with pytest.raises(core.ToolError, match="granular"):
        core.call("shaft_base_heave", {"depth_m": 15, "gamma_kn_m3": 19, "su_kpa": 30, "soil": "granular"})
    with pytest.raises(core.ToolError, match="overburden"):
        core.call("shaft_base_heave", {"depth_m": 10, "gamma_kn_m3": 20, "su_kpa": 30, "base_pressure_kpa": 250})
    with pytest.raises(core.ToolError, match="no head"):
        core.call("shaft_base_uplift", {"plug_thickness_m": 4, "plug_gamma_kn_m3": 20, "head_above_plug_base_m": 0})
    with pytest.raises(core.ToolError, match="hydrostatic"):
        core.call("opening_zone_of_influence", {"diameter_m": 10, "k": 2.0})
    with pytest.raises(core.ToolError, match="room_width_m"):
        core.call("pillar_tributary_stress", {"depth_m": 300, "unit_weight_kn_m3": 26, "pillar_width_m": 10})
    with pytest.raises(core.ToolError, match="extraction_ratio"):
        core.call("pillar_tributary_stress", {"depth_m": 300, "unit_weight_kn_m3": 26, "pillar_width_m": 10,
                                              "room_width_m": 6, "extraction_ratio": 0.8})
    with pytest.raises(core.ToolError, match="give the pillar"):
        core.call("pillar_tributary_stress", {"depth_m": 300, "unit_weight_kn_m3": 26})
    with pytest.raises(core.ToolError, match="unit_weight"):
        core.call("pillar_tributary_stress", {"depth_m": 300, "unit_weight_kn_m3": 2600, "extraction_ratio": 0.5})
    with pytest.raises(core.ToolError, match="misapplied"):
        core.call("pillar_factor_of_safety", {"pillar_stress_mpa": 20, "pillar_strength_mpa": 150, "ucs_mpa": 120})
    # App F sec:seq-pillar step 4: a strength "approaching the intact value indicates a misapplied formula"
    with pytest.raises(core.ToolError, match="misapplied"):
        core.call("pillar_factor_of_safety", {"pillar_stress_mpa": 20, "pillar_strength_mpa": 115, "ucs_mpa": 120})
    # the p0(a/r)^2 bound is printed for a hydrostatic field only (Ch 24 fig:zone-of-influence)
    with pytest.raises(core.ToolError, match="hydrostatic"):
        core.call("opening_zone_of_influence", {"diameter_m": 10, "k": 0.8})
    with pytest.raises(core.ToolError, match="both width_m and height_m"):
        core.call("pillar_factor_of_safety", {"pillar_stress_mpa": 20, "pillar_strength_mpa": 30, "width_m": 8})
