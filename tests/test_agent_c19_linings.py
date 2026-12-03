"""Chapter 19 tools of the book agent (linings, waterproofing and durability) against the book's printed values.

Each golden value cites where the book prints it. Where the book prints the equation but no number, the value is
derived by hand from that equation and the comment says so.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

SEG = dict(centroid_radius_m=3.4, angle_deg=67.5, width_m=1.5, thickness_m=0.3, unit_weight_kn_m3=25)
RING16 = dict(thickness_m=0.5, lining_e_gpa=40, lining_nu=0.25, nu=0.22)


# --- segment under self-weight ---------------------------------------------------------------------------------

def test_segment_crown_moment_and_tension():
    # Ch 19, fig:segment-actions caption: R 3.4 m, 67.5 deg, 1.5 m wide, 0.3 m thick, 25 kN/m3:
    # crown moment 20.6 kNm, 0.92 MPa tension at the intrados
    r = core.call("segment_handling_actions", SEG)
    assert r["crown_moment_knm"] == pytest.approx(20.6, abs=0.05)
    assert r["max_tension_mpa"] == pytest.approx(0.92, abs=0.005)
    assert r["tension_face"] == "intrados"
    # derived from the equations in lining.py docstring / fig:segment-actions: q = gamma b t = 11.25 kN/m,
    # V_A = q R theta / 2 = 22.53 kN
    assert r["q_kn_m"] == pytest.approx(25 * 1.5 * 0.3)
    assert r["reaction_kn"] == pytest.approx(11.25 * 3.4 * math.radians(67.5) / 2, rel=1e-9)


def test_segment_tension_fos():
    # Ch 19, fig:segment-actions caption: 0.92 MPa "to be set against the tensile strength at that age";
    # with 2.0 MPa (hand): 2.0 / 0.92 = 2.17
    r = core.call("segment_handling_actions", {**SEG, "tensile_strength_mpa": 2.0})
    assert r["tension_fos"] == pytest.approx(2.0 / 0.9174, rel=0.01)


# --- hoop thrust and ring capacity -------------------------------------------------------------------------------

def test_hoop_thrust_ring_capacity_ch16():
    # Ch 16, sec:scc-and-ldp thin ring p_sm = sigma_cc t_c/a; tab:ccm-worked-example (GSI 30): p_sm 6.32 MPa and
    # FoS = 6.32/2.27 = 2.8
    r = core.call("ring_hoop_thrust", {"pressure_mpa": 2.27, "radius_m": 4.75, "thickness_m": 0.5, "fcc_mpa": 60})
    assert r["psm_mpa"] == pytest.approx(6.32, abs=0.005)
    assert r["fos"] == pytest.approx(2.8, abs=0.05)
    # derived from the Appendix D thick-cylinder p_sm = (sigma_cc/2)[1 - (a - t_c)^2/a^2] (sec:grc-scc-appendix):
    # 30 x (1 - 4.25^2/4.75^2) = 5.98 MPa; t/a = 0.105 > 0.1, so the tool notes that the thin form overstates it
    assert r["psm_thick_mpa"] == pytest.approx(5.983, abs=0.001)
    assert any("thick-cylinder" in n for n in r["notes"])
    # derived from N = p a (Appendix D, sec:grc-scc-appendix): 2270 kPa x 4.75 m = 10 782.5 kN/m, N/t = 21.6 MPa
    assert r["n_kn_m"] == pytest.approx(10782.5, rel=1e-9)
    assert r["hoop_stress_mpa"] == pytest.approx(21.565, rel=1e-9)


def test_hoop_thrust_joint_governs():
    # derived from Appendix D, sec:grc-scc-appendix (printed for segmental rings): p_sm = sigma_cc h_j / a;
    # 60 x 0.3 / 4.75 = 3.79 MPa, and N/h_j = 2270 x 4.75 / 0.3 / 1000 = 35.9 MPa
    r = core.call("ring_hoop_thrust", {"pressure_mpa": 2.27, "radius_m": 4.75, "thickness_m": 0.5, "fcc_mpa": 60,
                                       "joint_contact_m": 0.3})
    assert r["psm_mpa"] == pytest.approx(60 * 0.3 / 4.75, rel=1e-9)
    assert r["joint_stress_mpa"] == pytest.approx(2270 * 4.75 / 0.3 / 1000, rel=1e-9)


# --- compressibility and flexibility ratios, Einstein-Schwartz -----------------------------------------------------

@pytest.mark.parametrize("em,c,f", [
    # Ch 19, fig:lining-ratios caption: the 0.5 m lining of Ch 16 in GSI 60 ground (F ~ 3400, C ~ 3.2) and
    # GSI 30 ground (F ~ 540, C ~ 0.50)
    (13.52, 3.2, 3400),
    (2.12, 0.50, 540),
])
def test_ring_ratios_ch16_lining(em, c, f):
    r = core.call("ring_flexibility_ratios", {"radius_m": 4.75, "em_gpa": em, **RING16})
    assert r["c"] == pytest.approx(c, rel=0.02)
    assert r["f"] == pytest.approx(f, rel=0.02)


def test_es_moment_falls_with_flexibility():
    # Appendix D, fig:einstein-schwartz caption (nu = 0.3, C = F/1200): the moment falls to about an eighth of its
    # value at F = 1 by F ~ 100, and has almost vanished by F ~ 1000
    m1 = core.call("lining_es_coefficients", {"f": 1, "c": 1 / 1200, "nu": 0.3})["moment_ratio"]
    m100 = core.call("lining_es_coefficients", {"f": 100, "c": 100 / 1200, "nu": 0.3})["moment_ratio"]
    m1000 = core.call("lining_es_coefficients", {"f": 1000, "c": 1000 / 1200, "nu": 0.3})["moment_ratio"]
    assert m100 / m1 == pytest.approx(1 / 8, abs=0.01)
    assert m1000 / m1 < 0.02


def test_es_ch16_lining_carries_thrust():
    # Ch 19, fig:lining-ratios caption: both linings carry thrust with almost no moment. Derived from the Appendix D
    # coefficients with C 0.496, F 537 (GSI 30) and nu 0.22: a2* = 0.4926, so 1 - 2 a2* = 0.0148;
    # a0* = 0.2788, so 1 - a0* = 0.721
    r = core.call("lining_es_coefficients", {"f": 537.2, "c": 0.4960, "nu": 0.22})
    assert r["moment_ratio"] == pytest.approx(0.0148, abs=0.0005)
    assert r["thrust_ratio_k1"] == pytest.approx(0.721, abs=0.001)


def test_es_thrust_moment():
    # derived by hand from the Appendix D expressions (sec:charts-and-lining-solutions):
    # p0 10 MPa, k 0.5, a 3 m, t 0.3 m, E_l 35 GPa, nu_l 0.2, E 1 GPa, nu 0.3:
    # C = 0.3014, F = 361.7, a0* = 0.1741, a2* = 0.4897,
    # T_springline = 18 737 kN/m, T_crown = 18 428 kN/m, |M| = 462.4 kNm/m
    r = core.call("lining_es_thrust_moment", {"p0_mpa": 10, "k": 0.5, "radius_m": 3, "thickness_m": 0.3,
                                              "lining_e_gpa": 35, "lining_nu": 0.2, "em_gpa": 1, "nu": 0.3})
    assert r["c"] == pytest.approx(0.3014, abs=1e-4)
    assert r["f"] == pytest.approx(361.7, abs=0.1)
    assert r["thrust_springline_kn_m"] == pytest.approx(18737, abs=1)
    assert r["thrust_crown_kn_m"] == pytest.approx(18428, abs=1)
    assert r["moment_abs_knm_m"] == pytest.approx(462.4, abs=0.1)
    # hydrostatic: no moment, T = p0 a (1 - a0*)
    r = core.call("lining_es_thrust_moment", {"p0_mpa": 10, "k": 1, "radius_m": 3, "thickness_m": 0.3,
                                              "lining_e_gpa": 35, "lining_nu": 0.2, "em_gpa": 1, "nu": 0.3})
    assert r["moment_abs_knm_m"] == pytest.approx(0.0, abs=1e-9)
    assert r["thrust_crown_kn_m"] == pytest.approx(10000 * 3 * (1 - 0.1741), abs=2)


# --- joints and ring build ---------------------------------------------------------------------------------------

def test_joint_stiffness_janssen():
    # Ch 19, fig:joint-stiffness caption: k_phi0 = E b h_j^2/12, constant until e = h_j/6, then
    # 13.5 (e/h_j)(1 - 2 e/h_j)^2 times it. Derived: 40 GPa, b 1.5 m, h_j 0.15 m: k_phi0 = 112 500 kNm/rad;
    # at e/h_j = 1/4 the ratio is 0.84375, at 1/3 it is 0.5
    r = core.call("segment_joint_stiffness", {"e_gpa": 40, "width_m": 1.5, "contact_height_m": 0.15,
                                              "eccentricity_m": 0.02})
    assert r["k_phi0_knm_rad"] == pytest.approx(112500, rel=1e-9)
    assert r["stiffness_ratio"] == pytest.approx(1.0) and not r["joint_open"]
    r = core.call("segment_joint_stiffness", {"e_gpa": 40, "width_m": 1.5, "contact_height_m": 0.15,
                                              "eccentricity_m": 0.0375})
    assert r["stiffness_ratio"] == pytest.approx(0.84375, rel=1e-9)
    r = core.call("segment_joint_stiffness", {"e_gpa": 40, "width_m": 1.5, "contact_height_m": 0.15,
                                              "thrust_kn": 600, "moment_knm": 30})
    assert r["e_over_hj"] == pytest.approx(1 / 3) and r["stiffness_ratio"] == pytest.approx(0.5, rel=1e-9)
    # derived from the same caption expression (task c19-joint-stiffness-open): h_j 0.2 m, N 1000 kN, M 60 kNm:
    # k_phi0 = 200 000 kNm/rad, e/h_j = 0.3, ratio 13.5 x 0.3 x 0.4^2 = 0.648, k_phi = 129 600 kNm/rad
    r = core.call("segment_joint_stiffness", {"e_gpa": 40, "width_m": 1.5, "contact_height_m": 0.2,
                                              "thrust_kn": 1000, "moment_knm": 60})
    assert r["k_phi0_knm_rad"] == pytest.approx(200000, rel=1e-9)
    assert r["stiffness_ratio"] == pytest.approx(0.648, rel=1e-9)
    assert r["k_phi_knm_rad"] == pytest.approx(129600, rel=1e-9)


def test_ring_build_stagger():
    # Ch 19, fig:ring-build caption: five 67.5 deg segments and a 22.5 deg key; four rings rotated at build so that
    # no radial joint lies within 22.5 deg of one in the neighbouring ring. Key positions 22.5, 337.5, 292.5 and
    # 180 deg as drawn in the developed view (joint positions plotted in figures/ch19/ring-build.csv)
    r = core.call("ring_joint_stagger", {"segment_angle_deg": 67.5, "n_segments": 5,
                                         "key_centres_deg": [22.5, 337.5, 292.5, 180]})
    assert r["key_angle_deg"] == pytest.approx(22.5)
    assert r["min_stagger_deg"] == pytest.approx(22.5)
    assert r["staggered"] is True
    assert sorted(r["joints_deg"][0]) == pytest.approx([11.25, 33.75, 101.25, 168.75, 236.25, 303.75])
    # derived: rotating by one segment angle (67.5 deg) lines the joints up
    r = core.call("ring_joint_stagger", {"segment_angle_deg": 67.5, "n_segments": 5, "key_centres_deg": [0, 67.5]})
    assert r["min_stagger_deg"] == pytest.approx(0.0, abs=1e-9) and r["staggered"] is False


def test_crack_diagnosis():
    # Ch 19, sec:local-effects-build: longitudinal near a joint -> bursting or eccentric thrust; radial at
    # mid-segment -> flexure; corner spalling -> lipping or point bearing
    assert core.call("segment_crack_diagnosis", {"pattern": "longitudinal_near_joint"})["cause"] == \
        "bursting_or_eccentric_thrust"
    assert core.call("segment_crack_diagnosis", {"pattern": "radial_mid_segment"})["cause"] == "flexure"
    assert core.call("segment_crack_diagnosis", {"pattern": "corner_spalling"})["cause"] == "lipping_or_point_bearing"


# --- durability and water ----------------------------------------------------------------------------------------

def test_cover_time_square_law():
    # Ch 19, fig:carbonation-cover caption: a cover 20 % short is reached in 64 % of the time
    r = core.call("lining_cover_time", {"cover_mm": 40, "nominal_cover_mm": 50, "nominal_time_years": 100})
    assert r["time_ratio"] == pytest.approx(0.64, abs=0.005)
    assert r["time_to_cover_years"] == pytest.approx(64, abs=0.5)
    # derived from x = K sqrt(t): K 4 mm/yr^0.5, cover 40 mm -> 100 years; 100-year life needs 40 mm
    r = core.call("lining_cover_time", {"cover_mm": 40, "k_mm_per_sqrt_yr": 4, "design_life_years": 120})
    assert r["time_to_cover_years"] == pytest.approx(100.0)
    assert r["cover_for_life_mm"] == pytest.approx(4 * math.sqrt(120))
    assert r["reaches_within_life"] is True


def test_water_load_tanked():
    # Ch 10, sec RMR worked example: at 80 m depth with the water table 10 m below surface the head is 70 m,
    # u = 70 x 9.81 = 687 kPa (head of 1 m = 9.81 kPa, Appendix E conversions)
    r = core.call("lining_water_load", {"system": "tanked", "axis_depth_m": 80, "water_table_depth_m": 10,
                                        "extrados_radius_m": 3.55, "thickness_m": 0.3})
    assert r["head_axis_m"] == pytest.approx(70)
    assert r["p_axis_kpa"] == pytest.approx(687, abs=0.5)
    # derived: crown and invert at h -+ r_e; N = p_axis r_e (Appendix D thin ring); buoyancy gamma_w pi r_e^2
    # (integral of the hydrostatic pressure); weight 25 pi (3.55^2 - 3.25^2) = 160.2 kN/m
    assert r["p_crown_kpa"] == pytest.approx(9.81 * (70 - 3.55))
    assert r["p_invert_kpa"] == pytest.approx(9.81 * (70 + 3.55))
    assert r["hoop_thrust_kn_m"] == pytest.approx(686.7 * 3.55)
    assert r["buoyancy_kn_m"] == pytest.approx(9.81 * math.pi * 3.55 ** 2)
    assert r["lining_weight_kn_m"] == pytest.approx(160.2, abs=0.05)
    # without overburden the factor counts the lining only, and the tool says the ground above must be added
    assert r["uplift_fos"] == pytest.approx(160.2 / (9.81 * math.pi * 3.55 ** 2), rel=1e-3)
    assert any("ground above" in n for n in r["notes"])
    # partly submerged: water table at the axis -> half the circle; p_axis r_e is not the mean thrust, so withheld
    r = core.call("lining_water_load", {"system": "tanked", "axis_depth_m": 8, "water_table_depth_m": 8,
                                        "extrados_radius_m": 3.55})
    assert r["buoyancy_kn_m"] == pytest.approx(9.81 * math.pi * 3.55 ** 2 / 2)
    assert "hoop_thrust_kn_m" not in r


def test_water_load_drained():
    # Ch 19, sec:drained-tanked-systems: a drained lining carries little water pressure (taken as zero)
    r = core.call("lining_water_load", {"system": "drained", "axis_depth_m": 80, "water_table_depth_m": 10,
                                        "extrados_radius_m": 3.55})
    assert r["p_axis_kpa"] == 0 and r["buoyancy_kn_m"] == 0


# --- refusals ----------------------------------------------------------------------------------------------------

def test_refusals():
    with pytest.raises(core.ToolError, match="not a segment"):
        core.call("segment_handling_actions", {**SEG, "angle_deg": 200})
    with pytest.raises(core.ToolError, match="unit_weight"):
        core.call("segment_handling_actions", {**SEG, "unit_weight_kn_m3": 2500})
    with pytest.raises(core.ToolError, match="thin-ring"):
        core.call("ring_hoop_thrust", {"pressure_mpa": 1, "radius_m": 2, "thickness_m": 0.8})
    with pytest.raises(core.ToolError, match="contact band"):
        core.call("ring_hoop_thrust", {"pressure_mpa": 1, "radius_m": 4, "thickness_m": 0.3, "joint_contact_m": 0.4})
    with pytest.raises(core.ToolError, match="thin ring"):
        core.call("ring_flexibility_ratios", {"radius_m": 1.0, "em_gpa": 2, **RING16})
    with pytest.raises(core.ToolError, match="full-slip"):
        core.call("lining_es_thrust_moment", {"p0_mpa": 10, "k": 0.5, "radius_m": 3, "thickness_m": 0.3,
                                              "lining_e_gpa": 35, "lining_nu": 0.2, "em_gpa": 1, "nu": 0.3,
                                              "interface": "no_slip"})
    with pytest.raises(core.ToolError, match="outside the contact band"):
        core.call("segment_joint_stiffness", {"e_gpa": 40, "width_m": 1.5, "contact_height_m": 0.2,
                                              "thrust_kn": 500, "moment_knm": 60})
    with pytest.raises(core.ToolError, match="eccentricity, or both"):
        core.call("segment_joint_stiffness", {"e_gpa": 40, "width_m": 1.5, "contact_height_m": 0.2})
    with pytest.raises(core.ToolError, match="no room for a key"):
        core.call("ring_joint_stagger", {"segment_angle_deg": 67.5, "n_segments": 6, "key_centres_deg": [0, 22.5]})
    with pytest.raises(core.ToolError, match="penetration coefficient"):
        core.call("lining_cover_time", {"cover_mm": 40})
    with pytest.raises(core.ToolError, match="disagrees"):
        core.call("lining_cover_time", {"cover_mm": 40, "k_mm_per_sqrt_yr": 3, "nominal_cover_mm": 50,
                                        "nominal_time_years": 100})
    with pytest.raises(core.ToolError, match="ground surface"):
        core.call("lining_water_load", {"system": "tanked", "axis_depth_m": 3, "water_table_depth_m": 1,
                                        "extrados_radius_m": 3.55})
