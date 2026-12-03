"""Chapter 11 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
Book file: Underground Design and Construction Book/chapters/c11-rock-mechanics.tex.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

# Ch 11, Table tab:intact_project_data: sigma_ci, m_i, depth, k (gamma 27 kN/m3)
ROCKS = {"granite": (265, 32, 780, 3.2), "sandstone": (110, 17, 450, 1.8),
         "mudstone": (27, 4, 100, 1.0), "limestone": (85, 12, 80, 2.0)}

# Ch 11, Table tab:sandstone_hb_data (sigma_3, sigma_1^f)
SANDSTONE_S3 = [0, 4.37, 8.75, 13.12, 17.50, 21.87]
SANDSTONE_S1 = [110.00, 146.78, 177.45, 204.53, 229.20, 252.08]


def test_vertical_stress_2000m():
    # Ch 11, sec:stress-and-the-in-situ-stress-field: sigma_v = 0.027 x 2000 = 54 MPa
    r = core.call("intact_stress_demand", {"depth_m": 2000, "k": 1.0, "gamma_kn_m3": 27})
    assert r["sigma_v_mpa"] == pytest.approx(54.0, abs=0.005)


@pytest.mark.parametrize("rock,sv,sh,s1,s3,fit", [
    # Ch 11, Table tab:insitu_stress_fitting
    ("granite", 21.06, 67.39, 67.39, 21.06, 67.39),
    ("sandstone", 12.15, 21.87, 21.87, 12.15, 21.87),
    ("mudstone", 2.70, 2.70, 2.70, 2.70, 2.70),
    ("limestone", 2.16, 4.32, 4.32, 2.16, 4.32),
])
def test_insitu_table(rock, sv, sh, s1, s3, fit):
    _, _, z, k = ROCKS[rock]
    r = core.call("intact_stress_demand", {"depth_m": z, "k": k, "gamma_kn_m3": 27})
    got = (r["sigma_v_mpa"], r["sigma_h_mpa"], r["sigma1_is_mpa"], r["sigma3_is_mpa"], r["sigma3_fit_max_mpa"])
    assert got == pytest.approx((sv, sh, s1, s3, fit), abs=0.005)
    # Ch 11, sec:design-data-and-stress-calculation: horizontal stress is sigma_1 in granite, sandstone, limestone
    assert r["sigma1_direction"] == ("equal" if rock == "mudstone" else "horizontal")


def test_stress_regimes():
    # Ch 11, Table tab:stress_regimes: ordering of sigma_v, sigma_H, sigma_h (classification from the printed table)
    base = {"depth_m": 300, "gamma_kn_m3": 27}
    assert core.call("intact_stress_demand", {**base, "k": 0.8, "k_h": 0.5})["regime"] == "normal"
    assert core.call("intact_stress_demand", {**base, "k": 1.5, "k_h": 0.7})["regime"] == "strike_slip"
    r = core.call("intact_stress_demand", {**base, "k": 2.0, "k_h": 1.5})
    assert r["regime"] == "reverse"
    assert r["sigma3_is_mpa"] == pytest.approx(0.027 * 300)          # derived from sigma_v = gamma z


def test_elastic_constants():
    # Ch 11, sec:stress-and-the-in-situ-stress-field: k = 0.25/(1 - 0.25) = 0.33
    r = core.call("intact_elastic_constants", {"e_gpa": 80, "nu": 0.25, "sigma_ci_mpa": 265})
    assert r["k_elastic"] == pytest.approx(0.33, abs=0.005)
    # Ch 11, sec:design-data-and-stress-calculation: modulus ratio 80 000/265 = 302
    assert r["modulus_ratio"] == pytest.approx(302, abs=0.5)
    # derived from eq. in sec:constitutive-relations: G = E/[2(1+nu)] = 32, K = E/[3(1-2nu)] = 53.33
    assert r["shear_modulus_gpa"] == pytest.approx(32.0)
    assert r["bulk_modulus_gpa"] == pytest.approx(53.333, abs=0.001)
    # Ch 11, sec:design-data-and-stress-calculation: 30 000/110 = 273, 7 600/27 = 281, 20 000/85 = 235
    for e, sci, mr in ((30, 110, 273), (7.6, 27, 281), (20, 85, 235)):
        assert core.call("intact_elastic_constants", {"e_gpa": e, "nu": 0.25, "sigma_ci_mpa": sci})["modulus_ratio"] \
            == pytest.approx(mr, abs=0.5)
    # derived from eq. in sec:constitutive-relations: plane strain sigma_zz = nu (sigma_xx + sigma_yy)
    r = core.call("intact_elastic_constants", {"e_gpa": 30, "nu": 0.25, "sigma_xx_mpa": 10, "sigma_yy_mpa": 20})
    assert r["sigma_zz_mpa"] == pytest.approx(7.5)


def test_mohr_coulomb_plane():
    # Ch 11, sec:mohr-coulomb-criterion and fig:mohr-coulomb-plane: phi = 30 deg, plane 30 deg from sigma_1,
    # theta = 45 + phi/2 = 60 deg to sigma_3, 2 theta = 90 + phi = 120 deg
    r = core.call("mohr_coulomb_strength", {"c_mpa": 10, "phi_deg": 30, "sigma3_mpa": 10})
    assert (r["plane_to_sigma1_deg"], r["theta_deg"], r["two_theta_deg"]) == pytest.approx((30, 60, 120))
    # derived from eq. in sec:mohr-coulomb-criterion with c = 10 MPa, sigma_3 = 10 MPa (inputs of the figure
    # script f4.py, not printed in the book): sigma_c = 2 (10) cos30/(1 - sin30) = 34.64, k_phi = 3,
    # sigma_1 = 34.64 + 3 (10) = 64.64
    assert r["sigma_c_mpa"] == pytest.approx(34.64, abs=0.005)
    assert r["k_phi"] == pytest.approx(3.0)
    assert r["sigma1_f_mpa"] == pytest.approx(64.64, abs=0.005)
    assert (r["centre_mpa"], r["radius_mpa"]) == pytest.approx(((64.641 + 10) / 2, (64.641 - 10) / 2), abs=0.001)


def test_mohr_coulomb_tension_of_sandstone_fit():
    # Ch 11, sec:design-data-and-stress-calculation: the fitted pair (c 22.9 MPa, phi 47.0 deg) implies
    # sigma_t = -18.1 MPa; its intercept 116.3 MPa exceeds sigma_ci = 110 MPa by about 6 per cent
    r = core.call("mohr_coulomb_strength", {"c_mpa": 22.9, "phi_deg": 47.0})
    assert r["sigma_t_mpa"] == pytest.approx(-18.1, abs=0.1)
    assert r["sigma_c_mpa"] == pytest.approx(116.3, abs=0.2)


def test_marble_hoek_brown():
    # Ch 11, sec:hoek-brown-intact worked example: sigma_1f = 215 MPa at sigma_3 = 20 MPa, sigma_t = -13.7 MPa
    r = core.call("hoek_brown_intact_strength", {"sigma_ci_mpa": 125, "mi": 9, "sigma3_mpa": 20})
    assert r["sigma1_f_mpa"] == pytest.approx(215, abs=0.5)
    assert r["sigma_t_mpa"] == pytest.approx(-13.7, abs=0.05)


@pytest.mark.parametrize("rock,s3,s1f,s1is,hb,hm,lab", [
    # Ch 11, Table tab:intact_strength_results
    ("granite", 21.06, 519.9, 67.39, -8.3, -8.5, -18.4),
    # sandstone HB tension: the table prints -6.5, but (110/2)(17 - sqrt(293)) = -6.448 rounds to -6.4; tested
    # against the equation (derived from eq. in sec:hoek-brown-intact; recorded as a book issue)
    ("sandstone", 12.15, 198.8, 21.87, -6.45, -5.4, -6.7),
    ("mudstone", 2.70, 34.6, 2.70, -6.4, -2.4, -3.1),
    ("limestone", 2.16, 99.3, 4.32, -7.0, -5.0, -4.5),
])
def test_intact_strength_table(rock, s3, s1f, s1is, hb, hm, lab):
    sci, mi, z, k = ROCKS[rock]
    r = core.call("hoek_brown_intact_strength", {"sigma_ci_mpa": sci, "mi": mi, "sigma3_mpa": s3,
                                                 "sigma1_demand_mpa": s1is})
    assert r["sigma1_f_mpa"] == pytest.approx(s1f, abs=0.1)
    t = core.call("tensile_strength_estimates", {"sigma_ci_mpa": sci, "mi": mi, "sigma_t_lab_mpa": lab})
    assert t["sigma_t_hb_mpa"] == pytest.approx(hb, abs=0.05)
    assert t["sigma_t_hm_mpa"] == pytest.approx(hm, abs=0.05)
    assert t["sigma_t_governing_mpa"] == pytest.approx(lab)
    d = core.call("intact_design_sequence", {"depth_m": z, "k": k, "gamma_kn_m3": 27, "sigma_ci_mpa": sci, "mi": mi})
    assert d["sigma1_f_mpa"] == pytest.approx(s1f, abs=0.1)
    assert d["sigma3_is_mpa"] == pytest.approx(s3, abs=0.005)


def test_intact_margin():
    # Ch 11, sec:design-data-and-stress-calculation: intact strength exceeds the major in-situ stress by a factor
    # of about 8 in the granite and 9 in the sandstone (519.9/67.39 and 198.8/21.87 from tab:intact_strength_results)
    g = core.call("hoek_brown_intact_strength", {"sigma_ci_mpa": 265, "mi": 32, "sigma3_mpa": 21.06,
                                                 "sigma1_demand_mpa": 67.39})
    s = core.call("hoek_brown_intact_strength", {"sigma_ci_mpa": 110, "mi": 17, "sigma3_mpa": 12.15,
                                                 "sigma1_demand_mpa": 21.87})
    assert g["capacity_over_demand"] == pytest.approx(519.9 / 67.39, abs=0.01)
    assert s["capacity_over_demand"] == pytest.approx(198.8 / 21.87, abs=0.01)
    assert round(g["capacity_over_demand"]) == 8 and round(s["capacity_over_demand"]) == 9


def test_marble_tension_and_griffith():
    # Ch 11, sec:griffith-tensile-cutoff: Hoek-Martin ratio 14.9, sigma_t -8.4 MPa, about three-fifths of HB;
    # fig:griffith-hb-marble caption: HB -13.7 MPa, HM -8.4 MPa, Griffith |sigma_t| = 15.6 MPa
    t = core.call("tensile_strength_estimates", {"sigma_ci_mpa": 125, "mi": 9})
    assert t["hm_ratio"] == pytest.approx(14.9, abs=0.05)
    assert t["sigma_t_hm_mpa"] == pytest.approx(-8.4, abs=0.05)
    assert t["sigma_t_hb_mpa"] == pytest.approx(-13.7, abs=0.05)
    assert t["hm_over_hb"] == pytest.approx(0.6, abs=0.02)
    assert t["sigma_t_griffith_mpa"] == pytest.approx(-15.6, abs=0.05)
    g = core.call("intact_griffith_strength", {"sigma_c_mpa": 125})
    assert g["sigma_t_mpa"] == pytest.approx(-15.6, abs=0.05)
    assert g["sigma1_f_mpa"] == pytest.approx(125)              # sigma_3 = 0 reduces to sigma_c = 8|sigma_t|
    # derived from eq. in sec:griffith-tensile-cutoff: (s1 - s3)^2 = 8 T (s1 + s3) holds at sigma_3 = 20 MPa
    g = core.call("intact_griffith_strength", {"sigma_t_mpa": -15.625, "sigma3_mpa": 20})
    s1, T = g["sigma1_f_mpa"], 15.625
    assert (s1 - 20) ** 2 == pytest.approx(8 * T * (s1 + 20), rel=1e-9)
    assert g["sigma_c_mpa"] == pytest.approx(125)


def test_tension_closest_to_lab():
    # Ch 11, sec:design-data-and-stress-calculation: for the mudstone the cut-off is the closer estimate;
    # for the sandstone all three lie within about 20 per cent
    m = core.call("tensile_strength_estimates", {"sigma_ci_mpa": 27, "mi": 4, "sigma_t_lab_mpa": -3.1})
    assert m["closest_to_lab"] == "hoek_martin"
    assert m["lab_over_hb"] == pytest.approx(0.5, abs=0.02)      # HB returns twice the measured value
    s = core.call("tensile_strength_estimates", {"sigma_ci_mpa": 110, "mi": 17, "sigma_t_lab_mpa": 6.7})
    assert s["sigma_t_governing_mpa"] == pytest.approx(-6.7)    # magnitude read as tension
    assert abs(s["sigma_t_hm_mpa"] / -6.7 - 1) <= 0.21


def test_mi_table():
    # Ch 11, Table tab:mi_values: marble 9 +/- 3, sandstone 17 +/- 4; Appendix E Table tab:mi: dolomite 9
    assert core.call("hoek_brown_intact_mi", {"rock_type": "marble"})[("mi")] == 9
    s = core.call("hoek_brown_intact_mi", {"rock_type": "sandstone"})
    assert (s["mi"], s["mi_low"], s["mi_high"]) == (17, 13, 21)
    assert core.call("hoek_brown_intact_mi", {"rock_type": "dolomite"})["mi"] == 9
    assert core.call("hoek_brown_intact_mi", {"rock_type": "limestone_crystalline"})["mi"] == 12


def test_sandstone_hb_points_and_fit():
    # Ch 11, Table tab:sandstone_hb_data and the Method 1 and 2 results below it:
    # R = 15.50 + 0.7325 C, phi 47.1 deg, c 22.8 MPa; sigma_1 = 116.3 + 6.432 sigma_3, phi 47.0 deg, c 22.9 MPa
    r = core.call("hoek_brown_intact_to_mohr_coulomb", {"sigma_ci_mpa": 110, "mi": 17, "sigma3_fit_max_mpa": 21.87})
    assert r["sigma3_points_mpa"] == pytest.approx(SANDSTONE_S3, abs=0.005)
    assert r["sigma1_points_mpa"] == pytest.approx(SANDSTONE_S1, abs=0.005)
    assert (r["a_m1_mpa"], r["b_m1"]) == pytest.approx((15.50, 0.7325), abs=(0.005))
    assert r["b_m1"] == pytest.approx(0.7325, abs=0.00005)
    assert (r["phi_m1_deg"], r["c_m1_mpa"]) == pytest.approx((47.1, 22.8), abs=0.05)
    assert (r["a_fit_mpa"], r["b_fit"]) == pytest.approx((116.3, 6.432), abs=0.05)
    assert r["b_fit"] == pytest.approx(6.432, abs=0.0005)
    assert (r["phi_m2_deg"], r["c_m2_mpa"]) == pytest.approx((47.0, 22.9), abs=0.05)
    assert r["a_fit_over_sci"] == pytest.approx(1.06, abs=0.005)    # exceeds sigma_ci by about 6 per cent
    assert r["sigma_t_fit_mpa"] == pytest.approx(-18.1, abs=0.05)


def test_sandstone_fit_from_printed_points():
    # Ch 11, Table tab:sandstone_hb_data fed to both methods: phi 47.1 / 22.8 (Method 1), 47.0 / 22.9 (Method 2)
    r = core.call("mohr_coulomb_fit_points", {"sigma3_mpa": SANDSTONE_S3, "sigma1_mpa": SANDSTONE_S1})
    assert (r["phi_m1_deg"], r["c_m1_mpa"]) == pytest.approx((47.1, 22.8), abs=0.05)
    assert (r["phi_m2_deg"], r["c_m2_mpa"]) == pytest.approx((47.0, 22.9), abs=0.05)


def test_sandstone_narrow_range():
    # Ch 11, sec:design-data-and-stress-calculation: over 0 <= sigma_3 <= 12.15 MPa Method 2 gives
    # phi 49.3 deg and c 20.9 MPa (higher phi, lower c than the wider range)
    r = core.call("intact_design_sequence", {"depth_m": 450, "k": 1.8, "gamma_kn_m3": 27, "sigma_ci_mpa": 110,
                                             "mi": 17, "fit_range": "min_insitu"})
    assert r["sigma3_fit_max_mpa"] == pytest.approx(12.15, abs=0.005)
    assert (r["phi_m2_deg"], r["c_m2_mpa"]) == pytest.approx((49.3, 20.9), abs=0.05)
    w = core.call("intact_design_sequence", {"depth_m": 450, "k": 1.8, "gamma_kn_m3": 27, "sigma_ci_mpa": 110,
                                             "mi": 17})
    assert (w["phi_m1_deg"], w["c_m1_mpa"]) == pytest.approx((47.1, 22.8), abs=0.05)
    assert w["phi_m2_deg"] < r["phi_m2_deg"] and w["c_m2_mpa"] > r["c_m2_mpa"]


def test_unit_weight_note():
    # Ch 11, sec:stress-and-the-in-situ-stress-field: gamma is the unit weight of the overlying rock OR soil; rock
    # spans 22 to 30 kN/m3 (Appendix E). A soil overburden is accepted with a note, not refused.
    r = core.call("intact_stress_demand", {"depth_m": 20, "k": 1.0, "gamma_kn_m3": 18})
    assert r["sigma_v_mpa"] == pytest.approx(0.36)                # derived from sigma_v = gamma z
    assert any("22-30" in n for n in r["notes"])
    r = core.call("intact_stress_demand", {"depth_m": 780, "k": 3.2, "gamma_kn_m3": 27})
    assert not any("22-30" in n for n in r["notes"])
    d = core.call("intact_design_sequence", {"depth_m": 450, "k": 1.8, "gamma_kn_m3": 12, "sigma_ci_mpa": 110, "mi": 17})
    assert any("unit error" in n for n in d["notes"])


def test_hoek_martin_cutoff_note():
    # Ch 11, sec:griffith-tensile-cutoff and fig:griffith-hb-marble: the marble's Hoek-Martin cut-off is -8.4 MPa,
    # (-125/14.92 = -8.38) inside the Hoek-Brown tensile strength -13.7 MPa; sigma_3 = -10 MPa lies between them
    r = core.call("hoek_brown_intact_strength", {"sigma_ci_mpa": 125, "mi": 9, "sigma3_mpa": -10})
    assert any("Hoek-Martin tensile cut-off -8.38" in n for n in r["notes"])
    r = core.call("hoek_brown_intact_strength", {"sigma_ci_mpa": 125, "mi": 9, "sigma3_mpa": 20})
    assert not any("Hoek-Martin" in n for n in r["notes"])


def test_griffith_tensile_sigma3_note():
    # Ch 11, sec:griffith-tensile-cutoff: the relation is stated for compressive stress states
    g = core.call("intact_griffith_strength", {"sigma_c_mpa": 125, "sigma3_mpa": -5})
    assert any("compressive stress states" in n for n in g["notes"])
    g = core.call("intact_griffith_strength", {"sigma_c_mpa": 125, "sigma3_mpa": 5})
    assert not any("compressive stress states" in n for n in g["notes"])


def test_mohr_circle_plane_stress():
    # derived from eq. in sec:mohr-coulomb-criterion (C, R and theta = 45 + phi/2) for c = 10 MPa, phi = 30 deg,
    # sigma_3 = 10 MPa, sigma_1 = 64.64 MPa: the plane at theta = 60 deg is the tangent point, where
    # sigma_n = C - R sin phi = 23.66 MPa and tau = R cos phi = 23.66 MPa = c + sigma_n tan phi
    s1 = 20 * 3 ** 0.5 + 30
    r = core.call("mohr_circle_plane_stress", {"sigma1_mpa": s1, "sigma3_mpa": 10, "theta_deg": 60})
    C, R = (s1 + 10) / 2, (s1 - 10) / 2
    assert (r["centre_mpa"], r["radius_mpa"]) == pytest.approx((C, R))
    assert r["sigma_n_mpa"] == pytest.approx(C - R * 0.5)
    assert r["tau_mpa"] == pytest.approx(R * 3 ** 0.5 / 2)
    assert r["tau_mpa"] == pytest.approx(10 + r["sigma_n_mpa"] * 3 ** -0.5)
    # Ch 11, sec:inelastic-behaviour-and-graphical-methods: the circle passes through (sigma_1, 0) and (sigma_3, 0)
    r0 = core.call("mohr_circle_plane_stress", {"sigma1_mpa": 50, "sigma3_mpa": 10, "theta_deg": 0})
    assert (r0["sigma_n_mpa"], r0["tau_mpa"]) == pytest.approx((50, 0))
    r90 = core.call("mohr_circle_plane_stress", {"sigma1_mpa": 50, "sigma3_mpa": 10, "theta_deg": 90})
    assert (r90["sigma_n_mpa"], r90["tau_mpa"]) == pytest.approx((10, 0), abs=1e-9)
    # slip check: a stronger joint (phi 35 deg) on the same plane does not slip; a weaker one (phi 25 deg) does
    j = core.call("mohr_circle_plane_stress", {"sigma1_mpa": s1, "sigma3_mpa": 10, "theta_deg": 60,
                                               "joint_c_mpa": 10, "joint_phi_deg": 35})
    assert j["slips"] is False and j["strength_over_stress"] > 1
    j = core.call("mohr_circle_plane_stress", {"sigma1_mpa": s1, "sigma3_mpa": 10, "theta_deg": 60,
                                               "joint_c_mpa": 10, "joint_phi_deg": 25})
    assert j["slips"] is True


def test_refusals():
    # stress demand: sigma_h above sigma_H, density for unit weight (schema maximum 35 kN/m3)
    with pytest.raises(core.ToolError, match="MAXIMUM horizontal"):
        core.call("intact_stress_demand", {"depth_m": 300, "k": 1.2, "k_h": 1.5})
    with pytest.raises(core.ToolError, match="gamma_kn_m3"):
        core.call("intact_stress_demand", {"depth_m": 780, "k": 3.2, "gamma_kn_m3": 2700})
    # elastic: nu = 0.5 (incompressible, K infinite), half a stress pair
    with pytest.raises(core.ToolError, match="nu"):
        core.call("intact_elastic_constants", {"e_gpa": 30, "nu": 0.5})
    with pytest.raises(core.ToolError, match="both sigma_xx_mpa"):
        core.call("intact_elastic_constants", {"e_gpa": 30, "nu": 0.25, "sigma_xx_mpa": 10})
    # Mohr-Coulomb: confinement below the tensile strength, demand in the wrong order
    with pytest.raises(core.ToolError, match="tensile strength"):
        core.call("mohr_coulomb_strength", {"c_mpa": 10, "phi_deg": 30, "sigma3_mpa": -20})
    with pytest.raises(core.ToolError, match="wrong order"):
        core.call("mohr_coulomb_strength", {"c_mpa": 10, "phi_deg": 30, "sigma3_mpa": 10, "sigma1_demand_mpa": 5})
    # Hoek-Brown: below the tensile strength (-13.7 MPa for the marble), demand in the wrong order
    with pytest.raises(core.ToolError, match="tensile strength"):
        core.call("hoek_brown_intact_strength", {"sigma_ci_mpa": 125, "mi": 9, "sigma3_mpa": -20})
    with pytest.raises(core.ToolError, match="wrong order"):
        core.call("hoek_brown_intact_strength", {"sigma_ci_mpa": 125, "mi": 9, "sigma3_mpa": 20, "sigma1_demand_mpa": 10})
    # Mohr circle: principal stresses in the wrong order, half a joint strength pair
    with pytest.raises(core.ToolError, match="wrong order"):
        core.call("mohr_circle_plane_stress", {"sigma1_mpa": 5, "sigma3_mpa": 10, "theta_deg": 30})
    with pytest.raises(core.ToolError, match="both joint_c_mpa"):
        core.call("mohr_circle_plane_stress", {"sigma1_mpa": 50, "sigma3_mpa": 10, "theta_deg": 30, "joint_c_mpa": 1})
    # m_i: rock type not in the tables
    with pytest.raises(core.ToolError, match="rock_type"):
        core.call("hoek_brown_intact_mi", {"rock_type": "limestone"})
    # tension: zero lab value
    with pytest.raises(core.ToolError, match="not a test result"):
        core.call("tensile_strength_estimates", {"sigma_ci_mpa": 110, "mi": 17, "sigma_t_lab_mpa": 0})
    # Griffith: both or neither, below tension
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("intact_griffith_strength", {"sigma_c_mpa": 125, "sigma_t_mpa": -15})
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("intact_griffith_strength", {})
    with pytest.raises(core.ToolError, match="failed in tension"):
        core.call("intact_griffith_strength", {"sigma_c_mpa": 125, "sigma3_mpa": -20})
    with pytest.raises(core.ToolError, match="non-zero"):
        core.call("intact_griffith_strength", {"sigma_t_mpa": 0})
    # fits: unequal lists, wrong order, no spread, non-frictional points, too few points
    with pytest.raises(core.ToolError, match="give pairs"):
        core.call("mohr_coulomb_fit_points", {"sigma3_mpa": [0, 5, 10], "sigma1_mpa": [100, 130, 150, 170]})
    with pytest.raises(core.ToolError, match="wrong order"):
        core.call("mohr_coulomb_fit_points", {"sigma3_mpa": [0, 5, 200], "sigma1_mpa": [100, 130, 150]})
    with pytest.raises(core.ToolError, match="all sigma_3 values are equal"):
        core.call("mohr_coulomb_fit_points", {"sigma3_mpa": [5, 5, 5], "sigma1_mpa": [100, 110, 120]})
    with pytest.raises(core.ToolError, match="frictional envelope"):
        core.call("mohr_coulomb_fit_points", {"sigma3_mpa": [0, 5, 10], "sigma1_mpa": [100, 90, 80]})
    with pytest.raises(core.ToolError, match="n_points"):
        core.call("hoek_brown_intact_to_mohr_coulomb", {"sigma_ci_mpa": 110, "mi": 17, "sigma3_fit_max_mpa": 21.87,
                                                        "n_points": 2})
    with pytest.raises(core.ToolError, match="sigma3_fit_max_mpa"):
        core.call("hoek_brown_intact_to_mohr_coulomb", {"sigma_ci_mpa": 110, "mi": 17, "sigma3_fit_max_mpa": 0})
