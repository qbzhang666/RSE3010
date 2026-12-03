"""Chapter 12 tools of the book agent against the book's printed values.

The sandstone of Section sec:sandstone-worked-example (sigma_ci 110 MPa, m_i 17, GSI 63, E_i 30 GPa, RMR 60, depth
450 m, k 1.8, gamma 27 kN/m3) carries every golden value. Each value cites where the book prints it.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

SAND = dict(sigma_ci_mpa=110, mi=17, gsi=63)


@pytest.mark.parametrize("d,mb,s,a", [
    # Ch 12, Table tab:modulus_comparison: m_b, s, a_HB for D = 0 and D = 0.8
    (0.0, 4.535, 0.01639, 0.502),
    (0.8, 1.879, 0.00368, 0.502),
])
def test_hb_constants_sandstone(d, mb, s, a):
    r = core.call("hb_constants_rock_mass", {"gsi": 63, "mi": 17, "d": d})
    assert r["mb"] == pytest.approx(mb, abs=5e-4)
    assert r["s"] == pytest.approx(s, abs=5e-6)
    assert r["a_hb"] == pytest.approx(a, abs=5e-4)


def test_hb_constants_intact_limit():
    # Ch 12, sec:the-generalised-hoek-brown-criterion (and App F step 1): GSI 100, D 0 give m_b = m_i, s = 1, a = 0.5
    r = core.call("hb_constants_rock_mass", {"gsi": 100, "mi": 17, "d": 0})
    assert (r["mb"], r["s"], r["a_hb"]) == pytest.approx((17, 1, 0.5), abs=1e-12)


@pytest.mark.parametrize("d,scm,stm,sthm,s1", [
    # Ch 12, Table tab:modulus_comparison: sigma_cm, sigma_tm, sigma_tm,HM, sigma_1m^f at sigma_3^IS = 12.15 MPa.
    # The table (l.443) and the fig:hb-disturbance-sandstone caption (l.424) print 91.2 for D = 0; the equation of
    # sec:rock-mass-strength-and-deformability at full precision gives 91.145 (91.1; the figure CSV holds 91.1453,
    # the text says 91 MPa), while the rounded printed constants give 91.16. Recorded as a rounding book issue;
    # the tool is tested against the equation value (derived from eq.) and, loosely, against the printed 91.2
    (0.0, 13.95, -0.40, -0.68, 91.15),
    (0.8, 6.58, -0.22, -0.32, 62.5),
])
def test_rock_mass_strength_sandstone(d, scm, stm, sthm, s1):
    r = core.call("rock_mass_strength", {**SAND, "d": d, "sigma3_mpa": 12.15})
    assert r["sigma_cm_mpa"] == pytest.approx(scm, abs=0.005)
    assert r["sigma_tm_mpa"] == pytest.approx(stm, abs=0.006)
    assert r["sigma_tm_hm_mpa"] == pytest.approx(sthm, abs=0.005)
    assert r["sigma1_mpa"] == pytest.approx(s1, abs=0.05 if d else 0.01)
    assert r["sigma1_mpa"] == pytest.approx(91.2 if d == 0 else 62.5, abs=0.06)     # printed values, tab and caption
    # Ch 12, sec:rock-mass-strength-and-deformability and fig:hb-disturbance-sandstone: the Hoek-Martin value lies
    # outside the envelope (more tensile) for both D, so it is non-binding
    assert r["tension_cutoff"] == "non_binding"


def test_insitu_capacity_sandstone():
    # Ch 12, sec:sandstone-worked-example: sigma_1^IS 21.87, sigma_3^IS 12.15, fit max 21.87 MPa; capacity printed
    # as 91.2 MPa in tab:modulus_comparison, 91.145 by its equation at full precision (rounding, see above)
    r = core.call("rock_mass_insitu_capacity", {**SAND, "d": 0, "depth_m": 450, "k": 1.8, "gamma_kn_m3": 27})
    assert r["sigma1_is_mpa"] == pytest.approx(21.87, abs=0.005)
    assert r["sigma3_is_mpa"] == pytest.approx(12.15, abs=0.005)
    assert r["sigma3_fit_max_mpa"] == pytest.approx(21.87, abs=0.005)
    assert r["sigma1m_f_mpa"] == pytest.approx(91.15, abs=0.01)
    # Ch 12, fig:hb-disturbance-sandstone caption: 62.5 MPa for D = 0.8
    r = core.call("rock_mass_insitu_capacity", {**SAND, "d": 0.8, "depth_m": 450, "k": 1.8, "gamma_kn_m3": 27})
    assert r["sigma1m_f_mpa"] == pytest.approx(62.5, abs=0.05)


def test_mc_fit_sandstone_full_range():
    # Ch 12, Table tab:example: six points over 0..21.87 MPa; Method 1 R = 3.85 + 0.673 C, phi 42.3, c 5.2;
    # Method 2 sigma_1 = 25.1 + 4.98 sigma_3, phi 41.7, c 5.6
    r = core.call("rock_mass_mc_fit", {**SAND, "d": 0, "sigma3_fit_max_mpa": 21.87})
    assert r["sigma3_points_mpa"] == pytest.approx([0, 4.37, 8.75, 13.12, 17.50, 21.87], abs=0.006)
    assert r["sigma1_points_mpa"] == pytest.approx([13.95, 52.98, 76.14, 95.13, 111.91, 127.24], abs=0.006)
    assert (r["a_m1_mpa"], r["b_m1"]) == pytest.approx((3.85, 0.673), abs=0.005)
    assert (r["phi_m1_deg"], r["c_m1_mpa"]) == pytest.approx((42.3, 5.2), abs=0.05)
    assert (r["a_m2_mpa"], r["b_m2"]) == pytest.approx((25.1, 4.98), abs=0.05)
    assert (r["phi_m2_deg"], r["c_m2_mpa"]) == pytest.approx((41.7, 5.6), abs=0.05)


def test_mc_fit_sandstone_narrow_range():
    # Ch 12, sec:sandstone-worked-example: refit over 0..sigma_3^IS = 12.15 MPa gives phi 46.0, c 4.3 (Method 2)
    r = core.call("rock_mass_mc_fit", {**SAND, "d": 0, "sigma3_fit_max_mpa": 12.15})
    assert (r["phi_m2_deg"], r["c_m2_mpa"]) == pytest.approx((46.0, 4.3), abs=0.05)


def test_mc_fit_intact_sandstone():
    # GSI 100, D 0 is the intact criterion. Ch 11, tab:sandstone_hb_data points and l.1130-1134: Method 1
    # R = 15.50 + 0.7325 C (phi 47.1, c 22.8); Method 2 sigma_1 = 116.3 + 6.432 sigma_3 (phi 47.0, c 22.9).
    # Ch 12 l.535 quotes the intercept as about 6 per cent above sigma_ci
    r = core.call("rock_mass_mc_fit", {**SAND, "gsi": 100, "d": 0, "sigma3_fit_max_mpa": 21.87})
    assert r["sigma1_points_mpa"] == pytest.approx([110.00, 146.78, 177.45, 204.53, 229.20, 252.08], abs=0.006)
    assert r["a_m1_mpa"] == pytest.approx(15.50, abs=0.005)
    assert r["b_m1"] == pytest.approx(0.7325, abs=0.00005)
    assert r["a_m2_mpa"] == pytest.approx(116.3, abs=0.05)
    assert r["b_m2"] == pytest.approx(6.432, abs=0.0005)
    assert (r["phi_m1_deg"], r["c_m1_mpa"]) == pytest.approx((47.1, 22.8), abs=0.05)
    assert (r["phi_m2_deg"], r["c_m2_mpa"]) == pytest.approx((47.0, 22.9), abs=0.05)
    assert r["a_m2_mpa"] / 110 == pytest.approx(1.06, abs=0.005)


@pytest.mark.parametrize("d,em,ratio", [
    # Ch 12, tab:modulus_comparison (17.6, 6.1 GPa) and fig:modulus-gsi caption (E_m/E_i 0.59 and 0.20)
    (0.0, 17.6, 0.59),
    (0.8, 6.1, 0.20),
])
def test_modulus_hd_generalised(d, em, ratio):
    r = core.call("modulus_hd_generalised", {"ei_gpa": 30, "gsi": 63, "d": d})
    assert r["em_gpa"] == pytest.approx(em, abs=0.05)
    assert r["em_over_ei"] == pytest.approx(ratio, abs=0.005)


def test_modulus_hd_generalised_appendix_checks():
    # App F, sec:seq-parameters step 3: at D = 0, E_m/E_i about 0.08 at GSI 30 and about 0.73 at GSI 70
    assert core.call("modulus_hd_generalised", {"ei_gpa": 1, "gsi": 30, "d": 0})["em_over_ei"] == pytest.approx(0.08, abs=0.005)
    assert core.call("modulus_hd_generalised", {"ei_gpa": 1, "gsi": 70, "d": 0})["em_over_ei"] == pytest.approx(0.73, abs=0.005)


@pytest.mark.parametrize("d,em", [(0.0, 25.1), (0.8, 3.1)])   # Ch 12, tab:modulus_comparison
def test_modulus_hd_simplified(d, em):
    assert core.call("modulus_hd_simplified", {"gsi": 63, "d": d})["em_gpa"] == pytest.approx(em, abs=0.05)


@pytest.mark.parametrize("d,em", [(0.0, 21.1), (0.8, 12.7)])   # Ch 12, tab:modulus_comparison
def test_modulus_gsi_sigma_ci(d, em):
    r = core.call("modulus_gsi_sigma_ci", {"sigma_ci_mpa": 110, "gsi": 63, "d": d})
    assert r["em_gpa"] == pytest.approx(em, abs=0.05)
    assert r["root_term"] is False                               # sigma_ci > 100 MPa: root term omitted


def test_modulus_gsi_sigma_ci_root_branch():
    # derived from the eq. in sec:rock-mass-strength-and-deformability: sigma_ci 25 MPa, GSI 50, D 0:
    # sqrt(0.25) x 10^(40/40) = 0.5 x 10 = 5.0 GPa
    r = core.call("modulus_gsi_sigma_ci", {"sigma_ci_mpa": 25, "gsi": 50, "d": 0})
    assert r["em_gpa"] == pytest.approx(5.0, abs=1e-9)
    assert r["root_term"] is True


@pytest.mark.parametrize("method,em", [("bieniawski", 20.0), ("serafim_pereira", 17.8)])  # tab:modulus_comparison
def test_modulus_rmr(method, em):
    assert core.call("modulus_rmr", {"rmr": 60, "method": method})["em_gpa"] == pytest.approx(em, abs=0.05)


def test_modulus_q_system():
    # derived from the eq. in sec:rock-mass-strength-and-deformability (the book prints no number):
    # Q = 10, sigma_ci = 100 MPa: Q_c = 10, E_m = 10 x 10^(1/3) = 21.54 GPa
    r = core.call("modulus_q_system", {"q": 10, "sigma_ci_mpa": 100})
    assert r["qc"] == pytest.approx(10.0)
    assert r["em_gpa"] == pytest.approx(21.54, abs=0.005)


def test_modulus_estimates_compare_sandstone():
    # Ch 12, tab:modulus_comparison and text: D = 0, five estimates 17.6, 25.1, 21.1, 20.0, 17.8 GPa, spanning
    # 17.6 to 25.1 (about 40 per cent)
    r = core.call("modulus_estimates_compare", {"gsi": 63, "d": 0, "ei_gpa": 30, "sigma_ci_mpa": 110, "rmr": 60})
    got = (r["em_hd_generalised_gpa"], r["em_hd_simplified_gpa"], r["em_gsi_sigma_ci_gpa"], r["em_bieniawski_gpa"],
           r["em_serafim_pereira_gpa"])
    assert got == pytest.approx((17.6, 25.1, 21.1, 20.0, 17.8), abs=0.05)
    assert (r["range_min_gpa"], r["range_max_gpa"]) == pytest.approx((17.6, 25.1), abs=0.05)
    assert r["range_ratio"] == pytest.approx(1.4, abs=0.05)
    # D = 0.8: the three that admit D span 3.1 to 12.7, a factor of four, and the simplified one is now the lowest
    r = core.call("modulus_estimates_compare", {"gsi": 63, "d": 0.8, "ei_gpa": 30, "sigma_ci_mpa": 110, "rmr": 60})
    assert (r["range_min_gpa"], r["range_max_gpa"]) == pytest.approx((3.1, 12.7), abs=0.05)
    assert r["range_ratio"] == pytest.approx(4.0, abs=0.15)
    assert r["lowest"] == "Hoek-Diederichs simplified"
    # tab:modulus_comparison prints '--' for the rating-based moduli at D = 0.8: they appear only as ref_ values
    assert "em_bieniawski_gpa" not in r and "em_serafim_pereira_gpa" not in r
    assert (r["ref_em_bieniawski_gpa"], r["ref_em_serafim_pereira_gpa"]) == pytest.approx((20.0, 17.8), abs=0.05)


def test_disturbance_factor_table():
    # Ch 12, Table tab:Dfactor
    for exc, d in (("tbm", 0.0), ("good_blasting", 0.5), ("poor_blasting", 0.8), ("very_poor_blasting", 1.0)):
        assert core.call("rock_mass_disturbance_factor", {"excavation": exc})["d"] == d
    # App E, Table tab:d-factor: mechanical excavation in squeezing ground 0-0.5, a range: no single D returned
    r = core.call("rock_mass_disturbance_factor", {"excavation": "mechanical_squeezing"})
    assert (r["d_min"], r["d_max"]) == (0.0, 0.5)
    assert r["d"] is None and any("judgement" in n for n in r["notes"])
    # App E, Table tab:d-factor: slope excavation 0.7 (controlled) and 1.0 (production blasting)
    assert core.call("rock_mass_disturbance_factor", {"excavation": "slope_controlled_blasting"})["d"] == 0.7
    assert core.call("rock_mass_disturbance_factor", {"excavation": "slope_production_blasting"})["d"] == 1.0


def test_refusals():
    with pytest.raises(core.ToolError, match="RMR > 50"):
        core.call("modulus_rmr", {"rmr": 45, "method": "bieniawski"})
    with pytest.raises(core.ToolError, match="tensile strength"):
        core.call("rock_mass_strength", {**SAND, "d": 0, "sigma3_mpa": -1.0})
    with pytest.raises(core.ToolError, match="ei_gpa"):
        core.call("modulus_hd_generalised", {"gsi": 63, "d": 0})
    with pytest.raises(core.ToolError, match=r"\bd: 80 is greater than the maximum of 1"):
        core.call("hb_constants_rock_mass", {"gsi": 63, "mi": 17, "d": 80})
    with pytest.raises(core.ToolError, match="gamma_kn_m3"):
        core.call("rock_mass_insitu_capacity", {**SAND, "d": 0, "depth_m": 450, "k": 1.8, "gamma_kn_m3": 2700})
    with pytest.raises(core.ToolError, match="sigma_ci_mpa"):
        core.call("modulus_estimates_compare", {"gsi": 63, "d": 0, "q": 10})
    r = core.call("modulus_estimates_compare", {"gsi": 40, "d": 0, "rmr": 45})
    assert "em_bieniawski_gpa" not in r and any("RMR > 50" in n for n in r["notes"])
