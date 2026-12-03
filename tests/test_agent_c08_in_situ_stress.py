"""Chapter 8 (in-situ stress) tools of the book agent against the book's printed values.

Each golden value cites where the book prints it (chapters/c08-in-situ-stress.tex), or, where the book prints no
number, the printed equation it was derived from by hand.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402


def test_vertical_stress():
    # derived from sigma_v = gamma z in sec:k-ratio, with gamma = 27 kN/m3 of fig:k-depth-envelope: 1000 m -> 27 MPa
    r = core.call("stress_vertical_overburden", {"depth_m": 1000, "gamma_kn_m3": 27})
    assert r["sigma_v_mpa"] == pytest.approx(27.0, abs=1e-9)
    r = core.call("stress_vertical_overburden", {"depth_m": 1000, "gamma_kn_m3": 27, "k": 2.0})
    assert r["sigma_h_mpa"] == pytest.approx(54.0, abs=1e-9)
    assert (r["sigma_1_mpa"], r["sigma_3_mpa"]) == pytest.approx((54.0, 27.0))


@pytest.mark.parametrize("nu,k", [(0.2, 0.25), (0.3, 0.43)])
def test_confined_elastic(nu, k):
    # Ch 8, sec:stress-components: nu between 0.2 and 0.3 gives k between 0.25 and 0.43
    assert core.call("stress_k_confined_elastic", {"nu": nu})["k"] == pytest.approx(k, abs=0.005)


@pytest.mark.parametrize("z,lo,hi", [(100, 1.3, 15.5), (1000, 0.4, 2.0)])
def test_hoek_brown_envelope(z, lo, hi):
    # Ch 8, sec:k-ratio: at 100 m k between 1.3 and 15.5, at 1000 m between 0.4 and 2.0 (also fig:k-depth-envelope)
    r = core.call("stress_k_envelope_hoek_brown", {"depth_m": z})
    assert (r["k_lower"], r["k_upper"]) == pytest.approx((lo, hi), abs=0.005)


def test_hoek_brown_envelope_stresses():
    # derived from the envelope of sec:k-ratio and gamma = 27 kN/m3 (fig:k-depth-envelope): 1000 m -> 10.8 to 54 MPa
    r = core.call("stress_k_envelope_hoek_brown", {"depth_m": 1000, "gamma_kn_m3": 27})
    assert (r["sigma_h_lower_mpa"], r["sigma_h_upper_mpa"]) == pytest.approx((10.8, 54.0), abs=1e-9)


@pytest.mark.parametrize("z,eh,k", [
    # derived from k = 0.25 + 7 E_h (0.001 + 1/z), sec:k-ratio (the book prints no evaluated value)
    (1000, 50, 0.95),
    (500, 50, 1.30),
    (1200, 20, 0.250 + 140 * (0.001 + 1 / 1200)),
])
def test_sheorey(z, eh, k):
    r = core.call("sheorey_k_ratio", {"depth_m": z, "eh_gpa": eh})
    assert r["k"] == pytest.approx(k, rel=1e-9)
    assert r["within_envelope"]


def test_sheorey_stress():
    # derived from sec:k-ratio: z = 1000 m, E_h = 50 GPa, gamma = 27 -> k 0.95, sigma_h = 25.65 MPa
    r = core.call("sheorey_k_ratio", {"depth_m": 1000, "eh_gpa": 50, "gamma_kn_m3": 27})
    assert r["sigma_h_mpa"] == pytest.approx(25.65, rel=1e-9)


@pytest.mark.parametrize("z,dz,k", [
    # derived from the caption of fig:erosion-unloading, k = 1 + (1 - nu/(1 - nu)) dz/z with nu = 0.25
    (100, 500, 1 + (2 / 3) * 5),
    (500, 1000, 1 + (2 / 3) * 2),
    (300, 0, 1.0),
])
def test_erosion(z, dz, k):
    r = core.call("stress_erosion_unloading", {"depth_m": z, "eroded_m": dz, "nu": 0.25})
    assert r["k"] == pytest.approx(k, rel=1e-9)
    assert r["k_confined"] == pytest.approx(1 / 3)


def test_hydrofrac_caption():
    # Ch 8, fig:hydrofrac-record caption: sigma_h = 10, sigma_H = 16, T = 5, p_0 = 1 MPa, with P_s = sigma_h,
    # P_b = 3 sigma_h - sigma_H + T - p_0 = 18 and P_r = P_b - T = 13 (evaluated from the printed relations)
    r = core.call("hydrofrac_interpret", {"ps_mpa": 10, "pr_mpa": 13, "pore_pressure_mpa": 1})
    assert r["shmin_mpa"] == pytest.approx(10.0)
    assert r["shmax_mpa"] == pytest.approx(16.0)
    r = core.call("hydrofrac_interpret", {"ps_mpa": 10, "pb_mpa": 18, "tensile_strength_mpa": 5,
                                          "pore_pressure_mpa": 1})
    assert r["shmax_mpa"] == pytest.approx(16.0) and r["basis"] == "breakdown"
    r = core.call("hydrofrac_interpret", {"ps_mpa": 10, "pr_mpa": 13, "pb_mpa": 18, "tensile_strength_mpa": 5,
                                          "pore_pressure_mpa": 1})
    assert r["shmax_reopening_mpa"] == pytest.approx(16.0) and r["shmax_breakdown_mpa"] == pytest.approx(16.0)


@pytest.mark.parametrize("shmax,width", [(35, 34), (45, 73)])
def test_breakout_width(shmax, width):
    # Ch 8, fig:borehole-breakout caption: sigma_h = 20, C0 = 80 MPa, width 34 deg at sigma_H = 35 and 73 deg at 45
    r = core.call("breakout_width", {"shmax_mpa": shmax, "shmin_mpa": 20, "c0_mpa": 80})
    assert r["width_deg"] == pytest.approx(width, abs=0.5)
    assert r["breakout"]


def test_breakout_none():
    # derived from the Kirsch wall stress of fig:borehole-breakout: max 3 sigma_H - sigma_h = 70 < C0 = 80, no breakout
    r = core.call("breakout_width", {"shmax_mpa": 30, "shmin_mpa": 20, "c0_mpa": 80})
    assert r["width_deg"] == 0 and not r["breakout"]


@pytest.mark.parametrize("width,shmax", [(34, 35), (73, 45)])
def test_breakout_inverse(width, shmax):
    # Ch 8, fig:borehole-breakout caption read backwards: widths 34 and 73 deg at sigma_h 20, C0 80 -> sigma_H 35, 45
    r = core.call("breakout_shmax_from_width", {"width_deg": width, "shmin_mpa": 20, "c0_mpa": 80})
    assert r["shmax_mpa"] == pytest.approx(shmax, rel=0.01)


def test_breakout_azimuths():
    # Ch 8, sec:indirect-evidence: breakouts in the sigma_h direction, tensile fractures in the sigma_H direction
    # (derived: breakouts centred on azimuth 210 -> sigma_h 030, sigma_H 120)
    r = core.call("breakout_stress_azimuths", {"breakout_azimuth_deg": 210})
    assert r["shmin_azimuth_deg"] == pytest.approx(30.0)
    assert r["shmax_azimuth_deg"] == pytest.approx(120.0)
    assert r["tensile_fracture_azimuth_deg"] == pytest.approx(120.0)


def test_kirsch_bracket_1000m():
    # Ch 8, fig:stress-bracket-kirsch caption: at 1000 m the envelope k 0.4 to 2.0, crown stress varies 25-fold;
    # stresses derived with gamma = 27 kN/m3: crown 5.4 and 135 MPa, sidewall 70.2 and 27 MPa
    r = core.call("stress_kirsch_bracket", {"depth_m": 1000, "gamma_kn_m3": 27})
    assert (r["k_lower"], r["k_upper"]) == pytest.approx((0.4, 2.0))
    assert r["crown_stress_ratio"] == pytest.approx(25.0)
    assert (r["crown_lower_mpa"], r["crown_upper_mpa"]) == pytest.approx((5.4, 135.0))
    assert (r["sidewall_lower_mpa"], r["sidewall_upper_mpa"]) == pytest.approx((70.2, 27.0))
    assert not r["crown_tension_at_lower"]
    # derived from the same caption's (3k - 1) and (3 - k): the upper bound gives the larger crown stress, the lower
    # bound the larger sidewall stress (also backmatter/appendix-f-closed-form-solutions.tex, lines 65-66)
    assert r["governing_crown_compression"] == "upper"
    assert r["governing_sidewall_compression"] == "lower"


def test_erosion_general_k0_note():
    # derived from the statement in the caption of fig:erosion-unloading; the book prints only k0 = 1, so a note
    # flags any other k0: z = 100, dz = 100, nu = 0.25, k0 = 0.5 -> 0.5 + (0.5 - 1/3) x 1 = 0.667
    r = core.call("stress_erosion_unloading", {"depth_m": 100, "eroded_m": 100, "nu": 0.25, "k0": 0.5})
    assert r["k"] == pytest.approx(0.5 + (0.5 - 1 / 3))
    assert any("k0 = 1" in n for n in r["notes"])


def test_kirsch_bracket_crown_tension():
    # Ch 8, fig:stress-bracket-kirsch caption: below k = 1/3 the crown is in tension
    r = core.call("stress_kirsch_bracket", {"depth_m": 500, "gamma_kn_m3": 27, "k_lower": 0.25, "k_upper": 1.5})
    assert r["crown_tension_at_lower"] and r["crown_stress_ratio"] is None
    assert r["crown_lower_mpa"] == pytest.approx(-0.25 * 13.5)


def test_refusals():
    with pytest.raises(core.ToolError, match="topography"):
        core.call("stress_vertical_overburden", {"depth_m": 120, "gamma_kn_m3": 26, "setting": "valley_floor"})
    with pytest.raises(core.ToolError, match="gamma_kn_m3"):
        core.call("stress_vertical_overburden", {"depth_m": 120, "gamma_kn_m3": 2650})
    with pytest.raises(core.ToolError, match="principal stress is vertical"):
        core.call("hydrofrac_interpret", {"ps_mpa": 10, "pr_mpa": 13, "pore_pressure_mpa": 1,
                                          "principal_stress_vertical": False})
    with pytest.raises(core.ToolError, match="tensile strength"):
        core.call("hydrofrac_interpret", {"ps_mpa": 12, "pb_mpa": 20, "pore_pressure_mpa": 2})
    with pytest.raises(core.ToolError, match="reopening pressure P_r"):
        core.call("hydrofrac_interpret", {"ps_mpa": 12, "pore_pressure_mpa": 2})
    with pytest.raises(core.ToolError, match="inconsistent"):
        core.call("hydrofrac_interpret", {"ps_mpa": 10, "pr_mpa": 19, "pb_mpa": 18, "tensile_strength_mpa": 5,
                                          "pore_pressure_mpa": 1})
    with pytest.raises(core.ToolError, match="below sigma_h"):
        core.call("hydrofrac_interpret", {"ps_mpa": 10, "pr_mpa": 25, "pore_pressure_mpa": 1})
    with pytest.raises(core.ToolError, match="all round"):
        core.call("breakout_width", {"shmax_mpa": 45, "shmin_mpa": 40, "c0_mpa": 50})
    with pytest.raises(core.ToolError, match="swapped"):
        core.call("breakout_width", {"shmax_mpa": 20, "shmin_mpa": 45, "c0_mpa": 80})
    with pytest.raises(core.ToolError, match="120 deg"):
        core.call("breakout_shmax_from_width", {"width_deg": 130, "shmin_mpa": 20, "c0_mpa": 80})
    with pytest.raises(core.ToolError, match="below 2 sigma_h"):
        core.call("breakout_shmax_from_width", {"width_deg": 60, "shmin_mpa": 50, "c0_mpa": 80})
    # C0 = 2 sigma_h exactly: sigma_H = sigma_h, uniform wall stress, no breakout width defined
    with pytest.raises(core.ToolError, match="at or below 2 sigma_h"):
        core.call("breakout_shmax_from_width", {"width_deg": 60, "shmin_mpa": 40, "c0_mpa": 80})
    # fig:borehole-breakout caption: the relation is for no fluid pressure in a vertical hole
    with pytest.raises(core.ToolError, match="fluid pressure"):
        core.call("breakout_width", {"shmax_mpa": 45, "shmin_mpa": 20, "c0_mpa": 80, "fluid_pressure_mpa": 5})
    with pytest.raises(core.ToolError, match="fluid pressure"):
        core.call("breakout_shmax_from_width", {"width_deg": 34, "shmin_mpa": 20, "c0_mpa": 80,
                                                "fluid_pressure_mpa": 5})
    with pytest.raises(core.ToolError, match="vertical principal stress"):
        core.call("breakout_width", {"shmax_mpa": 45, "shmin_mpa": 20, "c0_mpa": 80,
                                     "principal_stress_vertical": False})
    with pytest.raises(core.ToolError, match="tension"):
        core.call("stress_erosion_unloading", {"depth_m": 50, "eroded_m": 500, "nu": 0.3, "k0": 0.3})
    with pytest.raises(core.ToolError, match="both"):
        core.call("stress_kirsch_bracket", {"depth_m": 1000, "gamma_kn_m3": 27, "k_lower": 0.5})
    with pytest.raises(core.ToolError, match="exceeds"):
        core.call("stress_kirsch_bracket", {"depth_m": 1000, "gamma_kn_m3": 27, "k_lower": 2, "k_upper": 1})
    with pytest.raises(core.ToolError, match="nu"):
        core.call("stress_k_confined_elastic", {"nu": 0.5})
