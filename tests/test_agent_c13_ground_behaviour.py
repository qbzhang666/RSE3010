"""Chapter 13 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees. The
chapter prints no wedge-silo equation, no wedge-silo number and not the coefficients K = 0.8 (silo) and 0.4
(wedge). The wedge-silo values below are therefore figure data, figures/ch13/wedge-silo.csv and
face-pressure-window.csv (written by tools/figs/f5.py, not printed in the book): they are a parity check with the
book's figures only. Book fidelity rests on the caption statements, tested separately.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

SAND = dict(d_m=10, gamma_kn_m3=20, phi_deg=30)
WINDOW = dict(d_m=10, phi_deg=30, gamma_sat_kn_m3=20)


# --- behaviour class -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lb,cls,treat", [
    # Ch 13, sec:sidewalls-fractured: l_b/B < 0.1 continuum, > 1/3 discrete, between them run both;
    # massive beyond the boundary of about 3 drawn (not printed) in fig:behaviour-class-map, indicative per caption
    (0.05, "heavily_fractured", "continuum"),
    (0.2, "transition", "run_both"),
    (1.0, "blocky", "discrete"),
    (5.0, "massive", "continuum"),
])
def test_behaviour_class_block_size(lb, cls, treat):
    r = core.call("behaviour_class", {"strength_to_stress": "high", "block_size_m": lb * 10, "span_m": 10})
    assert r["behaviour_class"] == cls and r["treatment"] == treat
    assert r["lb_over_b"] == pytest.approx(lb)


def test_behaviour_class_low_ratio_and_stratified():
    # Ch 13, sec:behaviour-classes: at a low strength ratio weak intact material -> weak and soft ground,
    # strong and brittle -> high-stress ground; bedding dominant -> stratified (fig:behaviour-class-map caption)
    assert core.call("behaviour_class", {"strength_to_stress": "low", "intact_material": "weak"})[
        "behaviour_class"] == "weak_soft"
    r = core.call("behaviour_class", {"strength_to_stress": "low", "intact_material": "strong_brittle",
                                      "block_size_m": 5, "span_m": 6})
    assert r["behaviour_class"] == "high_stress" and "Chapter 14" in r["analysis_route"]
    r = core.call("behaviour_class", {"strength_to_stress": "high", "dominant_structure": "bedding"})
    assert r["behaviour_class"] == "stratified" and "voussoir" in r["analysis_route"]


# --- roof bolting -----------------------------------------------------------------------------------------------

def test_suspension_load():
    # Ch 13, sec:laminated-roof-support and fig:roof-bolt-load: 1.5 m x 1.5 m, 1.0 m at 25 kN/m3 -> 56 kN
    r = core.call("roof_bolt_suspension_load", {"gamma_kn_m3": 25, "thickness_m": 1.0, "spacing_m": 1.5})
    assert r["load_kn"] == pytest.approx(56, abs=0.5)
    # fig:roof-bolt-load: the band is the 130-180 kN yield load of a 20 mm rebar (tab:support-props); the 56 kN
    # point lies below it, FoS 130/56.25 derived from the same equation
    r = core.call("roof_bolt_suspension_load", {"gamma_kn_m3": 25, "thickness_m": 1.0, "spacing_m": 1.5,
                                                "bolt_capacity_kn": 130, "bolt_length_m": 2.4})
    assert r["fos"] == pytest.approx(130 / 56.25, rel=1e-9)
    assert r["anchorage_length_m"] == pytest.approx(1.4)
    assert any("bond" in n for n in r["notes"])


def test_beam_building():
    # Ch 13, sec:laminated-roof-support: four beds bolted into one beam are sixteen times as stiff (n^2)
    assert core.call("roof_beam_building_stiffness", {"n_beds": 4})["stiffness_ratio"] == pytest.approx(16)
    # derived from the cube law of the same section: beds 0.2 m and 0.4 m -> 0.6^3/(0.2^3 + 0.4^3) = 3.0
    r = core.call("roof_beam_building_stiffness", {"n_beds": 2, "thicknesses_m": [0.2, 0.4]})
    assert r["stiffness_ratio"] == pytest.approx(3.0)


def test_bolting_mode():
    # Ch 13, sec:laminated-roof-support: competent horizon within bolt length -> suspension; none -> beam building
    # (cables extend the reach); slip at the abutments of a voussoir bed -> clamping. The book names no
    # alternative to suspension.
    r = core.call("roof_bolting_mode", {"competent_horizon_within_reach": True})
    assert r["mode"] == "suspension" and r["alternative"] is None
    r = core.call("roof_bolting_mode", {"competent_horizon_within_reach": False})
    assert r["mode"] == "beam_building" and r["alternative"] == "cable_suspension"
    assert core.call("roof_bolting_mode", {"competent_horizon_within_reach": True,
                                           "concern": "abutment_slip"})["mode"] == "clamping"


# --- face stability ---------------------------------------------------------------------------------------------

def test_stability_ratio_example():
    # Ch 13, sec:face-stability-analysis: gamma 20, axis 15 m -> overburden 300 kPa, N <= 6 needs s_u >= 50 kPa;
    # fig:stability-ratio-pressure: at z = 15 m no face pressure is needed once s_u >= 50 kPa
    r = core.call("face_stability_ratio", {"gamma_kn_m3": 20, "z_axis_m": 15, "su_kpa": 50})
    assert r["overburden_kpa"] == pytest.approx(300)
    assert r["su_min_unsupported_kpa"] == pytest.approx(50)
    assert r["stability_ratio"] == pytest.approx(6.0) and r["stable"]
    assert r["sigma_t_required_kpa"] == pytest.approx(0.0)


def test_stability_ratio_face_pressure():
    # derived from the eq. in the caption of fig:stability-ratio-pressure, sigma_T = gamma z - 6 s_u:
    # z = 15 m, s_u = 20 kPa -> 300 - 120 = 180 kPa (the caption prints only the s_u = 50 kPa point)
    r = core.call("face_stability_ratio", {"gamma_kn_m3": 20, "z_axis_m": 15, "su_kpa": 20})
    assert r["sigma_t_required_kpa"] == pytest.approx(180)
    assert not r["stable"]
    # with that pressure applied N is back to 6 (eq. in sec:face-stability-analysis)
    r = core.call("face_stability_ratio", {"gamma_kn_m3": 20, "z_axis_m": 15, "su_kpa": 20, "sigma_t_kpa": 180})
    assert r["stability_ratio"] == pytest.approx(6.0)


@pytest.mark.parametrize("cd,c,p", [
    # figure data, figures/ch13/wedge-silo.csv (f5.py wedge_silo, K 0.8/0.4), plotted in fig:wedge-silo (square
    # face 10 m, gamma 20 kN/m3, phi' 30 deg); not printed in the book: parity with the figure, not a book value
    (0.0, 0, 25.07), (0.5, 0, 36.40), (1.0, 0, 39.33), (2.0, 0, 40.35), (4.0, 0, 40.43),
    (2.0, 2, 36.05), (2.0, 5, 29.61), (2.0, 10, 18.89),
])
def test_wedge_silo_figure(cd, c, p):
    r = core.call("face_stability_wedge_silo", {**SAND, "cover_m": cd * 10, "c_kpa": c})
    assert r["sigma_t_eff_kpa"] == pytest.approx(p, rel=0.005)


def test_wedge_silo_caption_statements():
    # fig:wedge-silo caption: constant once C/D exceeds about one, falls sharply with cohesion
    p1 = core.call("face_stability_wedge_silo", {**SAND, "cover_m": 10})["sigma_t_eff_kpa"]
    p4 = core.call("face_stability_wedge_silo", {**SAND, "cover_m": 40})["sigma_t_eff_kpa"]
    assert p4 / p1 - 1 < 0.03
    p_c5 = core.call("face_stability_wedge_silo", {**SAND, "cover_m": 20, "c_kpa": 5})["sigma_t_eff_kpa"]
    assert p_c5 < 0.75 * core.call("face_stability_wedge_silo", {**SAND, "cover_m": 20})["sigma_t_eff_kpa"]


def test_face_window_figure():
    # Ch 13, fig:face-pressure-window: 10 m face, water table at the surface, phi' 30, c' 0, gamma 20 kN/m3.
    # Derived from the caption: blow-out = total overburden = 20 x 10 = 200 kPa, pore pressure 9.81 x 10 = 98.1 kPa.
    r = core.call("face_stability_pressure_window", {**WINDOW, "cover_m": 10})
    assert r["blowout_kpa"] == pytest.approx(200)
    assert r["pore_pressure_kpa"] == pytest.approx(98.1)
    # figure data, figures/ch13/face-pressure-window.csv row C_m = 10: collapse 118.138 kPa (f5.py, K 0.8/0.4;
    # not printed in the book): parity with the figure only
    assert r["collapse_kpa"] == pytest.approx(118.138, abs=0.2)
    assert r["window_open"]


def test_face_window_closure():
    # fig:face-pressure-window caption (c13-ground-behaviour.tex line 398) prints "about 1.6 m". The figure's own
    # model crosses at 1.51 m: the plotted data are still closed at 1.5 m (30.12 > 30.0 kPa) and open at 1.6 m;
    # f5.py face_window reports the first open 0.1 m grid point. Book issue recorded; tested against the model.
    r = core.call("face_stability_pressure_window", {**WINDOW, "cover_m": 1.0})
    assert not r["window_open"]
    assert r["closure_cover_m"] == pytest.approx(1.51, abs=0.01)
    assert not core.call("face_stability_pressure_window", {**WINDOW, "cover_m": 1.5})["window_open"]
    assert core.call("face_stability_pressure_window", {**WINDOW, "cover_m": 1.6})["window_open"]


# --- refusals ---------------------------------------------------------------------------------------------------

def test_refusals():
    with pytest.raises(core.ToolError, match="competent horizon"):
        core.call("roof_bolt_suspension_load", {"gamma_kn_m3": 25, "thickness_m": 2.5, "spacing_m": 1.5,
                                                "bolt_length_m": 2.4})
    with pytest.raises(core.ToolError, match="stability ratio"):
        core.call("face_stability_wedge_silo", {**SAND, "phi_deg": 0, "cover_m": 10, "c_kpa": 30})
    with pytest.raises(core.ToolError, match="stability ratio"):
        core.call("face_stability_pressure_window", {**WINDOW, "phi_deg": 0, "cover_m": 10})
    with pytest.raises(core.ToolError, match="submerged unit weight"):
        core.call("face_stability_pressure_window", {**WINDOW, "gamma_sat_kn_m3": 9.9, "gamma_w_kn_m3": 10,
                                                     "cover_m": 10})
    with pytest.raises(core.ToolError, match="blow-out"):
        core.call("face_stability_ratio", {"gamma_kn_m3": 20, "z_axis_m": 15, "su_kpa": 50, "sigma_t_kpa": 400})
    with pytest.raises(core.ToolError, match="intact material"):
        core.call("behaviour_class", {"strength_to_stress": "low"})
    with pytest.raises(core.ToolError, match="l_b/B"):
        core.call("behaviour_class", {"strength_to_stress": "high"})
    with pytest.raises(core.ToolError, match="both"):
        core.call("behaviour_class", {"strength_to_stress": "high", "block_size_m": 1})
    with pytest.raises(core.ToolError, match="thicknesses"):
        core.call("roof_beam_building_stiffness", {"n_beds": 3, "thicknesses_m": [0.2, 0.4]})
