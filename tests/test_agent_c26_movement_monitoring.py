"""Chapter 26 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

# Ch 26, fig:r3d-settlement-trough caption: twin 6 m bores at z0 = 20 m, 15 m apart, K = 0.5, V_L 1.0 and 1.3 %
TWIN = [dict(offset_m=-7.5, z0_m=20, diameter_m=6, vl_pct=1.0, k=0.5),
        dict(offset_m=7.5, z0_m=20, diameter_m=6, vl_pct=1.3, k=0.5)]
# Ch 26, fig:deflection-ratio caption: one 6 m tunnel at 20 m depth, V_L = 1 %, K = 0.5
SINGLE = [dict(offset_m=0, z0_m=20, diameter_m=6, vl_pct=1.0, k=0.5)]


@pytest.mark.parametrize("name,y0,y1,smax,outcome", [
    # Ch 26, fig:r3d-settlement-trough labels and caption: A 0.6, B 17.0, C 19.8, D 3.8 mm; B and C need
    # assessment, A and D are screened out. Footprints (not printed) from figures/render/scenes.json.
    ("A", -50, -32, 0.6, "screened out"),
    ("B", -24, -6, 17.0, "assess further"),
    ("C", 2, 16, 19.8, "assess further"),
    ("D", 24, 44, 3.8, "screened out"),
])
def test_twin_trough_buildings(name, y0, y1, smax, outcome):
    r = core.call("building_greenfield_screen", {"bores": TWIN, "y_left_m": y0, "y_right_m": y1})
    assert r["max_settlement_mm"] == pytest.approx(smax, abs=0.05), name
    assert r["outcome"] == outcome


def test_single_trough_smax_and_tensile_strain():
    # App F sec:seq-settlement ("of order 11 mm") and Ch 28 sec:requirement-to-design (11.3 mm): D 6 m, z0 20 m, V_L 1 %, K 0.5 gives S_max 11.3 mm (i = 10 m)
    r = core.call("building_greenfield_screen", {"bores": SINGLE, "y_left_m": -1, "y_right_m": 30})
    assert r["smax_per_bore_mm"][0] == pytest.approx(11.3, abs=0.05)
    assert r["i_per_bore_m"][0] == pytest.approx(10.0)
    # Ch 26 sec:movement-field: peak tensile strain 2 e^-3/2 S_max/z0 ~ 0.45 S_max/z0 at y = sqrt(3) i
    # (derived from the printed equation in sec:movement-field with the printed S_max 11.3 mm of App F / Ch 28
    # l.152: 0.4463 x 11.3 mm / 20 m = 2.52e-4 = 0.0252 %)
    assert r["max_tensile_strain_pct"] == pytest.approx(0.0252, abs=0.0001)
    assert 2 * math.exp(-1.5) == pytest.approx(0.45, abs=0.005)   # the printed approximation


def test_deflection_ratio_figure():
    # Ch 26, fig:deflection-ratio caption: Delta_sag 2.9 mm over 16 m, Delta_hog 1.1 mm over 14 m,
    # ratios 1.8e-4 and 0.8e-4 (30 m building from y = -6 m to 24 m, split at y = i = 10 m)
    r = core.call("building_deflection_ratio", {"bores": SINGLE, "y_left_m": -6, "y_right_m": 24})
    assert r["inflection_points_m"] == pytest.approx([10.0], abs=1e-6)
    assert r["sag_length_m"] == pytest.approx(16.0, abs=1e-6)
    assert r["hog_length_m"] == pytest.approx(14.0, abs=1e-6)
    assert r["max_sag_delta_mm"] == pytest.approx(2.9, abs=0.05)
    assert r["max_hog_delta_mm"] == pytest.approx(1.1, abs=0.05)
    assert r["sag_deflection_ratio"] == pytest.approx(1.8e-4, abs=0.05e-4)
    assert r["hog_deflection_ratio"] == pytest.approx(0.8e-4, abs=0.05e-4)
    # Ch 26 sec:movement-field: eps_h is compressive within the points of inflection and reaches its tensile peak
    # 2e^{-3/2} S_max/z0 at y = sqrt(3) i = 17.3 m, inside the hogging part (derived from the printed equation with
    # S_max 11.3 mm: 0.0252 %)
    assert r["sag_max_tensile_eps_h_pct"] == pytest.approx(0.0, abs=1e-6)
    assert r["hog_max_tensile_eps_h_pct"] == pytest.approx(0.0252, abs=0.0001)


@pytest.mark.parametrize("eps_h_1e3,dl_1e3,category", [
    # Ch 26, fig:damage-interaction (hogging, L/H = 1, E/G = 2.6): points where the printed figure names the zone
    (0.15, 0.2, "negligible"),
    (0.3, 0.45, "very slight"),
    (0.07, 1.05, "slight"),
    (0.5, 2.15, "moderate"),
    (2.35, 2.9, "severe to very severe"),
    # either side of the plotted 0.15 % boundary at eps_h = 1.0e-3, Delta/L = 0.6917e-3
    # (figures/ch26/damage-interaction.csv, the figure's plotted data)
    (1.0, 0.68, "slight"),
    (1.0, 0.70, "moderate"),
    # either side of the 0.05 % boundary at eps_h = 0, Delta/L = 0.5321e-3 (same CSV)
    (0.0, 0.52, "negligible"),
    (0.0, 0.545, "very slight"),
])
def test_damage_interaction_chart(eps_h_1e3, dl_1e3, category):
    r = core.call("damage_category_strain", {"deflection_ratio": dl_1e3 * 1e-3, "eps_h_pct": eps_h_1e3 / 10,
                                             "mode": "hogging", "l_over_h": 1.0})
    assert r["category"] == category


def test_damage_horizontal_strain_shifts_category():
    # Ch 26 sec:damage-assessment: horizontal strain shifts many buildings up a category. Hogging, L/H = 1,
    # E/G = 2.6, Delta/L = 1.0e-3: with eps_h = 0 the point lies between the plotted 0.075 % and 0.15 % boundaries
    # (0.798e-3 and 1.596e-3 at eps_h = 0), with eps_h = 1.0e-3 above the 0.15 % boundary (0.692e-3)
    # (figures/ch26/damage-interaction.csv; derived from the printed deep-beam relations: 0.094 % and 0.172 %)
    r0 = core.call("damage_category_strain", {"deflection_ratio": 1.0e-3, "mode": "hogging", "l_over_h": 1})
    r1 = core.call("damage_category_strain", {"deflection_ratio": 1.0e-3, "eps_h_pct": 0.1, "mode": "hogging",
                                              "l_over_h": 1})
    assert r0["category"] == "slight" and r0["max_tensile_strain_pct"] == pytest.approx(0.094, abs=0.001)
    assert r1["category"] == "moderate" and r1["max_tensile_strain_pct"] == pytest.approx(0.172, abs=0.001)
    # an explicit Poisson's ratio of 0.3 at E/G = 2.6 is the isotropic case
    r2 = core.call("damage_category_strain", {"deflection_ratio": 1.0e-3, "eps_h_pct": 0.1, "mode": "hogging",
                                              "l_over_h": 1, "poisson_ratio": 0.3})
    assert r2["max_tensile_strain_pct"] == pytest.approx(r1["max_tensile_strain_pct"], rel=1e-9)


def test_damage_thresholds_appendix():
    # App E sec:settlement-parameters-and-conversions: slight 0.075-0.15 %, moderate 0.15-0.3 %
    r = core.call("damage_category_strain", {"deflection_ratio": 0, "eps_h_pct": 0.1, "mode": "hogging",
                                             "l_over_h": 1})
    assert r["max_tensile_strain_pct"] == pytest.approx(0.1)
    assert (r["category"], r["category_lower_pct"], r["category_upper_pct"]) == ("slight", 0.075, 0.15)
    r = core.call("damage_category_strain", {"deflection_ratio": 0, "eps_h_pct": 0.2, "mode": "sagging",
                                             "l_over_h": 2})
    assert (r["category"], r["category_lower_pct"], r["category_upper_pct"]) == ("moderate", 0.15, 0.3)


def test_subsurface_trough():
    # Ch 26 sec:movement-field: i = 0.175 z0 + 0.325 (z0 - z) recovers i = 0.5 z0 at the surface
    r = core.call("subsurface_trough_width", {"z0_m": 20, "z_m": 0, "diameter_m": 6, "vl_pct": 1, "ground": "clay"})
    assert r["i_m"] == pytest.approx(10.0)
    # Ch 26 fig:subsurface-trough caption: at 14 m depth about half as wide and nearly twice as deep
    # (derived from the printed i = 0.175 z0 + 0.325 (z0 - z) and S_max = V_s/(i sqrt(2 pi)) at constant volume:
    # i = 5.45 m against 10 m, width ratio 0.545 ("about half"); S_max 20.70 mm against 11.28 mm, depth ratio
    # 10/5.45 = 1.835 ("nearly twice"))
    r = core.call("subsurface_trough_width", {"z0_m": 20, "z_m": 14, "diameter_m": 6, "vl_pct": 1, "ground": "clay"})
    assert r["i_m"] == pytest.approx(5.45, abs=1e-9)
    assert r["width_ratio"] == pytest.approx(0.545, rel=0.01)
    assert r["depth_ratio"] == pytest.approx(1.835, rel=0.01)
    assert r["s_max_mm"] == pytest.approx(20.70, abs=0.01)
    assert r["s_max_surface_mm"] == pytest.approx(11.3, abs=0.05)


def test_volume_loss_limit_ch28():
    # Ch 28 c28-delivery.tex l.152-155 and fig:settlement-volume-loss: S_max 11.3 mm per 1 %, the 20 mm limit
    # admits V_L <= 1.8 %, and the steepest slope there is 1.2e-3
    r = core.call("volume_loss_from_trough", {"s_max_mm": 20, "diameter_m": 6, "k": 0.5, "z0_m": 20})
    assert r["vl_pct"] == pytest.approx(1.8, abs=0.05)
    assert r["max_slope"] == pytest.approx(1.2e-3, abs=0.05e-3)
    assert r["s_max_per_1pct_mm"] == pytest.approx(11.3, abs=0.05)
    r = core.call("volume_loss_from_trough", {"s_max_mm": 11.3, "diameter_m": 6, "i_m": 10})
    assert r["vl_pct"] == pytest.approx(1.0, abs=0.01)


def test_void_migration():
    # Ch 26 sec:void-subsidence and fig:void-migration: a 3 m void arrests after about 10 m at B = 1.30, 20 m at 1.15
    assert core.call("subsidence_void_migration", {"void_height_m": 3, "bulking_factor": 1.30})[
        "migration_height_m"] == pytest.approx(10.0, abs=0.05)
    r = core.call("subsidence_void_migration", {"void_height_m": 3, "bulking_factor": 1.15, "cover_m": 15})
    assert r["migration_height_m"] == pytest.approx(20.0, abs=0.05)
    assert r["reaches_surface"] is True


def test_settlement_development():
    # Ch 26 fig:settlement-development caption: half the final value at the face, nearly all two trough widths behind
    assert core.call("building_settlement_development", {"x_behind_face_m": 0, "i_m": 10})["fraction"] == \
        pytest.approx(0.5)
    r = core.call("building_settlement_development", {"x_behind_face_m": 20, "i_m": 10, "s_final_mm": 11.3})
    assert r["fraction"] == pytest.approx(0.977, abs=0.001)   # derived: Phi(2), the cumulative normal form
    assert r["s_mm"] == pytest.approx(0.977 * 11.3, abs=0.02)
    # ahead of the face the section has settled little ("some settlement occurs ahead of the face");
    # derived: Phi(-2) = 0.023 two trough widths ahead
    assert core.call("building_settlement_development", {"x_behind_face_m": -20, "i_m": 10})["fraction"] == \
        pytest.approx(0.023, abs=0.001)


@pytest.mark.parametrize("reading,level", [(12.0, "green"), (14.0, "amber"), (17.0, "red"), (21.0, "beyond limit")])
def test_trigger_levels_figure(reading, level):
    # Ch 26 fig:trigger-levels: illustrative values plotted as bands in the figure, set in tools/figs/f9.py
    # trigger_levels (the CSV holds only the curves): prediction 11.3 mm, amber 13 mm, red 16 mm, limit 20 mm
    r = core.call("trigger_level_status", {"reading_mm": reading, "predicted_mm": 11.3, "amber_mm": 13,
                                           "red_mm": 16, "limit_mm": 20})
    assert r["level"] == level


def test_rate_trend_figure():
    # Ch 26 fig:trigger-levels, right panel (figures/ch26/trigger-levels.csv rows at t ~ 0, 10, 20, 30, 40, 50 d):
    # the decelerating record approaches 25 mm, the steady one grows at 0.2 mm/day
    t = [0, 10.0334, 20.0669, 30.1003, 40.1338, 50.1672]
    dec = [0, 15.8337, 21.6392, 23.7677, 24.5482, 24.8343]
    std = [0, 2.00669, 4.01338, 6.02007, 8.02676, 10.0334]
    assert core.call("trigger_rate_trend", {"times_d": t, "readings_mm": dec})["trend"] == "decelerating"
    r = core.call("trigger_rate_trend", {"times_d": t, "readings_mm": std})
    assert r["trend"] == "steady"
    assert r["rate_last_mm_per_d"] == pytest.approx(0.2, abs=1e-3)
    assert r["interval_rates_mm_per_d"] == pytest.approx([0.2] * 5, abs=1e-3)


def test_refusals():
    with pytest.raises(core.ToolError, match="clays"):
        core.call("subsurface_trough_width", {"z0_m": 20, "z_m": 10, "diameter_m": 6, "vl_pct": 1,
                                              "ground": "granular"})
    with pytest.raises(core.ToolError, match="crown"):
        core.call("subsurface_trough_width", {"z0_m": 20, "z_m": 19, "diameter_m": 6, "vl_pct": 1, "ground": "clay"})
    with pytest.raises(core.ToolError, match="axis"):
        core.call("building_greenfield_screen", {"bores": [dict(SINGLE[0], z0_m=2.5)], "y_left_m": 0,
                                                 "y_right_m": 10})
    with pytest.raises(core.ToolError, match="zero length"):
        core.call("building_deflection_ratio", {"bores": SINGLE, "y_left_m": 5, "y_right_m": 5})
    with pytest.raises(core.ToolError, match="poisson_ratio"):
        core.call("damage_category_strain", {"deflection_ratio": 1e-4, "mode": "hogging", "l_over_h": 1,
                                             "e_over_g": 4.0})
    # with Poisson's ratio given, any E/G is accepted (12.5 for framed buildings)
    assert "category" in core.call("damage_category_strain", {"deflection_ratio": 1e-4, "mode": "hogging",
                                                              "l_over_h": 1, "e_over_g": 12.5,
                                                              "poisson_ratio": 0.3})
    with pytest.raises(core.ToolError, match="give the trough width"):
        core.call("volume_loss_from_trough", {"s_max_mm": 20, "diameter_m": 6, "k": 0.5})
    with pytest.raises(core.ToolError, match="contradicts"):
        core.call("volume_loss_from_trough", {"s_max_mm": 20, "diameter_m": 6, "i_m": 14, "k": 0.5, "z0_m": 20})
    with pytest.raises(core.ToolError, match="bulk"):
        core.call("subsidence_void_migration", {"void_height_m": 3, "bulking_factor": 1.0})
    with pytest.raises(core.ToolError, match="prediction"):
        core.call("trigger_level_status", {"reading_mm": 5, "predicted_mm": 11.3, "amber_mm": 10, "red_mm": 16,
                                           "limit_mm": 20})
    with pytest.raises(core.ToolError, match="below red"):
        core.call("trigger_level_status", {"reading_mm": 5, "predicted_mm": 11.3, "amber_mm": 16, "red_mm": 13,
                                           "limit_mm": 20})
    with pytest.raises(core.ToolError, match="limit"):
        core.call("trigger_level_status", {"reading_mm": 5, "predicted_mm": 11.3, "amber_mm": 13, "red_mm": 22,
                                           "limit_mm": 20})
    with pytest.raises(core.ToolError, match="increase"):
        core.call("trigger_rate_trend", {"times_d": [0, 2, 1], "readings_mm": [0, 1, 2]})
    with pytest.raises(core.ToolError, match="vl_pct"):
        core.call("building_greenfield_screen", {"bores": [{"offset_m": 0, "z0_m": 20, "diameter_m": 6, "k": 0.5}],
                                                 "y_left_m": 0, "y_right_m": 10})
