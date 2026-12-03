"""Chapter 25 tools of the book agent (ground improvement and pre-support) against the book's printed values.

Each golden value cites where the book prints it. The chapter prints few numbers: the groutability limits 24 and 11
(fig:groutability), the freeze ring of fig:r3d-freeze-wall (16 pipes on a 3 m ring, five upstream columns of 0.32 to
0.48 m that leave the wall open; its lower bound of 0.45 m for the merged columns disagrees with the render data, 0.70 m,
and is not used here), the umbrella arch of fig:r3d-umbrella-arch
(15 m pipes at 7 per cent overlapping by 4 m), the seepage limit of roughly 1 m/day, and Table
tab:technique-selection. Values the book does not print are derived by hand from those numbers and say so.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

RING = dict(n_pipes=16, ring_radius_m=3.0)
# chord spacing of 16 pipes on a 3 m ring, derived from the fig:r3d-freeze-wall caption: 2 x 3 x sin(pi/16)
SPACING = 2 * 3.0 * math.sin(math.pi / 16)


# --- groutability -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("d15,d85,n,outcome", [
    # Ch 25, fig:groutability caption: N = D15/D85; reliable for N > 24, not achievable for N < 11
    (0.30, 0.010, 30.0, "reliable"),
    (0.15, 0.008, 18.75, "uncertain"),
    (0.10, 0.010, 10.0, "not_achievable"),
    (0.24, 0.010, 24.0, "uncertain"),     # the limit itself: reliable only above about 24
])
def test_groutability_classes(d15, d85, n, outcome):
    r = core.call("grout_groutability", {"d15_soil_mm": d15, "d85_grout_mm": d85})
    assert r["n_ratio"] == pytest.approx(n, rel=1e-9)
    assert r["outcome"] == outcome


def test_groutability_limits_on_grout_size():
    # Ch 25, fig:groutability: the solid line D85 = D15/24 and the dashed line D85 = D15/11 (D15 = 0.24 mm)
    r = core.call("grout_groutability", {"d15_soil_mm": 0.24, "d85_grout_mm": 0.01})
    assert r["d85_max_reliable_mm"] == pytest.approx(0.010, rel=1e-9)
    assert r["d85_max_possible_mm"] == pytest.approx(0.24 / 11, rel=1e-9)


# --- freeze wall ----------------------------------------------------------------------------------------------

def test_freeze_columns_not_yet_closed():
    # f9.freeze_wall, 'Columns' panel of fig:freeze-wall (radius 0.45 m drawn, not printed): 16 pipes on a 3 m ring
    # (fig:r3d-freeze-wall caption). Derived from the closure condition 2r >= 2 R sin(pi/n): 0.90 m < 1.17 m, open.
    r = core.call("freeze_wall_closure", {**RING, "column_radius_m": 0.45})
    assert r["pipe_spacing_m"] == pytest.approx(1.17, abs=0.005)    # derived: chord 2 R sin(pi/n)
    assert r["closed"] is False and r["n_open_gaps"] == 16
    assert r["min_thickness_m"] == 0.0


def test_freeze_closed_wall():
    # Ch 25, fig:r3d-freeze-wall caption: the columns merge into a closed wall, upper bound 1.05 m printed; 1.05 m
    # is also the 'Closed wall' panel of f9.freeze_wall and r_closed of the render
    r = core.call("freeze_wall_closure", {**RING, "column_radius_m": 1.05})
    assert r["closed"] is True and r["n_open_gaps"] == 0
    # derived from the same geometry (the book prints no thickness): 2 sqrt(1.05^2 - (s/2)^2) = 1.744 m
    assert r["min_thickness_m"] == pytest.approx(2 * math.sqrt(1.05 ** 2 - SPACING ** 2 / 4), rel=1e-9)
    assert r["min_thickness_m"] == pytest.approx(1.744, abs=0.001)
    assert r["overlap_m"] == pytest.approx(2.1 - SPACING, rel=1e-9)


def test_freeze_seepage_gap():
    # Ch 25, fig:r3d-freeze-wall caption: seepage holds the five upstream columns at 0.32 to 0.48 m, leaving the
    # wall open between them (four gaps); the other columns, 0.70 to 1.05 m (f9.freeze_wall seepage law and the
    # render scene_freeze_wall), stay joined: 0.70 + 0.48 = 1.18 m >= 1.17 m spacing
    radii = [1.05] * 5 + [0.70, 0.48, 0.35, 0.32, 0.35, 0.48, 0.70] + [1.05] * 4
    r = core.call("freeze_wall_closure", {**RING, "column_radii_m": radii})
    assert r["closed"] is False
    assert r["n_open_gaps"] == 4
    assert r["open_gaps_after_pipe"] == [7, 8, 9, 10]


def test_freeze_nested_columns_take_larger_diameter():
    # plain geometry, not printed: a 0.5 m column inside a 1.0 m column (|1.0 - 0.5| >= spacing 2 x 0.2 sin 60 deg
    # = 0.346 m) adds nothing; the section there is the larger column's diameter, 2.0 m, not the smaller one's
    # 1.0 m, so the thinnest section is the junction of the two 1.0 m columns, 2 sqrt(1 - 0.173^2) = 1.970 m
    r = core.call("freeze_wall_closure", {"n_pipes": 3, "ring_radius_m": 0.2, "column_radii_m": [1.0, 0.5, 1.0]})
    assert r["closed"] is True
    assert r["min_thickness_m"] == pytest.approx(2 * math.sqrt(1.0 - 0.346 ** 2 / 4), abs=0.002)


# --- jet grout row ----------------------------------------------------------------------------------------------

def test_jet_grout_row_hand_geometry():
    # Ch 25 prints no jet grout geometry and no overlap equation (sec:grouting-methods says only that the diameter
    # is predicted, not controlled). Hand calculation by plain circle geometry, independent of the tool:
    # D = 1.2 m, s = 0.9 m: overlap 1.2 - 0.9 = 0.30 m; junction 2 sqrt(0.6^2 - 0.45^2) = 2 sqrt(0.1575) = 0.794 m
    r = core.call("jet_grout_column_row", {"column_diameter_m": 1.2, "spacing_m": 0.9})
    assert r["closed"] is True
    assert r["overlap_m"] == pytest.approx(0.30, abs=1e-9)
    assert r["effective_thickness_m"] == pytest.approx(0.794, abs=0.001)
    # D = 1.2 m, s = 1.3 m: columns do not touch (1.2 < 1.3), gap 0.10 m
    r = core.call("jet_grout_column_row", {"column_diameter_m": 1.2, "spacing_m": 1.3})
    assert r["closed"] is False and r["overlap_m"] == pytest.approx(-0.10, abs=1e-9)
    # hand: a 0.8 m junction from 1.2 m columns needs s <= 2 sqrt(0.36 - 0.16) = 2 sqrt(0.20) = 0.894 m
    r = core.call("jet_grout_column_row", {"column_diameter_m": 1.2, "spacing_m": 0.9, "required_thickness_m": 0.8})
    assert r["max_spacing_m"] == pytest.approx(0.894, abs=0.001)
    assert r["meets_requirement"] is False


# --- umbrella arch ----------------------------------------------------------------------------------------------

def test_umbrella_arch_caption():
    # Ch 25, fig:r3d-umbrella-arch caption: 15 m pipes inclined outward at 7 per cent, stages overlapping by 4 m.
    # Derived: advance 15 cos(atan 0.07) - 4 = 15/sqrt(1.0049) - 4 = 10.96 m per stage (f9.presupport and the render
    # place the stages 11 m apart); rise 0.07 x 15/sqrt(1 + 0.07^2) = 1.047 m
    r = core.call("umbrella_arch_stages", {"pipe_length_m": 15, "overlap_m": 4, "incline_pct": 7,
                                           "reach_length_m": 60, "round_length_m": 1.0})
    assert r["advance_per_stage_m"] == pytest.approx(10.963, abs=0.001)
    assert r["rise_at_end_m"] == pytest.approx(1.047, abs=0.001)
    # stage count and rounds per stage are derived rules, not printed ("overlapping stages, each extending several
    # rounds"): ceil(60 / 10.96) = 6 and floor(10.96 / 1.0) = 10
    assert r["n_stages"] == 6
    assert r["rounds_per_stage"] == 10


# --- compensation grouting --------------------------------------------------------------------------------------

def test_compensation_volume():
    # Ch 17, sec:gaussian-trough equation and sec:worked-examples: V_s = 0.01 x pi 6^2/4 = 0.283 m2 for D = 6 m,
    # V_L = 1 per cent; x 30 m = 8.48 m3 derived (Ch 25 prints no volume). The grout volume with an efficiency of
    # 0.5 is a planning value: the book prints no injection efficiency.
    r = core.call("grout_compensation_volume", {"tunnel_diameter_m": 6, "volume_loss_pct": 1, "length_m": 30})
    assert r["vs_m3_per_m"] == pytest.approx(0.283, abs=0.0005)
    assert r["volume_to_replace_m3"] == pytest.approx(30 * 0.2827, abs=0.01)
    assert "grout_volume_m3" not in r
    r = core.call("grout_compensation_volume", {"tunnel_diameter_m": 6, "volume_loss_pct": 1, "length_m": 30,
                                                "injection_efficiency": 0.5, "crown_depth_m": 17,
                                                "foundation_depth_m": 3})
    assert r["grout_volume_m3"] == pytest.approx(2 * 30 * 0.2827, abs=0.02)
    assert r["access_zone_m"] == pytest.approx(14.0)


# --- technique selection ----------------------------------------------------------------------------------------

def test_screen_clay_cut_off():
    # Ch 25, Table tab:technique-selection: clays cannot be permeated; jet grouting is largely independent of
    # grading; freezing works in any saturated ground; soil mixing suits soft soils
    r = core.call("improvement_technique_screen", {"objective": "permeability", "ground": "clay", "saturated": True})
    assert "permeation_grouting" not in r["suited"]
    assert r["excluded"]["permeation_grouting"] == "clays cannot be permeated"
    assert {"jet_grouting", "ground_freezing", "deep_soil_mixing"} <= set(r["suited"])
    # Table tab:technique-selection: dewatering of low-permeability soils by ejectors (sec:dewatering-verification:
    # small yields)
    assert "dewatering" in r["suited"] and any("ejectors" in n for n in r["notes"])
    # Table tab:technique-selection, umbrella arch and spiles row: spiles in ravelling ground
    r = core.call("improvement_technique_screen", {"objective": "strength", "ground": "gravel", "saturated": False})
    assert "spiles" in r["limits"]["umbrella_arch"]


def test_screen_compensation_saturated_silt():
    # Ch 25, Table tab:technique-selection: compaction grouting is unreliable in saturated fine-grained soils, so
    # compensation grouting is the only technique left to protect the structure
    r = core.call("improvement_technique_screen", {"objective": "compensate_movement", "ground": "silt",
                                                   "saturated": True})
    assert r["suited"] == ["compensation_grouting"]
    assert "compaction_grouting" in r["excluded"]


def test_screen_grout_and_limits():
    # Ch 25, sec:objectives-selection: cement in gravels and coarse sands, microfine cement in finer sands;
    # freezing limited by seepage above roughly 1 m/day; dewatering by the drawdown the surroundings tolerate
    r = core.call("improvement_technique_screen", {"objective": "permeability", "ground": "fine_sand",
                                                   "saturated": True, "seepage_m_d": 2.0,
                                                   "drawdown_acceptable": False})
    assert r["grout"] == "microfine cement"
    assert "ground_freezing" in r["excluded"] and "dewatering" in r["excluded"]
    assert "permeation_grouting" in r["suited"]
    r = core.call("improvement_technique_screen", {"objective": "permeability", "ground": "fine_sand",
                                                   "saturated": True, "seepage_m_d": 0.2})
    assert "ground_freezing" in r["suited"]


# --- refusals ------------------------------------------------------------------------------------------------------

def test_refusals():
    with pytest.raises(core.ToolError, match="clays cannot be permeated"):
        core.call("grout_groutability", {"d15_soil_mm": 0.001, "d85_grout_mm": 0.005})
    # sec:freezing-mixing: above roughly 1 m/day freezing is difficult; the refusal is of the uniform-radius check,
    # not of freezing
    with pytest.raises(core.ToolError, match="uniform design radius"):
        core.call("freeze_wall_closure", {**RING, "column_radius_m": 1.05, "seepage_m_d": 2.5})
    with pytest.raises(core.ToolError, match="either"):
        core.call("freeze_wall_closure", {**RING})
    with pytest.raises(core.ToolError, match="16 pipes"):
        core.call("freeze_wall_closure", {**RING, "column_radii_m": [1.0] * 15})
    with pytest.raises(core.ToolError, match="more rows"):
        core.call("jet_grout_column_row", {"column_diameter_m": 1.2, "spacing_m": 0.9, "required_thickness_m": 1.5})
    with pytest.raises(core.ToolError, match="cannot advance"):
        core.call("umbrella_arch_stages", {"pipe_length_m": 12, "overlap_m": 12, "incline_pct": 7})
    with pytest.raises(core.ToolError, match="no ground between"):
        core.call("grout_compensation_volume", {"tunnel_diameter_m": 6, "volume_loss_pct": 1, "length_m": 30,
                                                "crown_depth_m": 9, "foundation_depth_m": 11})
    with pytest.raises(core.ToolError, match="water table"):
        core.call("improvement_technique_screen", {"objective": "strength", "ground": "gravel", "saturated": False,
                                                   "seepage_m_d": 0.5})
    with pytest.raises(core.ToolError, match="d85_grout_mm"):
        core.call("grout_groutability", {"d15_soil_mm": 0.3, "d85_grout_mm": 0})
