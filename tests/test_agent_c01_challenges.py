"""Chapter 1 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402


# ---------------------------------------------------------------------------
# sampling_core_fraction
# ---------------------------------------------------------------------------

def test_sampling_fraction_printed_case():
    # Ch 1, sec:uncertainty-challenge and fig:chal-sampling-fraction caption: a 10 m tunnel cored with 100 mm
    # holes every 100 m yields one part in 10^5
    r = core.call("sampling_core_fraction", {"core_diameter_mm": 100, "tunnel_diameter_m": 10, "spacing_m": 100})
    assert r["fraction"] == pytest.approx(1e-5, rel=1e-9)
    assert r["one_part_in"] == pytest.approx(1e5, rel=1e-9)


@pytest.mark.parametrize("dia,s", [(6.0, 100.0), (14.0, 50.0)])
def test_sampling_fraction_other_curves(dia, s):
    # derived from the equation f = d^2/(D s) printed in the fig:chal-sampling-fraction caption (curves D = 6, 14 m)
    r = core.call("sampling_core_fraction", {"core_diameter_mm": 100, "tunnel_diameter_m": dia, "spacing_m": s})
    assert r["fraction"] == pytest.approx(0.1 ** 2 / (dia * s), rel=1e-9)
    # the volumes behind it: core (pi d^2/4) D per hole against tunnel (pi D^2/4) s
    assert r["core_volume_per_hole_m3"] / r["tunnel_volume_per_spacing_m3"] == pytest.approx(r["fraction"])


def test_sampling_refusals():
    with pytest.raises(core.ToolError, match="not smaller than the tunnel diameter"):
        core.call("sampling_core_fraction", {"core_diameter_mm": 12000, "tunnel_diameter_m": 10, "spacing_m": 100})
    with pytest.raises(core.ToolError, match="overlap"):
        core.call("sampling_core_fraction", {"core_diameter_mm": 100, "tunnel_diameter_m": 10, "spacing_m": 0.05})
    with pytest.raises(core.ToolError, match="spacing_m"):
        core.call("sampling_core_fraction", {"core_diameter_mm": 100, "tunnel_diameter_m": 10})


# ---------------------------------------------------------------------------
# challenge_metro_unit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("depth,unit,sci,mi,ei,nu,gsi", [
    # Ch 1, Table tab:shallow-metro-units, one row per unit
    (35.0, 1, 19, 13, 6.0, 0.20, 55),
    (20.0, 2, 61, 3, 3.5, 0.20, 45),
    (10.0, 3, 21, 3, 1.5, 0.25, 35),
    (2.0, 4, 1, None, 0.4, 0.30, None),
])
def test_metro_unit_table(depth, unit, sci, mi, ei, nu, gsi):
    r = core.call("challenge_metro_unit", {"depth_m": depth})
    assert r["unit"] == unit
    assert (r["sigma_ci_mpa"], r["ei_gpa"], r["nu"]) == pytest.approx((sci, ei, nu))
    assert r["mi"] == mi and r["gsi"] == gsi
    assert r["hoek_brown_applies"] is (gsi is not None)
    assert core.call("challenge_metro_unit", {"unit": unit})["sigma_ci_mpa"] == sci


def test_metro_unit_boundary_and_weathering_caution():
    # tool convention, not a book statement: tab:shallow-metro-units prints 5--15 (Unit 3) and 15--30 (Unit 2), so
    # 15 m sits in both ranges and the book is silent; the tool gives a boundary depth to the deeper unit
    r = core.call("challenge_metro_unit", {"depth_m": 15})
    assert r["unit"] == 2 and any("boundary" in n for n in r["notes"])
    # Ch 1, "A caution on reading the table": Unit 2 (more weathered) out-tests Unit 1 as intact rock
    assert core.call("challenge_metro_unit", {"unit": 2})["sigma_ci_mpa"] > \
        core.call("challenge_metro_unit", {"unit": 1})["sigma_ci_mpa"]


def test_metro_unit_below_described_sequence():
    # Ch 1, tab:shallow-metro-units gives Unit 1 as "Below 30" and fig:chal-metro-units plots it to 40 m: a depth
    # far below is answered with Unit 1 but carries a note
    r = core.call("challenge_metro_unit", {"depth_m": 500})
    assert r["unit"] == 1 and any("not characterised" in n for n in r["notes"])
    assert not core.call("challenge_metro_unit", {"depth_m": 35})["notes"]


def test_metro_unit_refusals():
    with pytest.raises(core.ToolError, match="unit number"):
        core.call("challenge_metro_unit", {})
    with pytest.raises(core.ToolError, match="self-contradictory"):
        core.call("challenge_metro_unit", {"unit": 1, "depth_m": 10})
    with pytest.raises(core.ToolError):
        core.call("challenge_metro_unit", {"unit": 5})


# ---------------------------------------------------------------------------
# challenge_metro_rock_mass
# ---------------------------------------------------------------------------

def test_rock_mass_strength_caption():
    # Ch 1, fig:chal-metro-units caption: Unit 2 out-tests Unit 1 as a rock mass, 2.7 against 1.5 MPa (D = 0)
    r2 = core.call("challenge_metro_rock_mass", {"unit": 2})
    r1 = core.call("challenge_metro_rock_mass", {"unit": 1})
    assert r2["sigma_cm_mpa"] == pytest.approx(2.7, abs=0.05)
    assert r1["sigma_cm_mpa"] == pytest.approx(1.5, abs=0.05)
    # same caption: "though not in stiffness"
    assert r2["em_gpa"] < r1["em_gpa"]


def test_rock_mass_by_hand():
    # derived from the equations of Ch 12, sec:the-generalised-hoek-brown-criterion (s, a),
    # sec:rock-mass-strength-and-deformability (sigma_cm = sigma_ci s^a, Hoek-Diederichs E_m), Unit 3 and Unit 1
    s = math.exp((35 - 100) / 9)
    a = 0.5 + (math.exp(-35 / 15) - math.exp(-20 / 3)) / 6
    r3 = core.call("challenge_metro_rock_mass", {"depth_m": 10})
    assert r3["unit"] == 3
    assert r3["sigma_cm_mpa"] == pytest.approx(21 * s ** a, rel=1e-9)
    assert r3["sigma_cm_mpa"] == pytest.approx(0.506, abs=0.001)
    r1 = core.call("challenge_metro_rock_mass", {"unit": 1})
    assert r1["em_gpa"] == pytest.approx(6.0 * (0.02 + 1 / (1 + math.exp((60 - 55) / 11))), rel=1e-9)
    assert r1["em_gpa"] == pytest.approx(2.45, abs=0.005)


def test_rock_mass_refuses_soil_like_unit():
    # Ch 1, tab:shallow-metro-units caption: Hoek-Brown does not apply to the soil-like Unit 4
    with pytest.raises(core.ToolError, match="Hoek-Brown criterion does not apply"):
        core.call("challenge_metro_rock_mass", {"depth_m": 3})
    with pytest.raises(core.ToolError, match="soil-like"):
        core.call("challenge_metro_rock_mass", {"unit": 4})


# ---------------------------------------------------------------------------
# challenge_metro_face_units
# ---------------------------------------------------------------------------

def test_face_units_figure_case():
    # Ch 1, fig:chal-shallow-setting caption: 6.3 m tunnel, axis at 20 m, in the units of tab:shallow-metro-units;
    # crown 16.85 m and invert 23.15 m both lie in Unit 2 (15 to 30 m), derived from the table's depth ranges
    r = core.call("challenge_metro_face_units", {"axis_depth_m": 20, "diameter_m": 6.3})
    assert r["crown_depth_m"] == pytest.approx(16.85)
    assert r["invert_depth_m"] == pytest.approx(23.15)
    assert r["units"] == [2] and r["mixed_face"] is False and r["multiple_units"] is False


def test_face_units_two_rock_units_not_mixed():
    # derived from tab:shallow-metro-units depth ranges: 9 m cover over a 6.3 m tunnel puts the crown in Unit 3
    # (5 to 15 m) and the invert at 15.3 m in Unit 2. Both are rock, so this is not the mixed face of Ch 1
    # (sec:case-shallow l.220-221: "crosses from rock into soil-like material")
    r = core.call("challenge_metro_face_units", {"axis_depth_m": 9 + 3.15, "diameter_m": 6.3})
    assert (r["crown_unit"], r["invert_unit"]) == (3, 2)
    assert r["multiple_units"] is True and r["mixed_face"] is False


def test_face_units_mixed_rock_soil():
    # Ch 1, sec:case-shallow: mixed face from rock into soil-like material; crown at 2.85 m in Unit 4 (0 to 5 m),
    # invert at 9.15 m in Unit 3 (5 to 15 m), from the table's depth ranges
    r = core.call("challenge_metro_face_units", {"axis_depth_m": 6, "diameter_m": 6.3})
    assert r["units"] == [4, 3] and r["soil_like_in_face"] is True and r["mixed_face"] is True


def test_face_units_cover_converted_to_axis_depth():
    # derived from tab:shallow-metro-units depth ranges: 15 m cover over a 6.3 m tunnel (axis 18.15 m) puts the
    # crown on the 15 m boundary (deeper unit by the tool convention) and the invert at 21.3 m: Unit 2 only.
    # 18.15 - 3.15 is 14.999999999999998 in floating point; the tool must not report Unit 3
    r = core.call("challenge_metro_face_units", {"axis_depth_m": 18.15, "diameter_m": 6.3})
    assert r["crown_depth_m"] == pytest.approx(15.0)
    assert r["units"] == [2] and r["multiple_units"] is False


def test_face_units_refusal():
    with pytest.raises(core.ToolError, match="break the ground surface"):
        core.call("challenge_metro_face_units", {"axis_depth_m": 3, "diameter_m": 10})


# ---------------------------------------------------------------------------
# challenge_shallow_trough
# ---------------------------------------------------------------------------

def test_shallow_trough_printed_case():
    # Ch 1, fig:chal-shallow-setting caption: 6.3 m tunnel, axis at 20 m, 1 % volume loss, K = 0.5, trough 12 mm
    # deep; fig:r3d-shallow-block caption: i = 10 m and S_max = 12.4 mm
    r = core.call("challenge_shallow_trough", {"axis_depth_m": 20, "diameter_m": 6.3, "k": 0.5, "vl_pct": 1})
    assert r["i_m"] == pytest.approx(10.0, abs=0.05)
    assert r["s_max_mm"] == pytest.approx(12.4, abs=0.05)
    assert r["cover_m"] == pytest.approx(16.85)


def test_shallow_trough_refusal_and_fraction_note():
    with pytest.raises(core.ToolError, match="not buried"):
        core.call("challenge_shallow_trough", {"axis_depth_m": 3, "diameter_m": 6.3, "k": 0.5, "vl_pct": 1})
    r = core.call("challenge_shallow_trough", {"axis_depth_m": 20, "diameter_m": 6.3, "k": 0.5, "vl_pct": 0.01})
    assert any("fraction" in n for n in r["notes"])


# ---------------------------------------------------------------------------
# challenge_setting_profile
# ---------------------------------------------------------------------------

def test_setting_profile_table():
    # Ch 1, Table tab:shallow-deep, row "Governing concern"
    s = core.call("challenge_setting_profile", {"setting": "shallow_urban"})
    assert s["governing_concern_text"] == "ground movement and serviceability"
    assert s["governing_concern"] == "ground_movement_serviceability"
    d = core.call("challenge_setting_profile", {"setting": "deep_civil"})
    assert d["governing_concern_text"] == "stability, support capacity, constructability"
    assert d["stress_regime"].startswith("high")
    # Ch 1, sec:deep-setting: in deep mining large-scale subsidence remains a surface constraint
    m = core.call("challenge_setting_profile", {"setting": "deep_mining"})
    assert any("subsidence" in n for n in m["notes"])
    # Ch 1, sec:case-deep: an argument for investigation expenditure rather than design conservatism
    assert "investigation expenditure" in d["investigation_emphasis"]


def test_setting_profile_refusal():
    with pytest.raises(core.ToolError, match="setting"):
        core.call("challenge_setting_profile", {"setting": "medium"})
