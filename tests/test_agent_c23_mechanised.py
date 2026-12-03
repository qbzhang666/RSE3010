"""Chapter 23 tools of the book agent (mechanised tunnelling) against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

# fig:face-pressure-profile: 10 m face, crown 10 m deep, water table at the surface, 12 kN/m3 slurry. The ground
# unit weight 20 kN/m3, water 10 kN/m3 and K = 0.35 of the schematic are those of its script (tools/figs/f8.py,
# face_pressure); the caption prints the 175 kPa crown setting that stays inside the window.
FACE = dict(crown_depth_m=10, face_height_m=10, gamma_kn_m3=20, medium_gamma_kn_m3=12, gamma_w_kn_m3=10,
            water_table_depth_m=0, k_earth=0.35)
RING = dict(bore_diameter_m=6.2, extrados_diameter_m=6.0, ring_length_m=1.5)
HEAD = dict(diameter_m=6, rotation_rpm=8, torque_knm=2000, penetration_rate_m_h=3)


def test_face_pressure_gradient_and_crown_setting():
    r = core.call("face_pressure_profile", {**FACE, "target_kpa": 175, "target_level": "crown"})
    # Ch 23, sec:face-pressure-grouting: a 12 kN/m3 slurry differs by about 120 kPa between crown and invert of a
    # 10 m face
    assert r["crown_to_invert_kpa"] == pytest.approx(120, abs=1)
    # Ch 23, fig:face-pressure-profile caption: 175 kPa at the crown stays inside the window from crown to invert
    assert r["target_within"] is True
    assert r["window_open"] is True
    assert r["crown_min_kpa"] <= 175 <= r["crown_max_kpa"]
    # caption: blow-out bound = total overburden; at the 10 m deep crown 20 x 10 = 200 kPa (derived from the
    # caption's definition); water at the crown 10 x 10 = 100 kPa (derived, water table at the surface)
    assert r["blowout_crown_kpa"] == pytest.approx(200)
    assert r["water_crown_kpa"] == pytest.approx(100)
    assert r["water_axis_kpa"] == pytest.approx(150)
    # Ch 13, sec:face-support-pressure: with the effective part rising with depth the collapse margin is smallest
    # at the invert; the blow-out margin is smallest at the crown
    assert r["collapse_governs_at"] == "invert"
    assert r["blowout_governs_at"] == "crown"


def test_face_pressure_axis_reference():
    # The same 175 kPa crown setting stated at the axis: 175 + 12 x 5 = 235 kPa (derived from the gradient printed
    # in sec:face-pressure-grouting); the crown value printed in the caption is recovered
    r = core.call("face_pressure_profile", {**FACE, "target_kpa": 235, "target_level": "axis"})
    assert r["target_crown_kpa"] == pytest.approx(175)
    assert r["target_within"] is True


def test_face_pressure_window_closes_shallow():
    # Appendix F, sec:seq-face-pressure: in shallow ground the window may close. Derived, not printed: the caption's
    # bound definitions with the script's unprinted parameters (f8.py: ground 20, water 10 kN/m3, K 0.35); crown
    # 2 m deep, invert collapse 120 + 0.35 x 10 x 12 = 162 kPa needs 42 kPa at the crown, blow-out at the crown is
    # 20 x 2 = 40 kPa (with water 9.81 kN/m3 the window still closes: 40.5 against 40 kPa)
    r = core.call("face_pressure_profile", {**FACE, "crown_depth_m": 2})
    assert r["window_open"] is False
    assert r["crown_mid_kpa"] is None
    assert r["crown_min_kpa"] == pytest.approx(42)
    assert r["crown_max_kpa"] == pytest.approx(40)


def test_face_pressure_uniform_collapse():
    # Ch 13, sec:face-support-pressure: with a uniform effective part, a slurry denser than water gains on the pore
    # pressure with depth and the collapse margin is smallest at the crown (derived: sigma_eff 35 kPa)
    r = core.call("face_pressure_profile", {**{k: v for k, v in FACE.items() if k != "k_earth"},
                                            "sigma_eff_kpa": 35})
    assert r["collapse_governs_at"] == "crown"
    assert r["collapse_crown_kpa"] == pytest.approx(135)


def test_annulus_worked_example():
    # Ch 23, sec:face-pressure-grouting and fig:annulus-grout caption: 6.2 m bore, 6.0 m extrados, 1.5 m ring:
    # annulus 2.87 m3 per ring, excavated 45.3 m3; 0.5 m3 shortfall is a volume loss of 1.1 % and 17 % of the
    # annulus; fig:r3d-shield-tail caption: annulus 0.1 m wide
    r = core.call("annulus_grout_volume", {**RING, "shortfall_m3": 0.5})
    assert r["annulus_m3"] == pytest.approx(2.87, abs=0.005)
    assert r["excavated_m3"] == pytest.approx(45.3, abs=0.05)
    assert r["volume_loss_pct"] == pytest.approx(1.1, abs=0.05)
    assert r["shortfall_pct"] == pytest.approx(17, abs=0.5)
    assert r["annulus_width_m"] == pytest.approx(0.1, abs=1e-9)


def test_annulus_from_injected_volume():
    # Same ring, 2.37 m3 injected against the 2.87 m3 theoretical annulus: shortfall 0.5 m3, V_L 1.1 %
    # (Ch 23, sec:face-pressure-grouting)
    r = core.call("annulus_grout_volume", {**RING, "grout_injected_m3": 2.37})
    assert r["shortfall_m3"] == pytest.approx(0.5, abs=0.01)
    assert r["volume_loss_pct"] == pytest.approx(1.1, abs=0.05)
    # Behaviour, not a book value: the book measures the shortfall against the theoretical annulus but prints no
    # case of over-fill. The tool's convention clips a negative shortfall to zero and says so in a note.
    over = core.call("annulus_grout_volume", {**RING, "grout_injected_m3": 3.3})
    assert over["shortfall_m3"] == 0
    assert any("exceeds the theoretical annulus" in n for n in over["notes"])


@pytest.mark.parametrize("util,adv_h,adv_d", [
    # Ch 23, sec:performance-power and fig:advance-rate: 3.0 m/h at 35 % -> 1.05 m/h, about 25 m a day;
    # at 18 % -> 0.54 m/h, about 13 m a day
    (35, 1.05, 25),
    (18, 0.54, 13),
])
def test_advance_rate(util, adv_h, adv_d):
    r = core.call("tbm_advance_rate", {"penetration_rate_m_h": 3.0, "utilisation_pct": util})
    assert r["advance_m_h"] == pytest.approx(adv_h, abs=0.005)
    assert r["advance_m_d"] == pytest.approx(adv_d, abs=0.5)


def test_advance_duration():
    # derived from the printed 25 m a day (sec:performance-power): 2520 m at 25.2 m/day = 100 days
    r = core.call("tbm_advance_rate", {"penetration_rate_m_h": 3.0, "utilisation_pct": 35, "drive_length_m": 2520})
    assert r["duration_d"] == pytest.approx(100, abs=0.5)
    assert any("optimistic" in n for n in core.call("tbm_advance_rate", {"penetration_rate_m_h": 3.0,
                                                                         "utilisation_pct": 70})["notes"])


def test_specific_energy_worked_example():
    # Ch 23, sec:machine-data and fig:specific-energy caption: 6 m head, 8 rev/min, 2000 kN m, 3 m/h:
    # about 1700 kW (rounded: 2 pi (8/60) 2000 = 1675.5 kW), 85 m3/h, e_s about 71 MJ/m3, about 20 kWh/m3
    r = core.call("tbm_specific_energy", HEAD)
    assert r["power_kw"] == pytest.approx(1700, rel=0.03)
    assert r["excavation_rate_m3_h"] == pytest.approx(85, abs=0.5)
    assert r["es_mj_m3"] == pytest.approx(71, abs=0.5)
    assert r["es_kwh_m3"] == pytest.approx(20, abs=0.5)
    # fig:specific-energy caption: at constant torque, halving the penetration rate doubles e_s
    half = core.call("tbm_specific_energy", {**HEAD, "penetration_rate_m_h": 1.5})
    assert half["es_mj_m3"] == pytest.approx(2 * r["es_mj_m3"])


def test_specific_energy_thrust_term_and_drive():
    # sec:machine-data: the thrust term F/A is of the order of 0.3 MJ/m3; derived: F = 8500 kN on 28.27 m2 = 0.30
    r = core.call("tbm_specific_energy", {**HEAD, "thrust_kn": 8500, "drive_length_m": 1000})
    assert r["thrust_term_mj_m3"] == pytest.approx(0.30, abs=0.01)
    # derived from the equation: 71.1 MJ/m3 x 28 274 m3 / 3600 = 558 MWh of rotary cutting energy
    assert r["cutting_energy_mwh"] == pytest.approx(71.11 * 28274.3 / 3600, rel=1e-3)


@pytest.mark.parametrize("s,p,regime", [
    # Ch 23, sec:cutterhead-tools: disc cutters work efficiently at spacing/penetration of roughly 10 to 20;
    # too close and the machine grinds, too far and the cracks fail to link (ratios derived: 80/6.25 = 12.8 etc.)
    (80, 6.25, "efficient"),
    (40, 6.0, "grinding"),
    (90, 3.0, "unlinked"),
])
def test_disc_spacing(s, p, regime):
    r = core.call("tbm_disc_spacing_ratio", {"spacing_mm": s, "penetration_mm_rev": p})
    assert r["ratio"] == pytest.approx(s / p)
    assert r["regime"] == regime


@pytest.mark.parametrize("kpa,mode", [
    # Ch 23, sec:guidance-interventions: compressed-air limit of the order of 3 to 4 bar; above it, saturation
    (0, "atmospheric"), (200, "compressed_air"), (350, "at_limit"), (500, "saturation"),
])
def test_intervention_mode(kpa, mode):
    assert core.call("tbm_intervention_mode", {"chamber_pressure_kpa": kpa})["mode"] == mode


def test_intervention_regulation_limit():
    r = core.call("tbm_intervention_mode", {"chamber_pressure_kpa": 350, "limit_bar": 3.0})
    assert r["pressure_bar"] == pytest.approx(3.5)
    assert r["mode"] == "saturation"


@pytest.mark.parametrize("ground,suited", [
    # Ch 23, Table tab:machine-selection
    ("self_supporting_rock", ["open_gripper"]),
    ("rock_no_grip_face_stands", ["single_shield"]),
    ("good_rock_with_poor_reaches", ["double_shield"]),
    ("fine_grained_soil", ["epb"]),
    ("silty_sand", ["epb", "slurry"]),
    ("clean_sand_medium_gravel", ["slurry"]),
    ("few_long_domains", ["multi_mode"]),
    ("open_gap_graded_gravel", []),
    # the table names uniform sands and gravels only as the limit of EPB; slurry is an alternative, not assigned
    ("uniform_sand_gravel", []),
])
def test_machine_selection(ground, suited):
    assert core.call("tbm_machine_selection", {"ground": ground})["suited"] == suited


def test_machine_selection_uniform_alternative():
    # Ch 23, Table tab:machine-selection: slurry suits clean sands and medium gravels, with very open gravel its limit
    r = core.call("tbm_machine_selection", {"ground": "uniform_sand_gravel"})
    assert r["alternatives"] == ["slurry"]
    assert any("filter cake" in n for n in r["notes"])


@pytest.mark.parametrize("arg,mode,mitigation", [
    # Ch 23, Table tab:tbm-failure-modes
    ({"signature": "squeezing_ground"}, "shield_jamming", "Overcut and thrust"),
    ({"signature": "sticky_clay"}, "cutterhead_clogging", "Conditioning and head design"),
    ({"effect": "sudden_loss_of_face_pressure_and_grout"}, "loss_into_cavities", "Probing and grouting"),
    ({"signature": "abrasive_ground"}, "excessive_wear",
     "Abrasivity testing, tool selection and planned intervention locations"),
])
def test_failure_modes(arg, mode, mitigation):
    r = core.call("tbm_failure_mode", arg)
    assert r["failure_mode"] == mode
    assert r["mitigation"] == mitigation


def test_refusals():
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("face_pressure_profile", {**FACE, "sigma_eff_kpa": 35})
    with pytest.raises(core.ToolError, match="reference level"):
        core.call("face_pressure_profile", {**FACE, "target_kpa": 175})
    with pytest.raises(core.ToolError, match="unit weight"):
        core.call("face_pressure_profile", {**FACE, "gamma_kn_m3": 2.0})
    with pytest.raises(core.ToolError, match="kg/m3"):
        core.call("face_pressure_profile", {**FACE, "gamma_kn_m3": 2000, "medium_gamma_kn_m3": 1200})
    with pytest.raises(core.ToolError, match="kg/m3"):
        core.call("face_pressure_profile", {**FACE, "medium_gamma_kn_m3": 1200})
    light = core.call("face_pressure_profile", {**FACE, "medium_gamma_kn_m3": 1.2})
    assert any("lighter than water" in n for n in light["notes"])
    with pytest.raises(core.ToolError, match="no annulus"):
        core.call("annulus_grout_volume", {**RING, "extrados_diameter_m": 6.2})
    with pytest.raises(core.ToolError, match="cannot exceed"):
        core.call("annulus_grout_volume", {**RING, "shortfall_m3": 3.3})
    with pytest.raises(core.ToolError, match="not both"):
        core.call("annulus_grout_volume", {**RING, "shortfall_m3": 0.5, "grout_injected_m3": 2.37})
    with pytest.raises(core.ToolError, match="utilisation_pct"):
        core.call("tbm_advance_rate", {"penetration_rate_m_h": 3.0, "utilisation_pct": 135})
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("tbm_failure_mode", {})
