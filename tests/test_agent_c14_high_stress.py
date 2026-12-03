"""Chapter 14 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

SPALL = dict(sigma1_mpa=60, sigma3_mpa=11, ucs_mpa=224, rock_mass="massive")


def test_squeezing_allowance_mean_and_84th():
    # Ch 14, sec:squeezing-strategy and fig:squeezing-allowance: a = 4.75 m, mean 3.7 % -> 176 mm,
    # 84th percentile 6.5 % -> about 310 mm; mean in the severe class, 84th percentile in the very severe class
    r = core.call("squeezing_allowance_radial", {"a_m": 4.75, "strain_pct": 3.7, "percentile_strain_pct": 6.5})
    assert r["allowance_mm"] == pytest.approx(176, abs=0.5)
    assert r["percentile_allowance_mm"] == pytest.approx(310, abs=5)
    assert r["squeezing_class"] == "severe"
    assert r["percentile_class"] == "very_severe"
    assert r["spans_class_boundary"] is True
    # Ch 14, sec:squeezing-strategy: yield is the normal answer in the severe class
    assert r["strategy"] == "yield"


@pytest.mark.parametrize("strain,cls,strategy", [
    # Ch 15, Table tab:squeezing-classification; strategies of Ch 14, sec:squeezing-strategy
    (0.5, "few_problems", "none"),
    # Ch 15, sec:screening-squeezing example: 1.25 % is minor squeezing; Ch 14 l.54-59: resist is viable only in the
    # minor class (the book does not prescribe it there, so the tool reports it as viable, not as the strategy)
    (1.25, "minor", "resist_viable"),
    (3.7, "severe", "yield"),
    (6.5, "very_severe", "yield"),
    (12.0, "extreme", "yield"),
])
def test_squeezing_classes(strain, cls, strategy):
    r = core.call("squeezing_allowance_radial", {"a_m": 4.75, "strain_pct": strain})
    assert r["squeezing_class"] == cls
    assert r["strategy"] == strategy


def test_swelling_screen():
    # Ch 14, sec:swelling-ground: 0.1 to 2 MPa for smectite-bearing mudrocks, several MPa for anhydrite
    r = core.call("swelling_pressure_screen", {"rock_type": "smectite_mudrock", "swelling_pressure_mpa": 1.0})
    assert (r["indicative_low_mpa"], r["indicative_high_mpa"]) == (0.1, 2.0)
    assert r["position"] == "within"
    assert "position_in_range" not in r
    r = core.call("swelling_pressure_screen", {"rock_type": "smectite_mudrock", "swelling_pressure_mpa": 3.0})
    assert r["position"] == "above"
    # anhydrite: the book prints only 'several MPa', so the mudrock range is not applied
    r = core.call("swelling_pressure_screen", {"rock_type": "anhydrite", "swelling_pressure_mpa": 4.0})
    assert r["indicative_range"] == "several MPa" and r["position"] == "not_applicable"
    assert r["indicative_low_mpa"] is None and r["indicative_high_mpa"] is None
    assert r["remedies"][0] == "keep water away from the rock"


def test_spalling_notch_arc():
    # Ch 14, fig:spalling-notch caption: sigma1 60, sigma3 11, UCS 224 MPa; above 0.4 UCS within 39.5 deg either
    # side of the normal to sigma1. Ch 15, Table tab:spalling-example: sigma_max = 3 x 60 - 11 = 169 MPa
    r = core.call("spalling_notch_arc", SPALL)
    assert r["half_angle_deg"] == pytest.approx(39.5, abs=0.05)
    assert r["sigma_max_mpa"] == pytest.approx(169)
    assert r["sigma_max_over_ucs"] == pytest.approx(0.75, abs=0.005)   # Ch 15, fig:spalling-depth caption: 0.75
    assert r["spalling"] is True


def test_spalling_below_initiation():
    # Ch 14, sec:brittle-failure: spalling initiates at sigma_max/UCS of about 0.4; derived from that statement:
    # sigma_max = 3 x 20 - 10 = 50 MPa < 0.4 x 224 = 89.6 MPa, so no notch
    r = core.call("spalling_notch_arc", {**SPALL, "sigma1_mpa": 20, "sigma3_mpa": 10})
    assert r["spalling"] is False and r["half_angle_deg"] == 0.0


def test_burst_energy_demand():
    # Ch 14, sec:rockburst-support and fig:burst-energy: t 0.3 m, rho 2700 kg/m3, v 3 m/s -> 3.6 kJ/m2
    r = core.call("burst_energy_demand", {"slab_thickness_m": 0.3, "density_kg_m3": 2700, "ejection_velocity_m_s": 3})
    assert r["demand_kj_m2"] == pytest.approx(3.6, abs=0.05)
    assert r["gravity_kj_m2"] == 0.0


def test_burst_energy_from_back():
    # derived from the statement in sec:rockburst-support that gravity work over the support's displacement adds:
    # rho g t delta = 2700 x 9.81 x 0.3 x 0.2 = 1.589 kJ/m2 for 200 mm, on top of the 3.6 kJ/m2 of the text
    r = core.call("burst_energy_demand", {"slab_thickness_m": 0.3, "density_kg_m3": 2700, "ejection_velocity_m_s": 3,
                                          "from_back": True, "support_displacement_mm": 200})
    assert r["gravity_kj_m2"] == pytest.approx(2700 * 9.81 * 0.3 * 0.2 / 1000, rel=1e-9)
    assert r["demand_kj_m2"] == pytest.approx(3.645 + 1.589, abs=0.005)


def test_burst_support_check():
    # Ch 14, fig:burst-energy caption: 20 to 50 kJ of a yielding bolt on an assumed 1 m pattern (20 to 50 kJ/m2);
    # displacement capacities bolt 200, mesh 50, sprayed concrete 20 mm: the system is limited to the 20 mm of the
    # sprayed concrete
    for e in (20, 50):
        r = core.call("burst_support_check", {"bolt_kind": "yielding", "bolt_energy_kj": e, "bolt_spacing_m": 1.0,
                                              "bolt_displacement_mm": 200, "mesh_displacement_mm": 50,
                                              "shotcrete_displacement_mm": 20, "demand_kj_m2": 3.6})
        assert r["capacity_kj_m2"] == pytest.approx(e)
        assert r["system_displacement_mm"] == 20
        assert r["governing_element"] == "shotcrete"
        assert r["compatible"] is False
        assert r["energy_ok"] is False
        # Ch 14 l.230-233: the bolt achieves nothing behind a shell that sheds at 20 mm, so no ratio is reported
        assert r["capacity_over_demand"] is None


def test_burst_support_compatible_system():
    # derived from sec:rockburst-support: every element must deform through the same displacement; a 1.2 x 1.5 m
    # pattern of 30 kJ bolts gives 30/1.8 = 16.7 kJ/m2, and with mesh following 250 mm the system is compatible
    r = core.call("burst_support_check", {"bolt_kind": "yielding", "bolt_energy_kj": 30, "bolt_spacing_m": 1.2,
                                          "ring_spacing_m": 1.5, "bolt_displacement_mm": 200,
                                          "mesh_displacement_mm": 250, "demand_kj_m2": 3.6})
    assert r["capacity_kj_m2"] == pytest.approx(30 / 1.8)
    assert r["compatible"] is True and r["energy_ok"] is True and r["governing_element"] == "bolt"
    assert r["capacity_over_demand"] == pytest.approx(30 / 1.8 / 3.6)


@pytest.mark.parametrize("k,stable,excess", [
    # Ch 14, sec:energy-stability (l.185-189): stable if the surround is stiffer than the post-peak stiffness, violent
    # if softer. The book prints no slopes and no excess-energy equation: the slopes 1.6 (post-peak), 4.0 (stiff
    # surround) and 0.8 (soft surround), in units of F_p/delta_p, are taken from tools/figs/f5.py burst_stiffness, not
    # printed. The excess energy is derived from the construction of fig:burst-stiffness (shaded area between the
    # surround unloading line and the post-peak line, linear softening to zero load):
    # 0.5 F_p^2 (1/0.8 - 1/1.6) = 0.3125 F_p delta_p
    (4.0, True, 0.0),
    (0.8, False, 0.3125),
])
def test_burst_stiffness(k, stable, excess):
    r = core.call("burst_stiffness_check", {"k_surround_mn_m": k, "k_post_peak_mn_m": 1.6, "peak_load_mn": 1.0})
    assert r["stable"] is stable
    assert r["excess_energy_mj"] == pytest.approx(excess, abs=1e-9)


def test_burst_stiffness_scaled():
    # derived from the same construction at realistic magnitudes: 800 and 1600 MN/m, F_p = 100 MN:
    # 0.5 x 100^2 x (1/800 - 1/1600) = 3.125 MJ
    r = core.call("burst_stiffness_check", {"k_surround_mn_m": 800, "k_post_peak_mn_m": 1600, "peak_load_mn": 100})
    assert r["stable"] is False and r["stiffness_ratio"] == pytest.approx(0.5)
    assert r["excess_energy_mj"] == pytest.approx(3.125)


def test_burst_energy_thickness_note():
    # a 300 mm slab entered as 300 m is accepted (no physical bound) but flagged
    r = core.call("burst_energy_demand", {"slab_thickness_m": 300, "density_kg_m3": 2700, "ejection_velocity_m_s": 3})
    assert any("mm" in n for n in r["notes"])


def test_refusals():
    with pytest.raises(core.ToolError, match="below the mean"):
        core.call("squeezing_allowance_radial", {"a_m": 4.75, "strain_pct": 3.7, "percentile_strain_pct": 2.5})
    with pytest.raises(core.ToolError, match="closely jointed"):
        core.call("spalling_notch_arc", {**SPALL, "rock_mass": "closely_jointed"})
    with pytest.raises(core.ToolError, match="weak"):
        core.call("spalling_notch_arc", {**SPALL, "rock_mass": "weak"})
    # Ch 15, sec:screening-brittle: not for weak, highly fractured or anisotropic rock masses
    for rm in ("highly_fractured", "anisotropic"):
        with pytest.raises(core.ToolError, match="anisotropic"):
            core.call("spalling_notch_arc", {**SPALL, "rock_mass": rm})
    with pytest.raises(core.ToolError, match="major stress"):
        core.call("spalling_notch_arc", {**SPALL, "sigma1_mpa": 11, "sigma3_mpa": 60})
    with pytest.raises(core.ToolError, match="support displacement"):
        core.call("burst_energy_demand", {"slab_thickness_m": 0.3, "density_kg_m3": 2700,
                                          "ejection_velocity_m_s": 3, "from_back": True})
    with pytest.raises(core.ToolError, match="density_kg_m3"):   # unit weight in kN/m3 given for the density
        core.call("burst_energy_demand", {"slab_thickness_m": 0.3, "density_kg_m3": 26.5, "ejection_velocity_m_s": 3})
    with pytest.raises(core.ToolError, match="stiff grouted rebar"):
        core.call("burst_support_check", {"bolt_kind": "stiff_rebar", "bolt_energy_kj": 250, "bolt_spacing_m": 1.0,
                                          "bolt_displacement_mm": 10})
    with pytest.raises(core.ToolError, match="k_post_peak_mn_m"):
        core.call("burst_stiffness_check", {"k_surround_mn_m": 4.0, "k_post_peak_mn_m": -1.6})
