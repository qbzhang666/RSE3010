"""Chapter 20 tools of the book agent (seismic and dynamic design) against the book's printed values.

Each golden value cites where the book prints it; values derived by hand from a printed equation say so.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402


# --- free-field strain ------------------------------------------------------------------------------------------

def test_free_field_worked_example():
    # Ch 20, sec:hazard-deformation: v_max 0.3 m/s, C_s 1000 m/s gives at most 1.5e-4 (worst angle 45 deg)
    r = core.call("seismic_free_field_strain", {"pgv_m_s": 0.3, "cs_m_s": 1000})
    assert r["axial_strain_max"] == pytest.approx(1.5e-4, rel=1e-6)
    assert r["axial_strain"] == pytest.approx(1.5e-4, rel=1e-6)
    assert r["incidence_deg"] == 45
    # Ch 20, fig:free-field-strain caption: the free-field shear strain v_max/C_s is twice the peak
    assert r["shear_strain_max"] == pytest.approx(3.0e-4, rel=1e-6)


def test_free_field_angle():
    # Ch 20, sec:hazard-deformation: eps_a = (v/C_s) sin(theta) cos(theta); derived from that eq. at 30 deg
    r = core.call("seismic_free_field_strain", {"pgv_m_s": 0.3, "cs_m_s": 500, "incidence_deg": 30})
    assert r["axial_strain"] == pytest.approx(0.3 / 500 * math.sin(math.radians(30)) * math.cos(math.radians(30)))
    # sec:hazard-deformation: valid where the lining is flexible relative to the ground; a stiff lining gets a note
    r = core.call("seismic_free_field_strain", {"pgv_m_s": 0.3, "cs_m_s": 1000, "flexibility_ratio": 2})
    assert any("stiff relative to the ground" in n for n in r["notes"])
    # at 0 and 90 deg the axial strain vanishes (same eq.)
    assert core.call("seismic_free_field_strain", {"pgv_m_s": 0.3, "cs_m_s": 500, "incidence_deg": 90})[
        "axial_strain"] == pytest.approx(0.0, abs=1e-12)


# --- ovaling ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("nu,f", [
    # Ch 20, sec:simplified-seismic and fig:ovaling-flexibility caption print only "F about 7 to 9". The nu-specific
    # crossings come from the plotted figure data, figures/ch20/ovaling-flexibility.csv (Wang 1993 full slip as
    # plotted): ratio_nu0.25 = 0.995 at F = 6.95 and 1.015 at F = 7.16; ratio_nu0.4 = 0.9995 at F = 9.28
    (0.25, 7.0), (0.40, 9.2857),
])
def test_ovaling_free_field_crossing(nu, f):
    r = core.call("seismic_ovaling_full_slip", {"nu": nu, "flexibility_ratio": f})
    assert r["distortion_ratio"] == pytest.approx(1.0, abs=0.005)
    # caption: Wang's ratio is F(1 - nu)/6
    assert r["wang_flexibility_ratio"] == pytest.approx(f * (1 - nu) / 6)


@pytest.mark.parametrize("nu", [0.25, 0.40])
def test_ovaling_cavity_limit(nu):
    # Ch 20, sec:simplified-seismic: a flexible lining approaches an unlined opening, 4(1 - nu) times the free field
    r = core.call("seismic_ovaling_full_slip", {"nu": nu, "flexibility_ratio": 1e5})
    assert r["cavity_distortion_ratio"] == pytest.approx(4 * (1 - nu))
    assert r["distortion_ratio"] == pytest.approx(4 * (1 - nu), rel=1e-3)
    assert r["conforms"] is True
    # stiff lining distorts less than the free field (sec:simplified-seismic)
    assert core.call("seismic_ovaling_full_slip", {"nu": nu, "flexibility_ratio": 1.0})["distortion_ratio"] < 1


def test_lining_ratios_and_moment():
    # Appendix D, fig:einstein-schwartz caption: solid lining with t/a = 0.1 gives C = F/1200
    args = {"nu": 0.25, "radius_m": 5, "thickness_m": 0.5, "e_lining_gpa": 35, "nu_lining": 0.2, "e_ground_mpa": 20}
    r = core.call("seismic_ovaling_full_slip", args)
    assert r["flexibility_ratio"] / r["compressibility_ratio"] == pytest.approx(1200, rel=1e-9)
    # derived from the eq. for F in sec:charts-and-lining-solutions: 20*125*0.96/(35000*0.5^3/12*0.9375) = 7.02
    assert r["flexibility_ratio"] == pytest.approx(7.0217, abs=1e-3)
    # Ch 20, fig:ovaling-flexibility caption: moment K1 E R^2 gamma/[6(1 + nu)]. K1 is not printed in the text; it is
    # the plotted K1/6 of figures/ch20/ovaling-flexibility.csv (Wang 1993, K1 = 12(1 - nu)/(2 F_w + 5 - 6 nu),
    # F_w = F(1 - nu)/6). Derived by hand: F = 7.0217, nu = 0.25 -> F_w = 0.87771, K1 = 1.71251,
    # M = 1.71251 * 20 MPa * 25 m2 * 3e-4 / 7.5 * 1000 = 34.25 kNm/m
    r = core.call("seismic_ovaling_full_slip", {**args, "shear_strain": 3e-4})
    assert r["k1"] == pytest.approx(1.7125, rel=1e-3)
    assert r["moment_knm_m"] == pytest.approx(34.25, rel=1e-3)


# --- Rayleigh damping -------------------------------------------------------------------------------------------

def test_rayleigh_caption():
    # Ch 20, fig:rayleigh-damping caption: target 5 % at 1 and 8 Hz; the ratio falls to "about 3 %" between them
    r = core.call("seismic_rayleigh_damping", {"target_damping_pct": 5, "f1_hz": 1, "f2_hz": 8})
    assert r["damping_min_pct"] == pytest.approx(3.0, abs=0.2)
    # derived from the eq. of sec:dynamic-analysis: 2 xi sqrt(w1 w2)/(w1 + w2) = 0.1 sqrt(8)/9 = 3.143 %, the minimum
    # of figures/ch20/rayleigh-damping.csv (xi_total = 0.031427)
    assert r["damping_min_pct"] == pytest.approx(3.143, rel=1e-3)
    # derived from the eq. xi = a_R/(2 w) + b_R w/2 of sec:dynamic-analysis matched at 1 and 8 Hz
    assert r["a_r_per_s"] == pytest.approx(0.5585, abs=1e-4)
    assert r["b_r_s"] == pytest.approx(1.7684e-3, abs=1e-7)
    # the target is met at both frequencies and exceeded outside them (sec:dynamic-analysis)
    for f in (1, 8):
        assert core.call("seismic_rayleigh_damping", {"target_damping_pct": 5, "f1_hz": 1, "f2_hz": 8,
                                                      "f_check_hz": f})["damping_at_check_pct"] == pytest.approx(5.0)
    assert core.call("seismic_rayleigh_damping", {"target_damping_pct": 5, "f1_hz": 1, "f2_hz": 8,
                                                  "f_check_hz": 20})["damping_at_check_pct"] > 5


# --- permanent displacement -------------------------------------------------------------------------------------

def test_fault_crossing_screen():
    # Ch 20, sec:permanent-displacement: oversizing works only while the displacement is small relative to the
    # clearance; articulation suits a narrow zone whose location is well constrained; a ductile lining spreads a
    # modest offset but not a large one; accept and repair is left for large, poorly located offsets
    r = core.call("seismic_fault_crossing_screen", {"displacement_m": 0.2, "clearance_m": 0.5,
                                                    "location_constrained": False, "zone_width_m": 40})
    assert r["oversize_ok"] is True and r["oversize_margin_m"] == pytest.approx(0.3)
    assert r["enlarged_length_min_m"] == 40
    # fits inside the clearance but is not small relative to it (book: "small relative to the clearance")
    r = core.call("seismic_fault_crossing_screen", {"displacement_m": 0.39, "clearance_m": 0.4,
                                                    "location_constrained": False})
    assert r["oversize_ok"] is False and r["displacement_clearance_ratio"] == pytest.approx(0.975)
    assert "oversize" not in r["options_not_ruled_out"]
    r = core.call("seismic_fault_crossing_screen", {"displacement_m": 1.5, "clearance_m": 0.4,
                                                    "location_constrained": False, "ductile_capacity_m": 0.3})
    assert r["options_not_ruled_out"] == ["accept_and_repair"]
    # articulation needs both conditions: a constrained location in a WIDE zone rules it out
    r = core.call("seismic_fault_crossing_screen", {"displacement_m": 1.5, "clearance_m": 0.4,
                                                    "location_constrained": True, "zone_narrow": False,
                                                    "ductile_capacity_m": 0.3})
    assert r["articulation_suitable"] is False and r["options_not_ruled_out"] == ["accept_and_repair"]
    r = core.call("seismic_fault_crossing_screen", {"displacement_m": 1.5, "clearance_m": 0.4,
                                                    "location_constrained": True, "zone_narrow": True})
    assert r["articulation_suitable"] is True
    assert "articulate" in r["options_not_ruled_out"] and "oversize" not in r["options_not_ruled_out"]
    # narrowness unknown: articulation is not ruled out but not confirmed
    r = core.call("seismic_fault_crossing_screen", {"displacement_m": 1.5, "clearance_m": 0.4,
                                                    "location_constrained": True})
    assert r["articulation_suitable"] is None and "articulate" in r["options_not_ruled_out"]
    # ductile decided by the size of the offset alone, not by the clearance or the location
    r = core.call("seismic_fault_crossing_screen", {"displacement_m": 0.3, "clearance_m": 0.2,
                                                    "location_constrained": False, "ductile_capacity_m": 0.5})
    assert r["ductile_suitable"] is True and "ductile" in r["options_not_ruled_out"]


def test_buoyancy_screen():
    # Ch 20, sec:permanent-displacement: uplift where the overall unit weight is well below the liquefied soil's;
    # derived from that criterion: 23.544 * pi (3.5^2 - 3.15^2) / (pi 3.5^2) = 4.473 kN/m3
    r = core.call("seismic_buoyancy_screen", {"outer_radius_m": 3.5, "thickness_m": 0.35,
                                              "lining_unit_weight_kn_m3": 23.544, "soil_unit_weight_kn_m3": 19})
    assert r["overall_unit_weight_kn_m3"] == pytest.approx(4.4734, abs=1e-3)
    assert r["uplift_tendency"] is True
    # same criterion with 24 kN/m3 concrete: 24 * (3.5^2 - 3.15^2) / 3.5^2 = 4.56 kN/m3, ratio 4.56/19 = 0.24
    r = core.call("seismic_buoyancy_screen", {"outer_radius_m": 3.5, "thickness_m": 0.35,
                                              "lining_unit_weight_kn_m3": 24, "soil_unit_weight_kn_m3": 19})
    assert r["overall_unit_weight_kn_m3"] == pytest.approx(4.56, rel=1e-3)
    assert r["unit_weight_ratio"] == pytest.approx(0.24, rel=1e-3)


@pytest.mark.parametrize("mech,demand", [
    # Ch 20, sec:seismic-performance: shaking is transient; fault rupture, liquefaction, landsliding are permanent
    ("ground_shaking", "transient_deformation"), ("fault_rupture", "permanent_displacement"),
    ("liquefaction", "permanent_displacement"), ("landsliding", "permanent_displacement"),
])
def test_hazard_treatment(mech, demand):
    assert core.call("seismic_hazard_treatment", {"mechanism": mech})["demand"] == demand


# --- refusals ---------------------------------------------------------------------------------------------------

def test_refusals():
    # sec:hazard-deformation: free-field strain is unconservative at portals, junctions and stiffness transitions
    # sec:seismic-structures-criteria: shafts (vertical stiffness discontinuity) and station boxes are critical too
    for s in ("portal", "junction", "stiffness_transition", "shaft", "station_box"):
        with pytest.raises(core.ToolError, match="interaction"):
            core.call("seismic_free_field_strain", {"pgv_m_s": 0.3, "cs_m_s": 1000, "setting": s})
    with pytest.raises(core.ToolError, match="permanent displacement"):
        core.call("seismic_free_field_strain", {"pgv_m_s": 0.3, "cs_m_s": 1000, "setting": "fault_crossing"})
    # sec:seismic-structures-criteria: a rectangular box racks rather than ovalises
    with pytest.raises(core.ToolError, match="racks"):
        core.call("seismic_ovaling_full_slip", {"nu": 0.3, "flexibility_ratio": 10, "section": "rectangular"})
    with pytest.raises(core.ToolError, match="flexibility ratio F is needed"):
        core.call("seismic_ovaling_full_slip", {"nu": 0.3, "radius_m": 5})
    with pytest.raises(core.ToolError, match="disagrees"):
        core.call("seismic_ovaling_full_slip", {"nu": 0.25, "flexibility_ratio": 50, "radius_m": 5, "thickness_m": 0.5,
                                                "e_lining_gpa": 35, "nu_lining": 0.2, "e_ground_mpa": 20})
    with pytest.raises(core.ToolError, match="moment needs"):
        core.call("seismic_ovaling_full_slip", {"nu": 0.3, "flexibility_ratio": 10, "shear_strain": 3e-4})
    with pytest.raises(core.ToolError, match="must differ"):
        core.call("seismic_rayleigh_damping", {"target_damping_pct": 5, "f1_hz": 8, "f2_hz": 1})
    with pytest.raises(core.ToolError, match="outer radius"):
        core.call("seismic_buoyancy_screen", {"outer_radius_m": 3, "thickness_m": 3, "lining_unit_weight_kn_m3": 24,
                                              "soil_unit_weight_kn_m3": 19})
    with pytest.raises(core.ToolError, match="incidence_deg"):
        core.call("seismic_free_field_strain", {"pgv_m_s": 0.3, "cs_m_s": 1000, "incidence_deg": 120})
