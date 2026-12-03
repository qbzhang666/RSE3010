"""Chapter 4 tools of the book agent against the book's printed values.

Chapter 4 prints few numbers: the inputs of fig:geo-joint-shear (phi_b 30 deg, JCS 60 MPa, JRC 5/10/15, a 15 deg
asperity angle sheared through at 1.5 MPa, a weathered wall at a quarter of the strength), the relation printed in
Appendix E (sec:discontinuities-and-soils), the weathering grades and the relations of fig:geo-uncertainty. Values
marked "derived" are worked by hand from those printed equations and inputs, not taken from the tools.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

FIG = dict(phi_b_deg=30, jcs_mpa=60)          # fig:geo-joint-shear caption: phi_b = 30 deg, JCS = 60 MPa


def _tan(d):
    return math.tan(math.radians(d))


@pytest.mark.parametrize("jrc,sn,phi", [
    # derived from the eq. in App E sec:discontinuities-and-soils with the inputs of fig:geo-joint-shear:
    # phi = 30 + JRC log10(60/sigma_n')
    (10, 1.0, 47.78),     # 30 + 10 log10 60
    (5, 2.0, 37.39),      # 30 + 5 log10 30
    (15, 4.0, 47.64),     # 30 + 15 log10 15
])
def test_barton_figure_curves(jrc, sn, phi):
    r = core.call("joint_barton_shear", {"sigma_n_mpa": sn, "jrc": jrc, **FIG})
    assert r["phi_peak_deg"] == pytest.approx(phi, abs=0.005)
    assert r["tau_mpa"] == pytest.approx(sn * _tan(phi), rel=2e-4)
    assert r["tau_basic_mpa"] == pytest.approx(sn * _tan(30), rel=1e-9)


def test_barton_vanishes_at_jcs():
    # Ch 4 fig:geo-joint-shear caption and App E: the roughness term "vanishes at JCS"
    r = core.call("joint_barton_shear", {"sigma_n_mpa": 60, "jrc": 10, **FIG})
    assert r["roughness_term_deg"] == 0 and r["phi_peak_deg"] == pytest.approx(30)
    r = core.call("joint_barton_shear", {"sigma_n_mpa": 80, "jrc": 10, **FIG})
    assert r["roughness_term_deg"] == 0 and r["notes"]


def test_barton_fresh_and_weathered_wall():
    # fig:geo-joint-shear right panel: JRC 10 on a fresh wall (JCS 60) and a weathered one at a quarter (JCS 15);
    # derived: the two roughness terms differ by 10 log10 4 = 6.02 deg at every stress
    jcs_w = core.call("joint_wall_strength", {"sigma_ci_mpa": 60, "wall": "weathered"})["jcs_mpa"]
    assert jcs_w == pytest.approx(15.0)
    assert core.call("joint_wall_strength", {"sigma_ci_mpa": 60, "wall": "fresh"})["jcs_mpa"] == pytest.approx(60)
    for sn in (0.1, 1.0, 10.0):
        f = core.call("joint_barton_shear", {"sigma_n_mpa": sn, "jrc": 10, "jcs_mpa": 60, "phi_b_deg": 30})
        w = core.call("joint_barton_shear", {"sigma_n_mpa": sn, "jrc": 10, "jcs_mpa": jcs_w, "phi_b_deg": 30})
        assert f["roughness_term_deg"] - w["roughness_term_deg"] == pytest.approx(6.02, abs=0.005)
    # derived at sigma_n' = 10 MPa (the last of the loop): 10 log10 1.5 = 1.76 deg
    assert w["roughness_term_deg"] == pytest.approx(1.76, abs=0.005)


def test_barton_angle_cap():
    # JRC 15 at very low stress would exceed 70 deg. The 70 deg limit is the plotting limit of the figure script
    # f1.py geo_joint_shear (np.minimum(..., 70.0)); it is not printed in the text, the caption or App E
    r = core.call("joint_barton_shear", {"sigma_n_mpa": 0.01, "jrc": 15, **FIG})
    assert r["angle_capped"] and r["phi_peak_deg"] == pytest.approx(70.0)


def test_barton_thin_infill_and_scale_notes():
    # Ch 4 sec:discontinuities: an infill thinner than the asperities still couples the walls; scale warning for a
    # joint "several metres across" (Ch 4 sec:discontinuities)
    r = core.call("joint_barton_shear", {"sigma_n_mpa": 1, "jrc": 10, **FIG, "infill_thickness_mm": 1,
                                         "asperity_amplitude_mm": 5, "joint_length_m": 4})
    assert len(r["notes"]) == 2


def test_barton_infill_equal_to_amplitude_is_computed():
    # Ch 4 sec:discontinuities: an infilling "thicker than" the asperity amplitude decouples the walls (App E
    # sec:discontinuities-and-soils: "exceeds"); an equal thickness is still computed, with a near-limit note.
    # derived from the eq. in App E: phi = 30 + 10 log10 60 = 47.78 deg
    r = core.call("joint_barton_shear", {"sigma_n_mpa": 1, "jrc": 10, **FIG, "infill_thickness_mm": 5,
                                         "asperity_amplitude_mm": 5})
    assert r["phi_peak_deg"] == pytest.approx(47.78, abs=0.005)
    assert any("limit of decoupling" in n for n in r["notes"])


@pytest.mark.parametrize("sn,tau,branch", [
    # fig:geo-joint-shear caption: bilinear envelope, i = 15 deg, sheared through at 1.5 MPa, phi_b = 30 deg
    (1.0, 1.0, "asperities_intact"),        # derived: 1.0 tan 45
    (1.5, 1.5, "asperities_intact"),        # derived: the transition point
    (3.0, 2.366, "sheared_through"),        # derived: 1.5 + 1.5 tan 30
])
def test_patton_bilinear(sn, tau, branch):
    r = core.call("joint_patton_bilinear", {"sigma_n_mpa": sn, "phi_b_deg": 30, "i_deg": 15,
                                            "sigma_n_transition_mpa": 1.5})
    assert r["tau_mpa"] == pytest.approx(tau, abs=0.0005)
    assert r["branch"] == branch
    assert r["intercept_upper_mpa"] == pytest.approx(1.5 - 1.5 * _tan(30), abs=1e-9)


def test_weathering_grades():
    # Ch 4 sec:rock-materials and fig:geo-weathering-profile caption: grades VI (residual soil) to I (fresh).
    # The rockhead (heavy line) is drawn at the base of grade IV in the figure script f1.py geo_weathering
    # ("rockhead: base of grade IV"); the chapter text does not define it, so soil_like rests on that script
    assert core.call("weathering_grade", {"term": "residual_soil"})["grade"] == "VI"
    assert core.call("weathering_grade", {"term": "fresh"})["grade"] == "I"
    r = core.call("weathering_grade", {"grade": "IV"})
    assert r["term"] == "highly_weathered" and r["soil_like"]
    assert not core.call("weathering_grade", {"term": "moderately_weathered"})["soil_like"]


@pytest.mark.parametrize("rockhead,cond,h", [
    # fig:geo-weathering-profile: the 6 m tunnel meets soil-like ground where the rockhead lies below its crown;
    # axis 21 m and radius 3 m from its plotted data figures/ch04/geo-weathering-profile.csv (base of grade IV at
    # x = 0 is 11.31 m); derived: crown 18 m, invert 24 m
    (11.3, "rock", 0.0),
    (20.0, "mixed", 2.0),
    (25.0, "soil_like", 6.0),
])
def test_face_condition(rockhead, cond, h):
    r = core.call("weathering_face_condition", {"rockhead_depth_m": rockhead, "axis_depth_m": 21, "diameter_m": 6})
    assert r["face_condition"] == cond and r["soil_height_m"] == pytest.approx(h)
    assert r["crown_depth_m"] == pytest.approx(18) and r["invert_depth_m"] == pytest.approx(24)


def test_problem_ground():
    # Ch 4 Table tab:problem-ground
    r = core.call("geology_problem_ground", {"keyword": "anhydrite"})
    assert [m["ground_type"] for m in r["matches"]] == ["swelling_ground"]
    assert "heave" in r["matches"][0]["consequence"]
    r = core.call("geology_problem_ground", {"keyword": "coal seam"})
    assert [m["ground_type"] for m in r["matches"]] == ["gas_bearing_strata"]
    r = core.call("geology_problem_ground", {"keyword": "flysch"})
    assert [m["ground_type"] for m in r["matches"]] == ["ultra_weak_heterogeneous"]
    r = core.call("geology_problem_ground", {"ground_type": "karst_carbonates"})
    assert "boreholes" in r["matches"][0]["consequence"]
    assert core.call("geology_problem_ground", {"keyword": "granite"})["matches"] == []
    # the Swelling ground row's own signature names mudrock; carbonate rocks signal the karst row
    for kw in ("mudrock", "smectite-rich mudstone", "marl"):
        r = core.call("geology_problem_ground", {"keyword": kw})
        assert [m["ground_type"] for m in r["matches"]] == ["swelling_ground"], kw
    for kw in ("limestone", "dolomitic limestone", "chalk"):
        r = core.call("geology_problem_ground", {"keyword": kw})
        assert [m["ground_type"] for m in r["matches"]] == ["karst_carbonates"], kw
    # short or generic keywords do not match inside table terms ('on' in 'conduit', 'or' in 'organic')
    for kw in ("a", "on", "or"):
        assert core.call("geology_problem_ground", {"keyword": kw})["matches"] == [], kw


def test_uncertainty_after():
    # fig:geo-uncertainty caption: positional halves with each bracketing hole; parametric proportional to
    # sqrt(1 + 1/n); interpretive collapses at a discriminating observation. Derived values:
    assert core.call("geology_uncertainty_after", {"kind": "positional", "n_observations": 3})[
        "relative_uncertainty"] == pytest.approx(0.125)
    r = core.call("geology_uncertainty_after", {"kind": "parametric", "n_observations": 4})
    assert r["ratio_to_material_scatter"] == pytest.approx(1.1180, abs=1e-4)      # sqrt(1.25)
    assert r["relative_uncertainty"] == pytest.approx(0.7906, abs=1e-4)           # sqrt(1.25/2)
    assert core.call("geology_uncertainty_after", {"kind": "interpretive", "n_observations": 5})["resolved"] is False
    assert core.call("geology_uncertainty_after", {"kind": "interpretive", "n_observations": 3,
                                                   "discriminating": True})["resolved"] is True


def test_observations_needed():
    # derived from fig:geo-uncertainty: 0.5^n <= 0.1 needs n = 4; sqrt(1 + 1/n) <= 1.05 needs n = 10
    r = core.call("geology_observations_needed", {"kind": "positional", "target_ratio": 0.1})
    assert r["n_needed"] == 4 and r["achieved_ratio"] == pytest.approx(0.0625)
    assert core.call("geology_observations_needed", {"kind": "positional", "target_ratio": 0.25})["n_needed"] == 2
    assert core.call("geology_observations_needed", {"kind": "parametric", "target_ratio": 1.05})["n_needed"] == 10
    assert core.call("geology_observations_needed", {"kind": "interpretive", "target_ratio": 0.1})["n_needed"] == 1


def test_refusals():
    # Ch 4 sec:discontinuities: infill thicker than the asperity amplitude decouples the walls
    with pytest.raises(core.ToolError, match="decoupled"):
        core.call("joint_barton_shear", {"sigma_n_mpa": 1, "jrc": 10, **FIG, "infill_thickness_mm": 15,
                                         "asperity_amplitude_mm": 5})
    with pytest.raises(core.ToolError, match="asperity amplitude"):
        core.call("joint_barton_shear", {"sigma_n_mpa": 1, "jrc": 10, **FIG, "infill_thickness_mm": 15})
    with pytest.raises(core.ToolError, match="jrc"):
        core.call("joint_barton_shear", {"sigma_n_mpa": 1, **FIG})
    with pytest.raises(core.ToolError, match="jrc"):
        core.call("joint_barton_shear", {"sigma_n_mpa": 1, "jrc": 25, **FIG})
    with pytest.raises(core.ToolError, match="finite slope"):
        core.call("joint_patton_bilinear", {"sigma_n_mpa": 1, "phi_b_deg": 50, "i_deg": 40,
                                            "sigma_n_transition_mpa": 1.5})
    with pytest.raises(core.ToolError, match="disagree"):
        core.call("weathering_grade", {"term": "fresh", "grade": "III"})
    with pytest.raises(core.ToolError, match="term or the grade"):
        core.call("weathering_grade", {})
    with pytest.raises(core.ToolError, match="surface"):
        core.call("weathering_face_condition", {"rockhead_depth_m": 5, "axis_depth_m": 2, "diameter_m": 6})
    with pytest.raises(core.ToolError, match="ground_type or a keyword"):
        core.call("geology_problem_ground", {})
    with pytest.raises(core.ToolError, match="never below"):
        core.call("geology_observations_needed", {"kind": "parametric", "target_ratio": 0.9})
    with pytest.raises(core.ToolError, match="no specimen"):
        core.call("geology_uncertainty_after", {"kind": "parametric", "n_observations": 0})
