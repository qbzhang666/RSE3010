"""Chapter 15 tools of the book agent (empirical design) against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

STATION = "underground_railway_station_or_sports_facility"


# ---------------------------------------------------------------------------
# Screening the governing mechanism
# ---------------------------------------------------------------------------

def test_decision_tree_cases():
    # Ch 15, Table tab:decision-tree-cases: hard rock mine GSI 55, sigma1/sigma_ci = 0.27 > 0.15: spalling
    r = core.call("empirical_mechanism_screen", {"gsi": 55, "sigma_ci_mpa": 200, "sigma1_mpa": 54})
    assert r["branch"] == "brittle"
    assert r["ratio"] == pytest.approx(0.27, abs=0.005)
    assert r["mechanism"] == "stress_induced_spalling"
    # same table: weak rock tunnel GSI 10, sigma_ci/sigma_v = 17.9 > 2: structurally controlled
    r = core.call("empirical_mechanism_screen", {"gsi": 10, "sigma_ci_mpa": 17.9, "sigma_v_mpa": 1.0})
    assert r["branch"] == "weak"
    assert r["ratio"] == pytest.approx(17.9, abs=0.05)
    assert r["mechanism"] == "structurally_controlled"
    # same table: transition zone GSI 35, neither test applies
    r = core.call("empirical_mechanism_screen", {"gsi": 35, "sigma_ci_mpa": 50})
    assert r["mechanism"] == "transitional_detailed_analysis"
    # sec:mechanism-screening: GSI < 30 and sigma_ci/sigma_v < 2 means stress-induced yielding
    r = core.call("empirical_mechanism_screen", {"gsi": 20, "sigma_ci_mpa": 15, "sigma_v_mpa": 10})
    assert r["mechanism"] == "stress_induced_yielding"


# ---------------------------------------------------------------------------
# Martin's spalling depth and severity
# ---------------------------------------------------------------------------

def test_spalling_example():
    # Ch 15, Table tab:spalling-example: UCS 224, sigma1 60, sigma3 11 MPa; sigma_max 169 MPa, CI 89.6 and
    # 134.4 MPa, severity 1.89 and 1.26, r/a 1.44 (44 % of the radius); fig:spalling-depth caption 0.75
    r = core.call("spalling_depth_martin", {"sigma1_mpa": 60, "sigma3_mpa": 11, "ucs_mpa": 224})
    assert r["sigma_max_mpa"] == pytest.approx(169, abs=0.5)
    assert r["sigma_max_over_ucs"] == pytest.approx(0.75, abs=0.005)
    assert r["ci_low_mpa"] == pytest.approx(89.6, abs=0.05)
    assert r["ci_high_mpa"] == pytest.approx(134.4, abs=0.05)
    assert r["severity_low"] == pytest.approx(1.89, abs=0.005)
    assert r["severity_high"] == pytest.approx(1.26, abs=0.005)
    assert r["r_over_a"] == pytest.approx(1.44, abs=0.005)
    assert r["depth_over_a"] == pytest.approx(0.44, abs=0.005)
    # table note: "Moderate to minor spalling"
    assert r["severity_class_low"] == "moderate_overbreak"
    assert r["severity_class_high"] == "minor_spalling"


def test_spalling_depth_in_metres_and_initiation():
    # Derived from eq. in sec:screening-brittle: depth = (r/a - 1) a, with r/a = 1.44 of tab:spalling-example
    r = core.call("spalling_depth_martin", {"sigma1_mpa": 60, "sigma3_mpa": 11, "ucs_mpa": 224, "a_m": 4})
    assert r["depth_m"] == pytest.approx(0.443 * 4, abs=0.02)
    # sec:screening-brittle: spalling initiates at sigma_max/UCS = 0.4 (r/a = 1); below it, none
    r = core.call("spalling_depth_martin", {"sigma1_mpa": 10, "sigma3_mpa": 5, "ucs_mpa": 200})
    assert r["spalling"] is False
    assert r["r_over_a"] == pytest.approx(1.0)
    assert r["severity_class_low"] == "stable"


# ---------------------------------------------------------------------------
# Squeezing
# ---------------------------------------------------------------------------

def test_squeezing_strain_example():
    # Ch 15, sec:screening-squeezing: sigma_cm 10 MPa, p0 25 MPa, ratio 0.4, strain 1.25 %, minor squeezing
    r = core.call("squeezing_strain_hm", {"sigma_cm_mpa": 10, "p0_mpa": 25})
    assert r["sigma_cm_over_p0"] == pytest.approx(0.4)
    assert r["strain_pct"] == pytest.approx(1.25, abs=0.005)
    assert r["squeezing_class"] == "minor"


def test_squeezing_mean_stress_from_principals():
    # Ch 15, sec:screening-squeezing: p0 = (sigma1 + sigma2 + sigma3)/3; principal stresses averaging 25 MPa
    # reproduce the printed example (strain 1.25 %)
    r = core.call("squeezing_strain_hm", {"sigma_cm_mpa": 10, "sigma1_mpa": 35, "sigma2_mpa": 25, "sigma3_mpa": 15})
    assert r["p0_mpa"] == pytest.approx(25)
    assert r["strain_pct"] == pytest.approx(1.25, abs=0.005)


@pytest.mark.parametrize("ratio,cls", [
    # Ch 15, Table tab:squeezing-classification: < 1, 1-2.5, 2.5-5, 5-10, > 10 per cent (strains from the
    # printed equation e = 0.2 (sigma_cm/p0)^-2)
    (0.5, "few_problems"),       # 0.8 %
    (0.4, "minor"),              # 1.25 %
    (0.25, "severe"),            # 3.2 %
    (0.16, "very_severe"),       # 7.8 %
    (0.1, "extreme"),            # 20 %
])
def test_squeezing_classes(ratio, cls):
    r = core.call("squeezing_strain_hm", {"sigma_cm_mpa": ratio * 10, "p0_mpa": 10})
    assert r["squeezing_class"] == cls


def test_hoek_marinos_strength_ratio():
    # Ch 15, fig:rock-mass-strength-hm caption: at GSI 30 and m_i = 7 the ratio to the uniaxial value is 3.2
    r = core.call("squeezing_rock_mass_strength", {"sigma_ci_mpa": 72, "mi": 7, "gsi": 30})
    assert r["ratio_hm_to_uniaxial"] == pytest.approx(3.2, abs=0.05)
    # the same caption: the uniaxial value overstates the strain about tenfold (ratio squared)
    assert r["ratio_hm_to_uniaxial"] ** 2 == pytest.approx(10, abs=0.5)
    # Derived from eq. in sec:screening-squeezing: 0.0034 m_i^0.8 sigma_ci [1.029 + 0.025 e^(-0.1 m_i)]^GSI
    exp = 0.0034 * 7 ** 0.8 * 72 * (1.029 + 0.025 * 2.718281828459045 ** -0.7) ** 30
    assert r["sigma_cm_hm_mpa"] == pytest.approx(exp, rel=1e-9)


def test_squeezing_strain_from_intact_properties():
    # Derived from eq. in sec:screening-squeezing (by hand): the deep tunnel of Ch 16 tab:ccm-worked-example
    # (sigma_ci 72 MPa, m_i 7, GSI 30, p0 16.9 MPa): sigma_cm = 0.0034 7^0.8 72 (1.029 + 0.025 e^-0.7)^30
    # = 3.923 MPa, strain = 0.2 (3.923/16.9)^-2 = 3.71 %, severe squeezing
    r = core.call("squeezing_strain_hm", {"sigma_ci_mpa": 72, "mi": 7, "gsi": 30, "p0_mpa": 16.9})
    assert r["sigma_cm_mpa"] == pytest.approx(3.923, abs=0.002)
    assert r["strain_pct"] == pytest.approx(3.71, abs=0.01)
    assert r["squeezing_class"] == "severe"
    # the trap the chapter warns of: the uniaxial sigma_ci s^a = 1.24 MPa (Ch 16 tab:ccm-worked-example, GSI 30)
    # overstates the strain about tenfold (fig:rock-mass-strength-hm caption): 0.2 (1.24/16.9)^-2 = 37 %
    wrong = core.call("squeezing_strain_hm", {"sigma_cm_mpa": 1.24, "p0_mpa": 16.9})
    assert wrong["strain_pct"] == pytest.approx(37.2, abs=0.2)
    assert wrong["strain_pct"] / r["strain_pct"] == pytest.approx(10, abs=0.5)


# ---------------------------------------------------------------------------
# RMR support design
# ---------------------------------------------------------------------------

def test_station_cavern_rmr():
    # Ch 15, sec:station-cavern-example: RMR 50, favourable (-2) and very unfavourable (-12) sets; worst governs,
    # adjusted RMR 38, Class IV
    r = core.call("rmr_orientation_adjust", {"rmr": 50, "joint_set_ratings": ["favourable", "very_unfavourable"]})
    assert r["adjustment"] == -12
    assert r["adjusted_rmr"] == 38
    assert r["rmr_class"] == "IV"
    # Table tab:rmr-span-standup and tab:rmr-support, Class IV: span 2.5-5 m, hours to days, light ribs
    s = core.call("rmr_support_class", {"rmr": 38, "span_m": 16})
    assert s["rmr_class"] == "IV"
    assert (s["max_span_min_m"], s["max_span_max_m"]) == (2.5, 5.0)
    assert s["standup_time"] == "hours to days"
    assert "100-150 mm sprayed concrete" in s["support"] and "light ribs" in s["support"]
    assert s["exceeds_unsupported_span"] is True


def test_orientation_table_foundations():
    # Ch 15, Table tab:rmr-orientation-adjustment, foundations, very unfavourable: -25
    r = core.call("rmr_orientation_adjust", {"rmr": 60, "joint_set_ratings": ["very_unfavourable"],
                                             "structure": "foundations"})
    assert r["adjusted_rmr"] == 35


@pytest.mark.parametrize("rmr,cls,span_lo,span_hi", [
    # Ch 15, Table tab:rmr-span-standup (class V is below 21)
    (90, "I", 15, 30), (70, "II", 10, 15), (50, "III", 5, 10), (30, "IV", 2.5, 5), (20, "V", 0, 2.5),
    (21, "IV", 2.5, 5), (41, "III", 5, 10),
])
def test_rmr_classes(rmr, cls, span_lo, span_hi):
    r = core.call("rmr_support_class", {"rmr": rmr})
    assert r["rmr_class"] == cls
    assert (r["max_span_min_m"], r["max_span_max_m"]) == (span_lo, span_hi)


def test_bolt_length():
    # Ch 15, sec:station-cavern-example: B = 16 m, L = 4.25 m or 4.8 m, the longer adopted;
    # fig:bolt-length-span caption: the relations cross at B = 12.9 m
    r = core.call("rmr_bolt_length", {"span_m": 16})
    assert r["l_linear_m"] == pytest.approx(4.25)
    assert r["l_proportional_m"] == pytest.approx(4.8)
    assert r["l_adopted_m"] == pytest.approx(4.8)
    assert r["crossing_span_m"] == pytest.approx(12.9, abs=0.05)
    # sec:rmr-support-design: the first is longer by two-thirds at 6 m, the second by a fifth at 18 m
    r6 = core.call("rmr_bolt_length", {"span_m": 6})
    assert r6["l_linear_m"] / r6["l_proportional_m"] == pytest.approx(5 / 3, rel=1e-6)
    r18 = core.call("rmr_bolt_length", {"span_m": 18})
    assert r18["l_proportional_m"] / r18["l_linear_m"] == pytest.approx(1.2, rel=1e-6)


# ---------------------------------------------------------------------------
# Q-system
# ---------------------------------------------------------------------------

def test_station_cavern_q():
    # Ch 15, sec:station-cavern-example: ESR 0.8, D_e roof 16/0.8 = 20, Q_wall 2.5 x 5 = 12.5, D_e wall
    # 6/0.8 = 7.5, maximum unsupported span 2(0.8)(5^0.4) = 3.0 m; bolt length read against the 16 m span
    r = core.call("q_support_dimensions", {"q": 5, "span_m": 16, "wall_height_m": 6, "excavation_type": STATION})
    assert r["esr"] == pytest.approx(0.8)
    assert r["de_roof_m"] == pytest.approx(20)
    assert r["q_wall"] == pytest.approx(12.5)
    assert r["de_wall_m"] == pytest.approx(7.5)
    assert r["span_max_m"] == pytest.approx(3.0, abs=0.05)
    assert r["exceeds_unsupported_span"] is True
    assert r["bolt_length_entry_m"] == pytest.approx(16)


def test_q_wall_rule():
    # Ch 15, sec:q-support-design: Q_wall = 5Q (Q > 10), 2.5Q (0.1 < Q < 10), Q (Q < 0.1)
    assert core.call("q_support_dimensions", {"q": 20, "span_m": 10, "esr": 1})["q_wall"] == pytest.approx(100)
    assert core.call("q_support_dimensions", {"q": 1, "span_m": 10, "esr": 1})["q_wall"] == pytest.approx(2.5)
    assert core.call("q_support_dimensions", {"q": 0.05, "span_m": 10, "esr": 1})["q_wall"] == pytest.approx(0.05)


def test_q_support_category():
    # Ch 15, Table tab:q-support-categories: category 5, fibre-reinforced sprayed concrete 9-12 cm + bolting
    # (the station roof); category 3, systematic bolting with 5-6 cm (the station walls)
    r = core.call("q_support_category_table", {"category": 5})
    assert (r["sprayed_concrete_min_cm"], r["sprayed_concrete_max_cm"]) == (9, 12)
    r = core.call("q_support_category_table", {"category": 3})
    assert (r["sprayed_concrete_min_cm"], r["sprayed_concrete_max_cm"]) == (5, 6)
    assert core.call("q_support_category_table", {"category": 7})["ribs"] == "RRS II"


# ---------------------------------------------------------------------------
# Rating uncertainty
# ---------------------------------------------------------------------------

def test_rating_uncertainty():
    # Ch 15, sec:case-study-and-the-influence-of-uncertainty and fig:rating-uncertainty:
    # RMR 55 +- 5 stays in Class III; 42 +- 5 crosses into Class IV
    r = core.call("empirical_rating_uncertainty", {"system": "rmr", "value": 55, "minus": 5, "plus": 5})
    assert r["class_changes"] is False and r["class_low"] == "III" and r["class_high"] == "III"
    r = core.call("empirical_rating_uncertainty", {"system": "rmr", "value": 42, "minus": 5, "plus": 5})
    assert r["class_changes"] is True and r["class_low"] == "IV"
    assert r["support_class_changes"] is True
    # fig:rating-uncertainty caption: Q = 5 +- 2 spans two quality classes; the car park range 0.009 to 43 spans
    # seven. Lines on Q = 5 +- 2: the lower bound "may shift into a heavier support category", so the Q tool does
    # not claim that the support changes
    r = core.call("empirical_rating_uncertainty", {"system": "q", "value": 5, "minus": 2, "plus": 2})
    assert r["classes_spanned"] == 2 and r["class_scale"] == "q_quality_class"
    assert r["support_class_changes"] is None
    assert any("re-read the Q chart" in n for n in r["notes"])
    r = core.call("empirical_rating_uncertainty", {"system": "q", "value": 0.009, "plus": 43 - 0.009})
    assert r["classes_spanned"] == 7


def test_rating_uncertainty_clipped_at_scale():
    # sec:case-study-and-the-influence-of-uncertainty: the +-10 per cent check; RMR 95 +- 10 % clips at 100
    # (RMR scale 0-100, tab:rmr-span-standup) and stays in Class I (81-100)
    r = core.call("empirical_rating_uncertainty", {"system": "rmr", "value": 95, "pct": 10})
    assert r["high"] == 100 and r["low"] == pytest.approx(85.5)
    assert r["class_low"] == r["class_high"] == "I"
    assert any("clipped at 100" in n for n in r["notes"])


def test_notes_at_book_limits():
    # sec:screening-brittle: CI "typically 0.4 to 0.6 of the UCS"; a fraction outside gets a note
    r = core.call("spalling_depth_martin", {"sigma1_mpa": 60, "sigma3_mpa": 11, "ucs_mpa": 224,
                                            "ci_low_fraction": 0.3})
    assert any("0.4 to 0.6" in n for n in r["notes"])
    # sec:q-support-design: the wall rule is open at Q = 10; lower branch 2.5Q taken, with a note
    r = core.call("q_support_dimensions", {"q": 10, "span_m": 10, "esr": 1})
    assert r["q_wall"] == pytest.approx(25)
    assert any("open at this value" in n for n in r["notes"])


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

def test_refusals():
    # sec:screening-brittle: not for weak, highly fractured or anisotropic rock masses
    with pytest.raises(core.ToolError, match="massive hard rock"):
        core.call("spalling_depth_martin", {"sigma1_mpa": 60, "sigma3_mpa": 11, "ucs_mpa": 224,
                                            "rock_mass": "highly_fractured"})
    with pytest.raises(core.ToolError, match="sigma3 exceeds"):
        core.call("spalling_depth_martin", {"sigma1_mpa": 11, "sigma3_mpa": 60, "ucs_mpa": 224})
    with pytest.raises(core.ToolError, match="ci_low"):
        core.call("spalling_depth_martin", {"sigma1_mpa": 60, "sigma3_mpa": 11, "ucs_mpa": 224,
                                            "ci_low_fraction": 0.7})
    # sec:mechanism-screening: each branch needs its own stress
    with pytest.raises(core.ToolError, match="vertical stress"):
        core.call("empirical_mechanism_screen", {"gsi": 20, "sigma_ci_mpa": 15, "sigma1_mpa": 10})
    with pytest.raises(core.ToolError, match="major stress"):
        core.call("empirical_mechanism_screen", {"gsi": 55, "sigma_ci_mpa": 200, "sigma_v_mpa": 10})
    # sec:screening-squeezing: p0 is the mean of three principal stresses; the strength must be given
    with pytest.raises(core.ToolError, match="three principal"):
        core.call("squeezing_strain_hm", {"sigma_cm_mpa": 10, "sigma1_mpa": 35})
    with pytest.raises(core.ToolError, match="contradicts"):
        core.call("squeezing_strain_hm", {"sigma_cm_mpa": 10, "p0_mpa": 35, "sigma1_mpa": 35, "sigma2_mpa": 25,
                                          "sigma3_mpa": 15})
    with pytest.raises(core.ToolError, match="rock mass strength"):
        core.call("squeezing_strain_hm", {"p0_mpa": 25})
    with pytest.raises(core.ToolError, match="mean in-situ stress"):
        core.call("squeezing_strain_hm", {"sigma_cm_mpa": 10})
    with pytest.raises(core.ToolError, match="not both"):
        core.call("squeezing_strain_hm", {"sigma_cm_mpa": 10, "sigma_ci_mpa": 72, "mi": 7, "gsi": 30, "p0_mpa": 25})
    with pytest.raises(core.ToolError, match="sigma1 >= sigma2"):
        core.call("squeezing_strain_hm", {"sigma_cm_mpa": 10, "sigma1_mpa": 15, "sigma2_mpa": 25, "sigma3_mpa": 35})
    # sec:rmr-support-design: bolt length relations for spans of 6 to 18 m only
    with pytest.raises(core.ToolError, match="6 to 18"):
        core.call("rmr_bolt_length", {"span_m": 25})
    # sec:screening-structural: squeezing, severe spalling and rockburst lie outside the charts' case base
    with pytest.raises(core.ToolError, match="case base"):
        core.call("rmr_support_class", {"rmr": 25, "ground_behaviour": "squeezing"})
    with pytest.raises(core.ToolError, match="rating alone"):
        core.call("q_support_dimensions", {"q": 5, "span_m": 16, "esr": 0.8, "ground_behaviour": "rockburst"})
    # sec:q-support-design: D_e needs the ESR; a temporary mine opening has a range 3-5
    with pytest.raises(core.ToolError, match="ESR"):
        core.call("q_support_dimensions", {"q": 5, "span_m": 16})
    with pytest.raises(core.ToolError, match="choose a value"):
        core.call("q_support_dimensions", {"q": 5, "span_m": 16, "excavation_type": "temporary_mine_opening"})
    # uncertainty: bounds must stay on the scales
    with pytest.raises(core.ToolError, match="exceeds the RMR scale"):
        core.call("empirical_rating_uncertainty", {"system": "rmr", "value": 105, "minus": 5, "plus": 5})
    with pytest.raises(core.ToolError, match="positive"):
        core.call("empirical_rating_uncertainty", {"system": "q", "value": 1, "minus": 2, "plus": 2})
    with pytest.raises(core.ToolError, match="give the uncertainty"):
        core.call("empirical_rating_uncertainty", {"system": "q", "value": 1})
    with pytest.raises(core.ToolError, match="not both"):
        core.call("empirical_rating_uncertainty", {"system": "q", "value": 1, "pct": 10, "plus": 1})
    # schema: RMR above 100, a Q category outside 1-9
    with pytest.raises(core.ToolError):
        core.call("rmr_support_class", {"rmr": 120})
    with pytest.raises(core.ToolError):
        core.call("q_support_category_table", {"category": 10})
