"""Chapter 21 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

POOR = dict(p0_mpa=16.9, a_m=4.75, nu=0.22, em_gpa=2.12, phi_deg=23.8, c_mpa=1.72, install_distance_m=3)
PEM = dict(gsi=30, gsi_sd=5, sci_mpa=72, sci_sd_mpa=10.8, mi=7, mi_sd=1, p0_mpa=16.9)


# --- characteristic values ---------------------------------------------------------------------------------------

def test_characteristic_point_and_averaged():
    # Ch 21, fig:characteristic-averaging caption: mean 30 deg, CoV 10 %, L = 10 lambda: fractiles 25.1 and 27.9 deg
    r = core.call("characteristic_value_fractile", {"mean": 30, "cov_pct": 10, "length_over_correlation": 10})
    assert r["point_value"] == pytest.approx(25.1, abs=0.05)
    assert r["averaged_value"] == pytest.approx(27.9, abs=0.05)
    # the same through the two lengths and through a standard deviation of 3 deg
    r2 = core.call("characteristic_value_fractile", {"mean": 30, "std_dev": 3, "averaging_length_m": 40,
                                                     "correlation_length_m": 4})
    assert r2["averaged_value"] == pytest.approx(27.9, abs=0.05)


def test_characteristic_gamma2_limits():
    # the book prints no equation for Gamma^2: the caption of fig:characteristic-averaging plots the variance ratio
    # for exponential correlation "after Baecher and Christian"; the form 2/r^2 (r - 1 + e^-r) is the figure script
    # f8.py's (Baecher and Christian 2003), confirmed at r = 10 by the printed 27.9 deg. Its limits: 1 for
    # L << lambda, 2/r (1 - 1/r) for r large.
    r = core.call("characteristic_value_fractile", {"mean": 30, "cov_pct": 10, "length_over_correlation": 1e-3})
    assert r["gamma2"] == pytest.approx(1.0, abs=1e-3)
    r = core.call("characteristic_value_fractile", {"mean": 30, "cov_pct": 10, "length_over_correlation": 100})
    assert r["gamma2"] == pytest.approx(2 / 100 * (1 - 1 / 100), rel=1e-6)


def test_characteristic_refusals():
    # sec:parameter-characterisation: averaging applied to a local mechanism is unconservative
    with pytest.raises(core.ToolError, match="local mechanism"):
        core.call("characteristic_value_fractile", {"mean": 30, "cov_pct": 10, "length_over_correlation": 10,
                                                    "local_mechanism": True})
    # cautious means on the safe side of the mean
    with pytest.raises(core.ToolError, match="safe side"):
        core.call("characteristic_value_fractile", {"mean": 30, "cov_pct": 10, "fractile_pct": 60})
    with pytest.raises(core.ToolError, match="both the averaging length"):
        core.call("characteristic_value_fractile", {"mean": 30, "cov_pct": 10, "averaging_length_m": 40})
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("characteristic_value_fractile", {"mean": 30})
    with pytest.raises(core.ToolError, match="not both"):
        core.call("characteristic_value_fractile", {"mean": 30, "cov_pct": 10, "length_over_correlation": 10,
                                                    "averaging_length_m": 40, "correlation_length_m": 4})


# --- Eurocode 7 framework and workflow (judgement) -----------------------------------------------------------------

def test_geotechnical_category():
    # Ch 21, fig:ec7-category-routes: diagonal cells GC1..GC3; a tunnel beneath a city is in the top cell
    for k in (1, 2, 3):
        assert core.call("design_geotechnical_category", {"consequence_class": k, "complexity_class": k})[
            "geotechnical_category"] == f"GC{k}"
    with pytest.raises(core.ToolError, match="off-diagonal"):
        core.call("design_geotechnical_category", {"consequence_class": 3, "complexity_class": 1})
    with pytest.raises(core.ToolError):
        core.call("design_geotechnical_category", {"consequence_class": 4, "complexity_class": 3})


@pytest.mark.parametrize("method,route", [
    # Ch 21, sec:limit-state-design-and-codes: the four routes and the chapters that map onto them
    ("closed_form", "calculation"), ("numerical", "calculation"), ("reliability_method", "calculation"),
    ("empirical_classification", "prescriptive measures"), ("pull_out_test", "testing"),
    ("trial_panel", "testing"), ("monitoring_and_updating", "observational method"),
])
def test_verification_route(method, route):
    assert core.call("design_verification_route", {"method": method})["route"] == route


def test_observational_method():
    # Ch 21, sec:design-philosophies-and-uncertainty: limits beforehand, timely monitoring, contingency ready
    ok = core.call("design_observational_method_check", {"limits_defined_in_advance": True,
                                                         "monitoring_detects_in_time": True, "contingency_ready": True})
    assert ok["admissible"] is True
    bad = core.call("design_observational_method_check", {"limits_defined_in_advance": True,
                                                          "monitoring_detects_in_time": False,
                                                          "contingency_ready": True})
    assert bad["verdict"] == "not_admissible" and len(bad["missing"]) == 1


def test_workflow_stages():
    # Ch 21, tab:workflow-stages and sec:design-workflow: shallow urban -> stages 1 and 4; deep -> 2 and 3
    r = core.call("design_workflow_stage", {"governing_concern": "surface_settlement"})
    assert r["governing_stages"] == [1, 4] and len(r["stages"]) == 5
    assert core.call("design_workflow_stage", {"governing_concern": "failure_mode_and_support_capacity"})[
        "governing_stages"] == [2, 3]
    # the failure-mode decision tree belongs to stage 2, the empirical trough to stage 4
    assert core.call("design_workflow_stage", {"activity": "failure_mode_decision_tree"})["stage"] == 2
    assert core.call("design_workflow_stage", {"activity": "empirical_settlement_trough"})["stage"] == 4


@pytest.mark.parametrize("condition,state", [
    # Ch 21, sec:limit-state-design-and-codes (paragraph "Limit states in underground works"): ultimate = collapse
    # (face instability, structural failure of the lining, global instability); serviceability = function
    # (convergence beyond the clearance envelope, settlement beyond a third-party limit, cracking beyond
    # watertightness requirements, leakage)
    ("face_instability", "ultimate"), ("lining_structural_failure", "ultimate"), ("global_instability", "ultimate"),
    ("convergence_beyond_clearance", "serviceability"), ("settlement_beyond_third_party_limit", "serviceability"),
    ("cracking_beyond_watertightness", "serviceability"), ("leakage", "serviceability"),
])
def test_limit_state_type(condition, state):
    assert core.call("design_limit_state_type", {"condition": condition})["limit_state"] == state


@pytest.mark.parametrize("purpose,method", [
    # Ch 21, Table tab:method-selection: purpose -> method
    ("concept_development", "empirical (RMR, Q)"),
    ("identifying_risks", "failure-mode decision tree and spalling relation"),
    ("deformation_assessment", "convergence-confinement method or empirical trough"),
    ("engineering_decision", "numerical"),
])
def test_method_for_purpose(purpose, method):
    r = core.call("design_method_for_purpose", {"purpose": purpose})
    assert r["method"] == method and r["limitation"]


def test_pareto_set():
    # derived by hand from the definition in sec:integrated-pareto (the book prints no candidate set): designs as
    # (concrete m3/m, displacement mm), both minimised. (12, 55) is dominated by (10, 50), (8, 70) by (8, 60).
    r = core.call("design_pareto_set", {"objectives": [[10, 50], [8, 60], [12, 55], [8, 70]]})
    assert r["pareto_indices"] == [0, 1] and r["dominated_indices"] == [2, 3]
    with pytest.raises(core.ToolError, match="same number"):
        core.call("design_pareto_set", {"objectives": [[10, 50], [8]]})


# --- reliability ---------------------------------------------------------------------------------------------------

def test_reliability_index_worked_example():
    # Ch 21, sec:reliability-support-uncertainty: beta = (0.236 - 0.200)/0.062 = 0.58, probability about 0.28
    r = core.call("reliability_index_normal", {"mean": 0.236, "std_dev": 0.062, "threshold": 0.200})
    assert r["beta"] == pytest.approx(0.58, abs=0.005)
    assert r["pf"] == pytest.approx(0.28, abs=0.005)


@pytest.mark.parametrize("beta,pf,tol", [
    # Ch 21, sec:reliability-analysis: beta 2 roughly 2 %, 3 about one in a thousand, 4 about three in 100 000
    (2, 0.02, 0.004), (3, 0.001, 0.0004), (4, 3e-5, 0.3e-5),
])
def test_beta_to_probability(beta, pf, tol):
    assert core.call("reliability_index_normal", {"beta": beta})["pf"] == pytest.approx(pf, abs=tol)


def test_reliability_refusal():
    with pytest.raises(core.ToolError, match="beta alone"):
        core.call("reliability_index_normal", {"mean": 0.236, "std_dev": 0.062})


def test_squeezing_pem_table():
    # Ch 21, Table tab:pem-squeezing (8 rows) and the text of sec:reliability-support-uncertainty
    r = core.call("reliability_squeezing_pem", PEM)
    printed = {(25, 61.2, 6): (2.48, 0.147, 9.3), (25, 61.2, 8): (2.94, 0.174, 6.6),
               (25, 82.8, 6): (3.36, 0.199, 5.1), (25, 82.8, 8): (3.98, 0.236, 3.6),
               (35, 61.2, 6): (3.77, 0.223, 4.0), (35, 61.2, 8): (4.37, 0.258, 3.0),
               (35, 82.8, 6): (5.10, 0.302, 2.2), (35, 82.8, 8): (5.91, 0.350, 1.6)}
    assert len(r["point_estimates"]) == 8
    for p in r["point_estimates"]:
        scm, ratio, strain = printed[(round(p["gsi"]), round(p["sci_mpa"], 1), round(p["mi"]))]
        assert p["sigma_cm_mpa"] == pytest.approx(scm, abs=0.005)
        assert p["ratio"] == pytest.approx(ratio, abs=0.0005)
        assert p["strain_pct"] == pytest.approx(strain, abs=0.05)
    # mean inputs: strength 3.9 MPa, ratio 0.23, strain 3.7 %, severe squeezing
    assert r["sigma_cm_mean_mpa"] == pytest.approx(3.9, abs=0.05)
    assert r["ratio_at_mean"] == pytest.approx(0.23, abs=0.005)
    assert r["strain_at_mean_pct"] == pytest.approx(3.7, abs=0.05)
    assert r["class_at_mean"] == "severe squeezing"
    # eight ratios: mean 0.236, sd 0.062; beta 0.58; probability about 0.28
    assert r["pem_ratio_mean"] == pytest.approx(0.236, abs=0.0005)
    assert r["pem_ratio_sd"] == pytest.approx(0.062, abs=0.0005)
    assert r["threshold_ratio"] == pytest.approx(0.200, abs=1e-9)
    assert r["beta"] == pytest.approx(0.58, abs=0.005)
    assert r["pf_normal"] == pytest.approx(0.28, abs=0.005)
    # sensitivity: changes 0.047, 0.035, 0.018; shares 59, 32, 9 per cent
    assert (r["delta_ratio_gsi"], r["delta_ratio_sci"], r["delta_ratio_mi"]) == pytest.approx((0.047, 0.035, 0.018),
                                                                                             abs=0.0005)
    assert (r["variance_share_gsi_pct"], r["variance_share_sci_pct"], r["variance_share_mi_pct"]) == pytest.approx(
        (59, 32, 9), abs=0.5)


def test_squeezing_pem_closure_and_monte_carlo():
    # Ch 21 text: closure 0.037 x 4.75 m = 176 mm; Monte Carlo 0.31, P(strain > 10 %) about 0.04,
    # 84th-percentile strain 6.5 % (about 310 mm); fig:squeezing-uncertainty: 2 x 10^5 samples, extreme ratio 0.141
    r = core.call("reliability_squeezing_pem", {**PEM, "radius_m": 4.75, "monte_carlo_samples": 200000})
    assert r["closure_at_mean_mm"] == pytest.approx(176, abs=0.5)
    # the book prints the Monte Carlo results as "about": tolerances allow for sampling, not only for rounding
    assert r["mc_pf"] == pytest.approx(0.31, abs=0.01)
    assert r["mc_p_strain_over_10"] == pytest.approx(0.04, abs=0.01)
    assert r["mc_strain_84th_pct"] == pytest.approx(6.5, abs=0.1)
    assert r["mc_closure_84th_mm"] == pytest.approx(310, abs=5)
    r10 = core.call("reliability_squeezing_pem", {**PEM, "threshold_strain_pct": 10})
    assert r10["threshold_ratio"] == pytest.approx(0.141, abs=0.0005)


def test_squeezing_deterministic_without_spreads():
    # Ch 21 sec:reliability-support-uncertainty: at the mean values strain 3.7 %, closure 0.037 x 4.75 m = 176 mm;
    # without spreads no reliability index is returned
    r = core.call("reliability_squeezing_pem", {"gsi": 30, "sci_mpa": 72, "mi": 7, "p0_mpa": 16.9, "radius_m": 4.75})
    assert r["strain_at_mean_pct"] == pytest.approx(3.7, abs=0.05)
    assert r["closure_at_mean_mm"] == pytest.approx(176, abs=0.5)
    assert r["beta"] is None and r["pf_normal"] is None


def test_squeezing_pem_refusal():
    # a spread of 15 points on GSI 10 puts a point estimate at a negative GSI
    with pytest.raises(core.ToolError, match="point estimate"):
        core.call("reliability_squeezing_pem", {**PEM, "gsi": 10, "gsi_sd": 15})


# --- integrating methods -------------------------------------------------------------------------------------------

def test_empirical_shell_overload():
    # Ch 21, sec:complementarity-and-uncertainty and fig:empirical-vs-ccm: 90 mm shell of 35 MPa (E_c 30 GPa) at
    # 3 m: capacity 0.66 MPa, unyielding demand 1.66 MPa (about 1.7), loaded to about two and a half times capacity.
    # nu_c = 0.2 for the shell is not printed in the book; it is the figure script's value (f8.py empirical_vs_ccm,
    # ccm.support_ring(4.75, 0.09, 35, 30, 0.2)). With 0.25 the demand is 1.667 MPa, also consistent with the print.
    r = core.call("design_support_overload_check", {**POOR, "t_m": 0.09, "fcc_mpa": 35, "ec_gpa": 30, "nu_c": 0.2})
    assert r["psm_mpa"] == pytest.approx(0.66, abs=0.005)
    assert r["elastic_demand_mpa"] == pytest.approx(1.66, abs=0.005)
    assert r["demand_over_capacity"] == pytest.approx(2.5, abs=0.05)
    assert r["yields"] is True
    # u_max 126.9 mm is 2.7 per cent of the radius
    assert r["u_max_mm"] / 4750 * 100 == pytest.approx(2.7, abs=0.05)


def test_lining_on_same_curve():
    # Ch 21, fig:empirical-vs-ccm and tab:integrated-ccm-results: the 0.5 m lining, p_eq 2.27 MPa, FoS 2.8;
    # lining sigma_cc 60 MPa, E_c 40 GPa, nu_c 0.25 printed in Ch 16 tab:ccm-worked-example (passed explicitly)
    r = core.call("design_support_overload_check", {**POOR, "t_m": 0.5, "fcc_mpa": 60, "ec_gpa": 40, "nu_c": 0.25})
    assert r["p_eq_mpa"] == pytest.approx(2.27, abs=0.005)
    assert r["fos"] == pytest.approx(2.8, abs=0.05)
    assert r["us0_mm"] == pytest.approx(62.0, abs=0.05)
    assert r["yields"] is False


def test_shell_thickness_in_mm_refused():
    with pytest.raises(core.ToolError, match="mm rather than m"):
        core.call("design_support_overload_check", {**POOR, "t_m": 90, "fcc_mpa": 35, "ec_gpa": 30})


def test_overload_unstable_ground_refused():
    # c = 0: the plastic radius at zero support pressure is unbounded, so no elastic demand exists
    with pytest.raises(core.ToolError, match="unstable"):
        core.call("design_support_overload_check", {**POOR, "c_mpa": 0, "t_m": 0.09, "fcc_mpa": 35, "ec_gpa": 30})


def test_thin_ring_note():
    # Ch 16 sec:scc-and-ldp: thin-ring forms within 10 per cent of the thick-cylinder ones at t_c/a ~ 0.1;
    # a note is added well above that (the 0.5 m lining, t/a = 0.105, gets none)
    thick = core.call("design_support_overload_check", {**POOR, "t_m": 0.9, "fcc_mpa": 60, "ec_gpa": 40})
    assert any("thin-ring" in n for n in thick["notes"])
    ref = core.call("design_support_overload_check", {**POOR, "t_m": 0.5, "fcc_mpa": 60, "ec_gpa": 40})
    assert not any("thin-ring" in n for n in ref["notes"])


def test_ring_thickness_for_fos():
    # Ch 21, tab:integrated-ccm-results and sec:complementarity-and-uncertainty: the 0.5 m lining of Chapter 16
    # (sigma_cc 60 MPa, E_c 40 GPa, nu_c 0.25, Ch 16 tab:ccm-worked-example) installed at L = 3 m has FoS 2.8; the
    # fig:controlled-deformation caption marks that design with a circle but does not print 0.5 m. The rounded target
    # 2.8 gives t = 0.504 m (the true FoS of the 0.5 m lining is 2.78).
    r = core.call("design_ring_thickness_for_fos", {**POOR, "target_fos": 2.8, "fcc_mpa": 60, "ec_gpa": 40,
                                                    "nu_c": 0.25})
    assert r["t_m"] == pytest.approx(0.5, abs=0.01)
    # sec:controlled-deformation-lever: a larger installation distance lowers the pressure and the thickness
    far = core.call("design_ring_thickness_for_fos", {**POOR, "install_distance_m": 6, "target_fos": 2.8,
                                                      "fcc_mpa": 60, "ec_gpa": 40})
    assert far["t_m"] < r["t_m"] and far["p_eq_mpa"] < r["p_eq_mpa"] and far["u_eq_mm"] > r["u_eq_mm"]
    # concrete per metre: the caption names it but prints no formula; it is the annulus area of a ring of inner
    # radius a and thickness t, pi((a + t)^2 - a^2), as in f8.py (a consistency check, not a printed value)
    assert r["concrete_m3_per_m"] == pytest.approx(math.pi * ((4.75 + r["t_m"]) ** 2 - 4.75 ** 2), rel=1e-9)


def test_ring_thickness_refusal():
    with pytest.raises(core.ToolError, match="thicker than a/4"):
        core.call("design_ring_thickness_for_fos", {**POOR, "target_fos": 8, "fcc_mpa": 60, "ec_gpa": 40})
    # installed 30 m behind the face the ground has nearly come to rest: any ring keeps FoS 2.8
    with pytest.raises(core.ToolError, match="come to rest"):
        core.call("design_ring_thickness_for_fos", {**POOR, "install_distance_m": 30, "target_fos": 2.8,
                                                    "fcc_mpa": 60, "ec_gpa": 40})


# --- Bayesian updating ---------------------------------------------------------------------------------------------

def test_bayes_modulus():
    # Ch 21, fig:bayesian-update caption: prior 2.12 +/- 0.60 GPa, observation 1.50 +/- 0.40 GPa -> 1.69 +/- 0.33 GPa
    r = core.call("bayes_normal_update", {"prior_mean": 2.12, "prior_sd": 0.60, "observations": [1.50],
                                          "observation_sd": [0.40]})
    assert r["posterior_mean"] == pytest.approx(1.69, abs=0.005)
    assert r["posterior_sd"] == pytest.approx(0.33, abs=0.005)


def test_bayes_spread_after_n():
    # Ch 21, fig:bayesian-update caption: sigma_n/sigma_0 = (1 + n sigma_0^2/sigma_z^2)^-1/2 (derived for n = 4,
    # sigma_z/sigma_0 = 0.5 from that equation: (1 + 16)^-1/2)
    r = core.call("bayes_normal_update", {"prior_mean": 2.12, "prior_sd": 0.60, "observations": [1.5, 1.6, 1.4, 1.7],
                                          "observation_sd": [0.30]})
    assert r["spread_ratio"] == pytest.approx((1 + 4 / 0.25) ** -0.5, rel=1e-9)
    assert len(r["steps"]) == 4


def test_bayes_refusal():
    with pytest.raises(core.ToolError, match="standard deviations"):
        core.call("bayes_normal_update", {"prior_mean": 2.12, "prior_sd": 0.6, "observations": [1.5, 1.6],
                                          "observation_sd": [0.4, 0.4, 0.4]})


def test_value_of_information():
    # derived by hand from the procedure of sec:value-of-observation (the book prints no number): states good/poor
    # with prior 0.7/0.3; light support costs 100/400, heavy 250/250; a probe right 80 % of the time.
    # Prior: light, 190. With the probe: 0.62 x 129.03 (light) + 0.38 x 250 (heavy) = 175. EVOI = 15.
    a = {"prior": [0.7, 0.3], "costs": [[100, 400], [250, 250]], "likelihood": [[0.8, 0.2], [0.2, 0.8]]}
    r = core.call("bayes_value_of_information", {**a, "measurement_cost": 10})
    assert r["expected_cost_prior"] == pytest.approx(190)
    assert r["expected_cost_with_measurement"] == pytest.approx(175)
    assert r["evoi"] == pytest.approx(15)
    assert r["decision_by_outcome"] == [0, 1] and r["worth_taking"] is True
    # a measurement whose outcomes never change the decision is worth nothing (sec:value-of-observation)
    r0 = core.call("bayes_value_of_information", {"prior": [0.7, 0.3], "costs": [[100, 400], [120, 120]],
                                                  "likelihood": [[0.6, 0.4], [0.4, 0.6]]})
    assert r0["evoi"] == pytest.approx(0) and r0["decision_by_outcome"] == [1, 1]


def test_value_of_information_refusals():
    with pytest.raises(core.ToolError, match="sum to"):
        core.call("bayes_value_of_information", {"prior": [0.7, 0.4], "costs": [[1, 2], [2, 1]],
                                                 "likelihood": [[1, 0], [0, 1]]})
    with pytest.raises(core.ToolError, match="each column"):
        core.call("bayes_value_of_information", {"prior": [0.7, 0.3], "costs": [[1, 2], [2, 1]],
                                                 "likelihood": [[0.8, 0.8], [0.1, 0.1]]})
    with pytest.raises(core.ToolError, match="costs must have"):
        core.call("bayes_value_of_information", {"prior": [0.7, 0.3], "costs": [[1, 2, 3], [2, 1, 3]],
                                                 "likelihood": [[1, 0], [0, 1]]})
    with pytest.raises(core.ToolError, match="likelihood must have"):
        core.call("bayes_value_of_information", {"prior": [0.7, 0.3], "costs": [[1, 2], [2, 1]],
                                                 "likelihood": [[1, 0, 0], [0, 1, 1]]})
