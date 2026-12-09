"""Chapter 21: reliability, optimisation and integrated design.

Characteristic values with and without spatial averaging, the reliability index of a normal performance function,
the point estimate method applied to the squeezing screen, the overload of an empirical shell on the ground reaction
curve, support timing as a design lever, Bayesian updating and the value of an observation, and the categorical
choices the chapter teaches (Geotechnical Category, verification route, observational method, governing stages of
the five-stage workflow).

The calculations follow the figure script tools/figs/f8.py (characteristic_value, squeezing_uncertainty,
empirical_vs_ccm, controlled_deformation, bayesian_update), reimplemented here; the convergence--confinement parts
reuse geo_platform.ccm, the same code as Chapter 16 and the companion application.
"""

from __future__ import annotations

import math

import numpy as np

from ... import ccm
from ..._lazy import lazy
from ..core import ToolError, tool

brentq = lazy("scipy.optimize", "brentq")
ndtr = lazy("scipy.special", "ndtr")      # standard normal CDF
ndtri = lazy("scipy.special", "ndtri")    # its inverse

Z05 = 1.645                                     # standard normal deviate of the 5 per cent fractile (as printed)

GROUND = {
    "p0_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "far-field hydrostatic stress p0 (MPa), not kPa"},
    "a_m": {"type": "number", "exclusiveMinimum": 0, "description": "tunnel RADIUS a (m), not the diameter"},
    "nu": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5, "description": "Poisson's ratio of the rock mass"},
    "em_gpa": {"type": "number", "exclusiveMinimum": 0, "description": "rock mass modulus E_m (GPa)"},
    "phi_deg": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 70, "description": "rock mass friction angle (deg)"},
    "c_mpa": {"type": "number", "minimum": 0, "description": "rock mass cohesion c (MPa), not kPa"},
    "install_distance_m": {"type": "number", "minimum": 0,
                           "description": "distance behind the face at which the support is installed (m)"},
}
RING = {
    "fcc_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "concrete compressive strength (MPa)"},
    "ec_gpa": {"type": "number", "exclusiveMinimum": 0, "description": "concrete modulus E_c (GPa)"},
    "nu_c": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "default": 0.25,
             "description": "Poisson's ratio of the concrete"},
}


def _ground(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa) -> ccm.Ground:
    return ccm.Ground(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa)


def _thin_ring_note(t_m: float, a_m: float) -> list[str]:
    """Ch 16 (sec:scc-and-ldp): the thin-ring forms differ from the thick-cylinder expressions by less than 10 per
    cent at t_c/a ~ 0.1. The book's own 0.5 m lining (t/a = 0.105) counts as ~0.1, hence the 0.11 cut."""
    if t_m / a_m > 0.11:
        return [f"t/a = {t_m / a_m:.2f} is above 0.1: Chapter 16 bounds the thin-ring error at under 10 per cent "
                "only at t/a ~ 0.1, and it grows with t/a; check against the thick-cylinder expressions "
                "(sec:grc-scc-appendix)"]
    return []


# ---------------------------------------------------------------------------
# Characteristic values
# ---------------------------------------------------------------------------


def _gamma2(r: float) -> float:
    """Variance ratio for exponential correlation averaged over L/lambda = r (Baecher and Christian 2003)."""
    if r < 1e-6:
        return 1.0
    return 2.0 / r ** 2 * (r - 1.0 + math.exp(-r))


@tool("characteristic_value_fractile", chapters="21", book_ref="sec:parameter-characterisation",
      summary="Characteristic (5 per cent fractile) value of a ground parameter, as a point value and spatially averaged",
      params={"mean": {"type": "number", "description": "mean of the parameter, in its own unit (e.g. degrees)"},
              "cov_pct": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "coefficient of variation in PER CENT (10 for 10 %, not 0.10); give this "
                                         "or std_dev"},
              "std_dev": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "standard deviation, same unit as the mean; give this or cov_pct"},
              "fractile_pct": {"type": "number", "exclusiveMinimum": 0, "default": 5.0,
                               "description": "fractile in per cent on the unfavourable side (5 = the convention)"},
              "unfavourable_when": {"type": "string", "enum": ["low", "high"], "default": "low",
                                    "description": "low for a strength or stiffness, high for a load-like parameter"},
              "length_over_correlation": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                          "description": "averaging length over correlation length L/lambda (-), "
                                                         "lambda as in rho(tau) = exp(-|tau|/lambda); or give both "
                                                         "lengths below"},
              "averaging_length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                     "description": "length of the failure surface the mechanism averages over (m)"},
              "correlation_length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                       "description": "correlation length lambda of the parameter (m), lambda in "
                                                      "rho(tau) = exp(-|tau|/lambda); NOT Vanmarcke's scale of "
                                                      "fluctuation, which is 2 lambda for this model"},
              "local_mechanism": {"type": "boolean", "default": False,
                                  "description": "true if the mechanism is local and samples a single zone"}},
      returns={"std_dev": "standard deviation of the point value", "point_value": "fractile of the point value",
               "gamma2": "variance ratio Gamma^2 of the average (-), 1 without averaging",
               "std_dev_averaged": "standard deviation of the spatial average",
               "averaged_value": "fractile of the spatial average (null without averaging)",
               "z": "standard normal deviate used (-)"})
def characteristic_value_fractile(mean, cov_pct=None, std_dev=None, fractile_pct=5.0, unfavourable_when="low",
                                  length_over_correlation=None, averaging_length_m=None, correlation_length_m=None,
                                  local_mechanism=False):
    """Characteristic value as a cautious fractile of a normal parameter (Chapter 21): x_k = mean -/+ z sd, z = 1.645
    for 5 per cent. With spatial averaging over a surface L long, the variance falls by Gamma^2 = 2/r^2 (r - 1 + e^-r),
    r = L/lambda, for exponential correlation rho = exp(-|tau|/lambda) (Baecher and Christian 2003, the function the
    book plots in fig:characteristic-averaging; the book prints no equation for it), and the fractile of the average
    is closer to the mean. Averaging applies to
    a large mechanism only; applied to a local mechanism, which samples one zone, it is unconservative. The 5 per cent
    fractile is a convention, not part of the Eurocode 7 definition."""
    if (cov_pct is None) == (std_dev is None):
        raise ToolError("give the spread as exactly one of cov_pct (per cent) or std_dev")
    if fractile_pct >= 50:
        raise ToolError(f"a {fractile_pct:g} per cent fractile is not on the safe side of the mean; the characteristic "
                        "value is a cautious estimate (Eurocode 7)")
    notes = []
    sd = std_dev if std_dev is not None else abs(mean) * cov_pct / 100.0
    if cov_pct is not None and cov_pct < 1.0:
        notes.append(f"cov_pct = {cov_pct:g} per cent is far below published ranges (5 to 40 per cent); "
                     "check that a fraction was not given for a percentage")
    z = Z05 if abs(fractile_pct - 5.0) < 1e-9 else float(-ndtri(fractile_pct / 100.0))
    sign = -1.0 if unfavourable_when == "low" else 1.0
    lengths = (averaging_length_m, correlation_length_m)
    if length_over_correlation is not None and any(v is not None for v in lengths):
        raise ToolError("give L/lambda or the two lengths, not both")
    if (averaging_length_m is None) != (correlation_length_m is None):
        raise ToolError("spatial averaging needs both the averaging length and the correlation length")
    r = length_over_correlation if length_over_correlation is not None else (
        averaging_length_m / correlation_length_m if averaging_length_m is not None else None)
    out = {"std_dev": sd, "point_value": mean + sign * z * sd, "gamma2": 1.0, "std_dev_averaged": sd,
           "averaged_value": None, "z": z, "notes": notes}
    if r is not None:
        if local_mechanism:
            raise ToolError("spatial averaging applied to a local mechanism is unconservative: a local mechanism "
                            "samples one zone, so the point value (or a local minimum) is the relevant one")
        g2 = _gamma2(r)
        sda = sd * math.sqrt(g2)
        out.update(gamma2=g2, std_dev_averaged=sda, averaged_value=mean + sign * z * sda, length_over_correlation=r)
        if r < 1:
            notes.append("the averaging length is shorter than the correlation length: little variance reduction")
    elif local_mechanism:
        notes.append("local mechanism: the point value applies, or a local minimum")
    return out


# ---------------------------------------------------------------------------
# Eurocode 7 framework (judgement)
# ---------------------------------------------------------------------------


@tool("design_geotechnical_category", chapters="21",book_ref="fig:ec7-category-routes",
      summary="Geotechnical Category (second-generation Eurocode 7) from consequence class and complexity class",
      params={"consequence_class": {"type": "integer", "minimum": 1, "maximum": 3,
                                    "description": "consequence class CC of the structure, 1 to 3"},
              "complexity_class": {"type": "integer", "minimum": 1, "maximum": 3,
                                   "description": "geotechnical complexity class GCC, 1 to 3; it rises with the "
                                                  "uncertainty and variability of the ground, its sensitivity to "
                                                  "water and the degree of ground-structure interaction"}},
      returns={"geotechnical_category": "GC1, GC2 or GC3", "routes": "the four verification routes"})
def design_geotechnical_category(consequence_class, complexity_class):
    """Geotechnical Category of the second-generation Eurocode 7 (Chapter 21, fig:ec7-category-routes). The category
    rises with the consequence class and the geotechnical complexity class and grades the reliability measures (extent
    of investigation, verification, supervision, monitoring). The book draws the diagonal cells (CC1/GCC1 = GC1,
    CC2/GCC2 = GC2, CC3/GCC3 = GC3); the off-diagonal cells follow the code's table, which the book does not reproduce.
    A tunnel beneath a city, in variable ground below the water table, sits at CC3 and GCC3."""
    if consequence_class != complexity_class:
        raise ToolError(f"CC{consequence_class} with GCC{complexity_class} is an off-diagonal cell: it follows the "
                        "table of EN 1997-1 (and national choice), which the book does not reproduce; consult the code")
    return {"geotechnical_category": f"GC{consequence_class}",
            "routes": ["calculation", "prescriptive measures", "testing", "observational method"],
            "notes": ["the target reliability attached to each consequence class is a national choice"]}


_ROUTES = {
    "closed_form": "calculation", "numerical": "calculation", "partial_factors": "calculation",
    "reliability_method": "calculation",
    "empirical_classification": "prescriptive measures",
    "pull_out_test": "testing", "trial_panel": "testing",
    "monitoring_and_updating": "observational method",
}


@tool("design_verification_route", chapters="21", book_ref="sec:limit-state-design-and-codes",
      summary="Which of the four Eurocode 7 verification routes a design method of the book follows",
      params={"method": {"type": "string", "enum": list(_ROUTES),
                         "description": "closed_form (convergence-confinement, Kirsch), numerical (continuum model), "
                                        "partial_factors, reliability_method, empirical_classification (RMR, Q "
                                        "support charts), pull_out_test, trial_panel, monitoring_and_updating"}},
      returns={"route": "calculation, prescriptive measures, testing or observational method"})
def design_verification_route(method):
    """Maps a method onto the route of verification of the second-generation Eurocode 7 (Chapter 21): calculation
    (partial factors or a reliability method; closed-form and numerical analyses), prescriptive measures (the empirical
    systems, provided their case base matches the project), testing (pull-out tests, trial panels) and the observational
    method (monitoring and updating)."""
    route = _ROUTES[method]
    notes = ["the case base of the empirical system must match the project"] if route == "prescriptive measures" else []
    return {"route": route, "notes": notes}


@tool("design_observational_method_check", chapters="21", book_ref="sec:design-philosophies-and-uncertainty",
      summary="Whether the observational method is admissible: the three conditions Eurocode 7 sets",
      params={"limits_defined_in_advance": {"type": "boolean",
                                            "description": "acceptable limits of behaviour are defined beforehand"},
              "monitoring_detects_in_time": {"type": "boolean",
                                             "description": "monitoring can detect a departure in time to act"},
              "contingency_ready": {"type": "boolean",
                                    "description": "contingency measures are prepared and can be implemented at "
                                                   "that point"}},
      returns={"admissible": "true if all three conditions hold", "missing": "conditions not satisfied"})
def design_observational_method_check(limits_defined_in_advance, monitoring_detects_in_time, contingency_ready):
    """Observational method (Chapter 21, Eurocode 7): a most probable parameter set, acceptable limits of behaviour
    defined in advance, monitoring capable of detecting a departure in time, and contingency measures that can be
    implemented at that point. All three conditions must hold."""
    cond = {"limits defined in advance": limits_defined_in_advance,
            "monitoring detects departure in time": monitoring_detects_in_time,
            "contingency measures ready to implement": contingency_ready}
    missing = [k for k, v in cond.items() if not v]
    return {"admissible": not missing, "verdict": "admissible" if not missing else "not_admissible",
            "missing": missing}


_STAGES = ["site investigation", "empirical design", "analytical design", "numerical modelling", "integration"]
_ACTIVITY = {
    "ground_model_and_parameters": 1, "rmr_q_gsi_logging": 1,
    "stand_up_time": 2, "q_system_support": 2, "failure_mode_decision_tree": 2, "spalling_relation": 2,
    "kirsch_stresses": 3, "hoek_brown_parameters": 3, "convergence_confinement": 3,
    "empirical_settlement_trough": 4, "finite_element_model": 4, "continuum_analysis": 4,
    "compare_results_review_assumptions": 5,
}
_CONCERN = {
    "surface_settlement": ([1, 4], "empirical trough and finite element model"),
    "failure_mode_and_support_capacity": ([2, 3], "failure-mode decision tree, RMR and Q support, "
                                                  "convergence-confinement method"),
}


@tool("design_workflow_stage", chapters="21", book_ref="sec:design-workflow",
      summary="The five-stage design workflow: the stage of an activity, and the stages that govern a project",
      params={"activity": {"type": "string", "enum": list(_ACTIVITY), "default": None,
                           "description": "an activity whose stage is wanted"},
              "governing_concern": {"type": "string", "enum": list(_CONCERN), "default": None,
                                    "description": "surface_settlement (shallow urban tunnel beneath buildings) or "
                                                   "failure_mode_and_support_capacity (deep rock under high stress)"}},
      returns={"stages": "the five stages in order", "stage": "stage number of the activity",
               "governing_stages": "stage numbers that govern", "governing_stages_label": "e.g. 1_and_4",
               "deciding_tools": "the deciding tools"})
def design_workflow_stage(activity=None, governing_concern=None):
    """Five-stage workflow of Chapter 21 (tab:workflow-stages): site investigation, empirical design, analytical
    design, numerical modelling, integration. A sequence of dependence, not a timetable. The sequence is the same for
    every project; the governing stage follows the engineering problem: surface settlement (shallow urban alignment)
    makes stages 1 and 4 govern; failure mode and support capacity (deep scheme under high stress) make stages 2 and 3
    govern."""
    out = {"stages": [f"{i + 1}. {s}" for i, s in enumerate(_STAGES)], "notes": []}
    if activity is not None:
        n = _ACTIVITY[activity]
        out.update(stage=n, stage_name=_STAGES[n - 1])
        if activity == "convergence_confinement":
            out["notes"].append("on a near-circular tunnel in a near-hydrostatic field it also discharges stage 4 as "
                                "analytical verification (the deep scheme)")
    if governing_concern is not None:
        st, tools = _CONCERN[governing_concern]
        out.update(governing_stages=st, governing_stages_label="_and_".join(str(s) for s in st), deciding_tools=tools)
    return out


_LIMIT_STATES = {
    "face_instability": "ultimate", "lining_structural_failure": "ultimate", "global_instability": "ultimate",
    "convergence_beyond_clearance": "serviceability", "settlement_beyond_third_party_limit": "serviceability",
    "cracking_beyond_watertightness": "serviceability", "leakage": "serviceability",
}


@tool("design_limit_state_type", chapters="21", book_ref="sec:limit-state-design-and-codes",
      summary="Whether a condition of an underground work is an ultimate or a serviceability limit state",
      params={"condition": {"type": "string", "enum": list(_LIMIT_STATES),
                            "description": "face_instability, lining_structural_failure (structural failure of the "
                                           "lining), global_instability, convergence_beyond_clearance (beyond the "
                                           "clearance envelope), settlement_beyond_third_party_limit, "
                                           "cracking_beyond_watertightness (cracking beyond the watertightness "
                                           "requirement), leakage"}},
      returns={"limit_state": "ultimate or serviceability", "concerns": "collapse or function"})
def design_limit_state_type(condition):
    """Limit states in underground works (Chapter 21): ultimate limit states concern collapse (face instability,
    structural failure of the lining, global instability); serviceability limit states concern function (convergence
    beyond the clearance envelope, settlement beyond a third-party limit, cracking beyond watertightness requirements,
    leakage). In urban tunnelling the serviceability states usually govern, by a wide margin."""
    ls = _LIMIT_STATES[condition]
    return {"limit_state": ls, "concerns": "collapse" if ls == "ultimate" else "function",
            "notes": ["in urban tunnelling the serviceability limit states usually govern"]}


_PURPOSE = {
    "concept_development": ("empirical (RMR, Q)", "quick; requires minimal data; gives preliminary support",
                            "assumes structurally controlled failure; no stress-strain detail"),
    "identifying_risks": ("failure-mode decision tree and spalling relation",
                          "classifies failure mode; separates stress-induced, gravity-driven and squeezing behaviour",
                          "qualitative; gives no factor of safety"),
    "deformation_assessment": ("convergence-confinement method or empirical trough",
                               "gives a displacement estimate and a factor of safety; fast parametric studies",
                               "circular geometry, hydrostatic stress, simplified ground"),
    "engineering_decision": ("numerical", "handles real geometry, layered ground, staged construction and lining "
                                          "forces",
                             "requires validated parameters; mesh and boundary sensitivity; time-consuming"),
}


@tool("design_method_for_purpose", chapters="21", book_ref="tab:method-selection",
      summary="Which method of the design sequence serves a purpose, with its strength and limitation",
      params={"purpose": {"type": "string", "enum": list(_PURPOSE),
                          "description": "concept_development (preliminary support class), identifying_risks "
                                         "(which failure mode: stress-induced, gravity-driven or squeezing), "
                                         "deformation_assessment (displacement and factor of safety), "
                                         "engineering_decision (real geometry, layering, staging, lining forces)"}},
      returns={"method": "the method the book assigns to the purpose", "strength": "its strength",
               "limitation": "its limitation"})
def design_method_for_purpose(purpose):
    """Method selection of Chapter 21 (tab:method-selection): concept development -> empirical (RMR, Q); identifying
    risks -> failure-mode decision tree and spalling relation; deformation assessment -> convergence-confinement method
    or empirical trough; engineering decision -> numerical. The methods are used together, not as alternatives, and
    disagreement among them shows where an assumption has broken down."""
    m, s, lim = _PURPOSE[purpose]
    return {"method": m, "strength": s, "limitation": lim,
            "notes": ["the methods are used together and not as alternatives"]}


@tool("design_pareto_set", chapters="21", book_ref="sec:integrated-pareto",
      summary="Pareto set of candidate designs: those no objective of which can be improved without worsening another",
      params={"objectives": {"type": "array", "minItems": 1, "maxItems": 60,
                             "items": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 10},
                             "description": "one row per candidate design, one column per objective, ALL to be "
                                            "minimised (e.g. concrete m3/m, cost, displacement mm); negate an "
                                            "objective to be maximised, such as a factor of safety"}},
      returns={"pareto_indices": "indices of the non-dominated designs (0-based)",
               "dominated_indices": "indices of the inferior designs", "dominated_by": "for each inferior design, "
                                                                                       "one design that dominates it"})
def design_pareto_set(objectives):
    """Pareto trade-offs (Chapter 21, sec:integrated-pareto): the Pareto set holds the designs for which no objective
    can be improved without worsening another; a design dominated by another (no worse in every objective, better in
    one) is inferior and can be discarded. A choice within the set trades one objective against another and needs
    judgement, so the set is reported rather than a single optimum. Constraints (FoS, clearance) are checked first."""
    if len({len(row) for row in objectives}) != 1:
        raise ToolError("every design must give the same number of objectives")
    x = np.asarray(objectives, float)
    n = len(x)
    by = {}
    for i in range(n):
        for j in range(n):
            if i != j and np.all(x[j] <= x[i]) and np.any(x[j] < x[i]):
                by[i] = j
                break
    front = [i for i in range(n) if i not in by]
    notes = ["all objectives are minimised; a choice within the Pareto set requires judgement"]
    if len(front) == 1 and n > 1:
        notes.append("one design dominates the others: there is no trade-off among these candidates")
    return {"pareto_indices": front, "dominated_indices": sorted(by),
            "dominated_by": [{"design": i, "by": by[i]} for i in sorted(by)], "notes": notes}


# ---------------------------------------------------------------------------
# Reliability
# ---------------------------------------------------------------------------


@tool("reliability_index_normal", chapters="21", book_ref="sec:reliability-analysis",
      summary="Reliability index beta and probability of failure for a normal performance quantity, or beta <-> P_f",
      params={"mean": {"type": "number", "default": None, "description": "mean of the performance quantity"},
              "std_dev": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "standard deviation, same unit as the mean"},
              "threshold": {"type": "number", "default": None,
                            "description": "limit value of the quantity (0 for capacity minus demand)"},
              "failure_side": {"type": "string", "enum": ["below", "above"], "default": "below",
                               "description": "unsatisfactory when the quantity falls below (or rises above) the "
                                              "threshold"},
              "beta": {"type": "number", "default": None,
                       "description": "a reliability index to convert to a probability (instead of mean, sd)"},
              "probability": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "default": None,
                              "description": "a probability of failure to convert to beta (a fraction, not %)"}},
      returns={"beta": "reliability index (-)", "pf": "probability of unsatisfactory performance (fraction)",
               "one_in": "1/pf"})
def reliability_index_normal(mean=None, std_dev=None, threshold=None, failure_side="below", beta=None,
                             probability=None):
    """Reliability index (Chapter 21): the number of standard deviations between the mean of the performance quantity
    and its limit, beta = (mean - threshold)/sd (failure below), and for a normal quantity P_f = Phi(-beta): beta 2 is
    about 2 per cent, 3 about one in a thousand, 4 about three in a hundred thousand. The probability is notional and
    comparative, not a frequency. Give mean, std_dev and threshold, or beta alone, or probability alone."""
    given = [mean is not None and std_dev is not None and threshold is not None, beta is not None,
             probability is not None]
    if sum(given) != 1:
        raise ToolError("give mean, std_dev and threshold together, or beta alone, or probability alone")
    if given[0]:
        beta = (mean - threshold) / std_dev if failure_side == "below" else (threshold - mean) / std_dev
    elif given[2]:
        beta = float(-ndtri(probability))
    pf = float(ndtr(-beta))
    notes = ["beta < 0: the mean already lies on the unsatisfactory side"] if beta < 0 else []
    return {"beta": beta, "pf": pf, "one_in": 1.0 / pf if pf > 0 else None, "notes": notes}


def _scm_hm(gsi, sci, mi):
    """Rock mass strength of Hoek and Marinos (2000), as printed in Chapter 15 (sec:screening-squeezing)."""
    return 0.0034 * mi ** 0.8 * sci * (1.029 + 0.025 * np.exp(-0.1 * mi)) ** gsi


def _squeeze_class(strain_pct: float) -> str:
    for lim, name in ((1.0, "few support problems"), (2.5, "minor squeezing"), (5.0, "severe squeezing"),
                      (10.0, "very severe squeezing")):
        if strain_pct < lim:
            return name
    return "extreme squeezing"


@tool("reliability_squeezing_pem", chapters=["21", "15"], book_ref="sec:reliability-support-uncertainty",
      summary="Point estimate method on the Hoek-Marinos squeezing screen: beta and probability of a strain class",
      params={"gsi": {"type": "number", "minimum": 0, "maximum": 100, "description": "mean GSI"},
              "gsi_sd": {"type": "number", "minimum": 0, "default": 0,
                         "description": "standard deviation of GSI (points); 0 = no spread"},
              "sci_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "mean intact strength sigma_ci (MPa)"},
              "sci_sd_mpa": {"type": "number", "minimum": 0, "default": 0,
                             "description": "STANDARD DEVIATION of sigma_ci in MPa, not a coefficient of variation "
                                            "in per cent (sd = CoV x mean); 0 = no spread"},
              "mi": {"type": "number", "exclusiveMinimum": 0, "description": "mean Hoek-Brown constant m_i"},
              "mi_sd": {"type": "number", "minimum": 0, "default": 0,
                        "description": "standard deviation of m_i; 0 = no spread"},
              "p0_mpa": {"type": "number", "exclusiveMinimum": 0,
                         "description": "MEAN in-situ stress p0 = (sigma1 + sigma2 + sigma3)/3 (MPa), taken as "
                                        "known; not the major principal or the vertical stress; not kPa"},
              "threshold_strain_pct": {"type": "number", "exclusiveMinimum": 0, "default": 5.0,
                                       "description": "closure strain whose exceedance is assessed (%); 5 = very "
                                                      "severe squeezing, 10 = extreme"},
              "radius_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                           "description": "tunnel RADIUS (m), not the diameter, for closures in mm"},
              "monte_carlo_samples": {"type": "integer", "minimum": 0, "maximum": 1000000, "default": 0,
                                      "description": "number of Monte Carlo samples (normal inputs, fixed seed); "
                                                     "0 = none"}},
      returns={"sigma_cm_mean_mpa": "rock mass strength at the mean inputs (MPa)",
               "ratio_at_mean": "sigma_cm/p0 at the mean inputs (-)", "strain_at_mean_pct": "closure strain (%)",
               "class_at_mean": "squeezing class at the mean", "closure_at_mean_mm": "radial closure at the mean (mm)",
               "pem_ratio_mean": "mean ratio over the 8 point estimates (-)",
               "pem_ratio_sd": "standard deviation over the 8 point estimates (-)",
               "threshold_ratio": "ratio at the threshold strain (-)",
               "beta": "reliability index (-); null without spreads",
               "pf_normal": "P(ratio < threshold) with the ratio normal (fraction); null without spreads",
               "point_estimates": "the 8 combinations", "delta_ratio_gsi": "one-at-a-time change for 1 sd of GSI",
               "variance_share_gsi_pct": "share of variance of GSI (%)",
               "mc_pf": "Monte Carlo P(ratio < threshold)", "mc_p_strain_over_10": "Monte Carlo P(strain > 10 %)",
               "mc_strain_84th_pct": "Monte Carlo 84th-percentile strain (%)"})
def reliability_squeezing_pem(gsi, sci_mpa, mi, p0_mpa, gsi_sd=0, sci_sd_mpa=0, mi_sd=0, threshold_strain_pct=5.0,
                              radius_m=None, monte_carlo_samples=0):
    """Uncertainty in the squeezing screen (Chapter 21 worked example). sigma_cm = 0.0034 m_i^0.8 sigma_ci
    [1.029 + 0.025 e^(-0.1 m_i)]^GSI (Hoek and Marinos, the confinement-averaged strength, not sigma_ci s^a), strain
    = 0.2 (sigma_cm/p0)^-2 %, p0 the MEAN in-situ stress (Chapter 15). Rosenblueth's point estimate method evaluates
    the ratio sigma_cm/p0 at the 2^3 = 8 combinations of mean +/- 1 sd; beta = (mean - threshold ratio)/sd and P_f =
    Phi(-beta). One-at-a-time changes give the variance shares. p0 is taken as known. With no spreads only the
    deterministic screen at the mean values is meaningful. A screening calculation: the strain relation is a curve
    fit."""
    pts = [(g, s, m) for g in (gsi - gsi_sd, gsi + gsi_sd) for s in (sci_mpa - sci_sd_mpa, sci_mpa + sci_sd_mpa)
           for m in (mi - mi_sd, mi + mi_sd)]
    if gsi - gsi_sd <= 0 or sci_mpa - sci_sd_mpa <= 0 or mi - mi_sd <= 0:
        raise ToolError("a point estimate (mean minus one standard deviation) is zero or negative: the spread is too "
                        "large for the two-point estimate; check the units of the standard deviations")
    notes = []
    scm0 = float(_scm_hm(gsi, sci_mpa, mi))
    r0 = scm0 / p0_mpa
    e0 = 0.2 * r0 ** -2
    ratios = np.array([_scm_hm(g, s, m) / p0_mpa for g, s, m in pts])
    mu, sd = float(ratios.mean()), float(ratios.std())
    thr = math.sqrt(0.2 / threshold_strain_pct)
    if sd > 1e-12:
        beta, pf = (mu - thr) / sd, float(ndtr(-(mu - thr) / sd))
    else:
        beta = pf = None
        sd = 0.0
        notes.append("no spread given: only the deterministic screen at the mean values is returned; beta and the "
                     "probability need the standard deviations")
    d = [(_scm_hm(gsi + gsi_sd, sci_mpa, mi) - _scm_hm(gsi - gsi_sd, sci_mpa, mi)) / 2 / p0_mpa,
         (_scm_hm(gsi, sci_mpa + sci_sd_mpa, mi) - _scm_hm(gsi, sci_mpa - sci_sd_mpa, mi)) / 2 / p0_mpa,
         (_scm_hm(gsi, sci_mpa, mi + mi_sd) - _scm_hm(gsi, sci_mpa, mi - mi_sd)) / 2 / p0_mpa]
    v = np.array(d) ** 2
    share = v / v.sum() * 100 if v.sum() > 0 else np.zeros(3)
    out = {"sigma_cm_mean_mpa": scm0, "ratio_at_mean": r0, "strain_at_mean_pct": e0, "class_at_mean": _squeeze_class(e0),
           "pem_ratio_mean": mu, "pem_ratio_sd": sd, "threshold_ratio": thr, "beta": beta, "pf_normal": pf,
           "point_estimates": [{"gsi": g, "sci_mpa": s, "mi": m, "sigma_cm_mpa": float(_scm_hm(g, s, m)),
                                "ratio": float(_scm_hm(g, s, m) / p0_mpa),
                                "strain_pct": float(0.2 * (_scm_hm(g, s, m) / p0_mpa) ** -2)} for g, s, m in pts],
           "delta_ratio_gsi": d[0], "delta_ratio_sci": d[1], "delta_ratio_mi": d[2],
           "variance_share_gsi_pct": share[0], "variance_share_sci_pct": share[1], "variance_share_mi_pct": share[2],
           "notes": notes}
    if radius_m is not None:
        out["closure_at_mean_mm"] = e0 / 100.0 * radius_m * 1000.0
    if monte_carlo_samples:
        rng = np.random.default_rng(2027)
        n = int(monte_carlo_samples)
        g = rng.normal(gsi, gsi_sd, n)
        s = rng.normal(sci_mpa, sci_sd_mpa, n)
        m = rng.normal(mi, mi_sd, n)
        ok = (s > 0) & (m > 0)
        rat = _scm_hm(g[ok], s[ok], m[ok]) / p0_mpa
        strain = 0.2 * rat ** -2
        out.update(mc_samples=int(ok.sum()), mc_pf=float(np.mean(rat < thr)),
                   mc_p_strain_over_10=float(np.mean(strain > 10.0)),
                   mc_strain_84th_pct=float(np.percentile(strain, 84)))
        if radius_m is not None:
            out["mc_closure_84th_mm"] = out["mc_strain_84th_pct"] / 100.0 * radius_m * 1000.0
        if monte_carlo_samples < 10000:
            notes.append("fewer than 10 000 samples: the Monte Carlo probabilities are imprecise")
    return out


# ---------------------------------------------------------------------------
# Integrating methods: empirical shell against the ground reaction curve; support timing
# ---------------------------------------------------------------------------


@tool("design_support_overload_check", chapters="21", book_ref="sec:complementarity-and-uncertainty",
      summary="Load an empirical (or any) concrete shell on the ground reaction curve: capacity, demand, overload",
      params={**GROUND, "t_m": {"type": "number", "exclusiveMinimum": 0,
                                "description": "shell or lining thickness (m), not mm"}, **RING},
      returns={"psm_mpa": "capacity of the shell (MPa)", "ks_mpa_per_m": "stiffness (MPa/m)",
               "us0_mm": "convergence before the shell acts (mm)",
               "elastic_demand_mpa": "pressure an unyielding shell of the same stiffness would attract (MPa)",
               "demand_over_capacity": "elastic demand / capacity (-)", "yields": "true if the shell yields",
               "p_eq_mpa": "equilibrium pressure (MPa)", "u_eq_mm": "equilibrium displacement (mm)",
               "fos": "p_sm/p_eq (-); 1.0 when the shell yields"})
def design_support_overload_check(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa, install_distance_m, t_m, fcc_mpa, ec_gpa,
                                  nu_c=0.25):
    """Resolving a disagreement between empirical and analytical design (Chapter 21 worked example): a closed concrete
    or sprayed concrete ring (p_sm = f_cc t/a, k_s = E_c t/((1 - nu_c^2) a^2)) is installed on the ground reaction
    curve of a circular tunnel in a hydrostatic field, with u_s0 from the Vlachopoulos-Diederichs profile. Returns the
    capacity, the pressure an unyielding ring of the same stiffness would attract, and their ratio: above 1 the shell
    is overloaded and the empirical recommendation is unconservative. Thin-ring forms: Chapter 16 states they differ
    from the thick-cylinder expressions by less than 10 per cent at t/a ~ 0.1 (a note is added above that)."""
    if t_m > 0.25 * a_m:
        raise ToolError(f"t/a = {t_m / a_m:.2f}: this tool refuses rings thicker than a/4 (its own guard, not a limit "
                        "printed in the book); the thin-ring forms are far from the thick-cylinder solution there. "
                        "Is the thickness in mm rather than m?")
    g = _ground(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa)
    if not math.isfinite(ccm.grc_displacement(g, 0.0)):
        raise ToolError("the ground reaction curve does not reach equilibrium at zero support pressure (the plastic "
                        "zone grows without bound): the unsupported ground is unstable, so no elastic demand exists; "
                        "check the cohesion and friction angle")
    sup = ccm.support_ring(a_m, t_m, fcc_mpa, ec_gpa, nu_c)
    r = ccm.analyse(g, [sup], value=float(install_distance_m))
    us0 = r.us0

    def gap(p):
        return ccm.grc_displacement(g, p) - (us0 + p / sup.ks * 1000.0)
    # gap(p0) = -(us0 + p0/ks) < 0 always, so a root lies in (0, p0) whenever gap(0) > 0
    demand = 0.0 if gap(0.0) <= 0 else brentq(gap, 0.0, p0_mpa, xtol=1e-9)
    out = {"psm_mpa": sup.psm, "ks_mpa_per_m": sup.ks, "usm_mm": sup.usm, "us0_mm": us0, "u_max_mm": r.u_max,
           "elastic_demand_mpa": demand, "demand_over_capacity": demand / sup.psm, "yields": demand > sup.psm,
           "p_eq_mpa": r.eq.p_eq, "u_eq_mm": r.eq.u_eq, "fos": r.eq.fos, "notes": []}
    if r.eq.note:
        out["notes"].append(r.eq.note)
    out["notes"].extend(_thin_ring_note(t_m, a_m))
    if demand > sup.psm:
        out["notes"].append("the shell is overloaded: a stronger class, a yielding support or a high-risk designation "
                            "follows (Chapter 21)")
    return out


@tool("design_ring_thickness_for_fos", chapters="21", book_ref="sec:controlled-deformation-lever",
      summary="Support timing as a design lever: concrete ring thickness that keeps a target factor of safety",
      params={**GROUND, "target_fos": {"type": "number", "exclusiveMinimum": 1,
                                       "description": "factor of safety p_sm/p_eq to keep (-)"}, **RING},
      returns={"t_m": "required ring thickness (m)", "p_eq_mpa": "equilibrium pressure (MPa)",
               "u_eq_mm": "wall displacement at equilibrium (mm)", "us0_mm": "convergence before the ring acts (mm)",
               "concrete_m3_per_m": "concrete volume per metre of tunnel, pi((a+t)^2 - a^2) (m3/m)"})
def design_ring_thickness_for_fos(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa, install_distance_m, target_fos, fcc_mpa,
                                  ec_gpa, nu_c=0.25):
    """Controlled deformation (Chapter 21, fig:controlled-deformation): the thickness t of a thin concrete ring that
    keeps a target factor of safety when installed at a distance L behind the face, by the convergence-confinement
    method of Chapter 16. A larger L lets more convergence occur, lowers the support pressure and the thickness, and
    saves concrete (a proxy for carbon), at the cost of displacement, which consumes clearance and may loosen the rock.
    Thin-ring forms (Chapter 16: within 10 per cent of the thick-cylinder solution at t/a ~ 0.1; a note above that);
    the tool's own guard refuses when the required t exceeds a/4, a bound the book does not print."""
    g = _ground(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa)
    tmax = 0.25 * a_m

    def run(t):
        return ccm.analyse(g, [ccm.support_ring(a_m, t, fcc_mpa, ec_gpa, nu_c)], value=float(install_distance_m))

    def f(t):
        eq = run(t).eq
        if eq.p_eq is None:
            return -target_fos
        return (math.inf if eq.p_eq == 0 else eq.fos) - target_fos
    if f(tmax) < 0:
        raise ToolError(f"the target factor of safety {target_fos:g} needs a ring thicker than a/4 = {tmax:.2f} m at "
                        f"L = {install_distance_m:g} m, beyond this tool's thin-ring guard (the thin-ring forms are "
                        "within 10 per cent only near t/a = 0.1, Chapter 16); install later or use a different "
                        "support")
    tmin = 1e-3 * a_m
    if f(tmin) >= 0:
        raise ToolError("even a ring a/1000 thick keeps the target factor of safety at this distance: the ground has "
                        "(nearly) come to rest before the ring is loaded, so the thickness is not set by this check")
    t = brentq(f, tmin, tmax, xtol=1e-6)
    r = run(t)
    return {"t_m": t, "p_eq_mpa": r.eq.p_eq, "u_eq_mm": r.eq.u_eq, "us0_mm": r.us0, "fos": r.eq.fos,
            "concrete_m3_per_m": math.pi * ((a_m + t) ** 2 - a_m ** 2),
            "notes": ["the installation distance becomes a construction assumption that must appear in the "
                      "specification"] + _thin_ring_note(t, a_m)}


# ---------------------------------------------------------------------------
# Bayesian updating
# ---------------------------------------------------------------------------


@tool("bayes_normal_update", chapters="21", book_ref="sec:updating-relation",
      summary="Normal-normal Bayesian update of a parameter from one or more observations",
      params={"prior_mean": {"type": "number", "description": "prior mean mu_0, in the parameter's unit"},
              "prior_sd": {"type": "number", "exclusiveMinimum": 0, "description": "prior standard deviation sigma_0"},
              "observations": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 60,
                               "description": "observed values z, in the SAME unit as the prior"},
              "observation_sd": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0}, "minItems": 1,
                                 "maxItems": 60,
                                 "description": "standard deviation sigma_z of each observation (one value applies "
                                                "to all), same unit; it must include the model error, not only the "
                                                "instrument precision"}},
      returns={"posterior_mean": "mu_n", "posterior_sd": "sigma_n", "spread_ratio": "sigma_n/sigma_0 (-)",
               "weight_on_data": "share of the posterior precision from the observations (-)",
               "steps": "posterior mean and sd after each observation"})
def bayes_normal_update(prior_mean, prior_sd, observations, observation_sd):
    """Bayesian updating with a normal prior and normal measurement error (Chapter 21): mu_1 = (sigma_z^2 mu_0 +
    sigma_0^2 z)/(sigma_0^2 + sigma_z^2), 1/sigma_1^2 = 1/sigma_0^2 + 1/sigma_z^2. Sequential: the posterior of one
    observation is the prior of the next; for n observations of equal precision sigma_n/sigma_0 =
    (1 + n sigma_0^2/sigma_z^2)^-1/2. Prior and observations must be in the same unit."""
    sz = list(observation_sd)
    if len(sz) == 1:
        sz = sz * len(observations)
    if len(sz) != len(observations):
        raise ToolError(f"{len(observations)} observations but {len(observation_sd)} standard deviations: give one "
                        "value for all or one per observation")
    mu, var = prior_mean, prior_sd ** 2
    steps = []
    for z, s in zip(observations, sz):
        mu = (s ** 2 * mu + var * z) / (var + s ** 2)
        var = 1.0 / (1.0 / var + 1.0 / s ** 2)
        steps.append({"mean": mu, "sd": math.sqrt(var)})
    notes = []
    if prior_sd < 0.2 * min(sz):
        notes.append("the prior is far narrower than the observations: no realistic observation will move it; "
                     "check that the prior describes rather than defends the characterisation")
    far = [z for z in observations if abs(z - prior_mean) > 5 * math.hypot(prior_sd, sz[0])]
    if far:
        notes.append("an observation lies more than five combined standard deviations from the prior: check units")
    return {"posterior_mean": mu, "posterior_sd": math.sqrt(var), "spread_ratio": math.sqrt(var) / prior_sd,
            "weight_on_data": 1.0 - var / prior_sd ** 2, "steps": steps[:20], "notes": notes}


@tool("bayes_value_of_information", chapters="21", book_ref="sec:value-of-observation",
      summary="Expected value of an observation for a decision among options over discrete ground states",
      params={"prior": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 2, "maxItems": 20,
                        "description": "prior probabilities of the ground states (fractions summing to 1)"},
              "costs": {"type": "array", "minItems": 2, "maxItems": 20,
                        "items": {"type": "array", "items": {"type": "number"}},
                        "description": "cost of each decision (row) in each ground state (column), one currency unit"},
              "likelihood": {"type": "array", "minItems": 2, "maxItems": 20,
                             "items": {"type": "array", "items": {"type": "number", "minimum": 0}},
                             "description": "P(outcome | state): one row per measurement outcome, one column per "
                                            "state; each column sums to 1"},
              "measurement_cost": {"type": "number", "minimum": 0, "default": None,
                                   "description": "cost of taking the measurement, same unit as costs"}},
      returns={"best_decision_prior": "index of the best decision under the prior", "expected_cost_prior": "cost",
               "expected_cost_with_measurement": "cost", "evoi": "expected value of the information (cost unit)",
               "decision_by_outcome": "best decision index for each outcome",
               "outcome_probabilities": "prior predictive probability of each outcome",
               "worth_taking": "true if evoi exceeds the measurement cost"})
def bayes_value_of_information(prior, costs, likelihood, measurement_cost=None):
    """Value of an observation (Chapter 21, sec:value-of-observation): for each possible outcome z compute the
    posterior, select the decision that is best under it, and evaluate its expected cost; averaging over the prior
    predictive distribution of z gives the expected cost with the measurement; its difference from the expected cost
    of the best decision under the prior alone is the expected value of the information. A measurement that cannot
    change the decision is worth nothing."""
    p = np.asarray(prior, float)
    c = np.asarray(costs, float)
    lk = np.asarray(likelihood, float)
    ns = len(p)
    if abs(p.sum() - 1.0) > 1e-6:
        raise ToolError(f"the prior probabilities sum to {p.sum():g}, not 1")
    if c.ndim != 2 or c.shape[1] != ns:
        raise ToolError(f"costs must have one row per decision and {ns} columns (one per state)")
    if lk.ndim != 2 or lk.shape[1] != ns:
        raise ToolError(f"likelihood must have one row per outcome and {ns} columns (one per state)")
    if np.any(np.abs(lk.sum(axis=0) - 1.0) > 1e-6):
        raise ToolError("each column of the likelihood (one state) must sum to 1 over the outcomes")
    exp_prior = c @ p
    d0 = int(np.argmin(exp_prior))
    joint = lk * p                                   # outcomes x states
    pz = joint.sum(axis=1)
    total, dec = 0.0, []
    for k in range(len(pz)):
        if pz[k] <= 0:
            dec.append(None)
            continue
        post = joint[k] / pz[k]
        ec = c @ post
        dk = int(np.argmin(ec))
        dec.append(dk)
        total += pz[k] * ec[dk]
    evoi = float(exp_prior[d0] - total)
    out = {"best_decision_prior": d0, "expected_cost_prior": float(exp_prior[d0]),
           "expected_cost_with_measurement": total, "evoi": max(evoi, 0.0), "decision_by_outcome": dec,
           "outcome_probabilities": pz.tolist(), "notes": []}
    if all(d == d0 for d in dec if d is not None):
        out["notes"].append("no outcome changes the decision: the measurement is worth nothing")
    if measurement_cost is not None:
        out["worth_taking"] = evoi > measurement_cost
    return out
