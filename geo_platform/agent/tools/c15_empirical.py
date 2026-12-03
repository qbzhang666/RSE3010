"""Chapter 15: empirical design methods.

The decision tree that screens the governing mechanism, Martin's depth of spalling and its severity, the
Hoek-Marinos rock mass strength and squeezing strain, the RMR orientation adjustment, stand-up time, support class
and bolt length, the Q-system chart entry (equivalent dimension, wall rating, maximum unsupported span), the Q
support categories, and the effect of rating uncertainty on the class. The book computes these only in its figure
scripts (tools/figs/f5.py: sigma_cm_hm, spalling_depth, rock_mass_strength, bolt_length, q_span_wall,
station_cavern, rating_uncertainty; tools/classic_figures.py: squeezing), so they are reimplemented here; the
uniaxial rock mass strength comes from geo_platform.rock.

The Q support chart itself (category, bolt spacing, bolt length) is not printed in the book, so no tool reads it:
q_support_dimensions returns the quantities with which the chart is entered and q_support_category_table the
description of a category once it has been read.
"""

from __future__ import annotations

import bisect
import math

from ... import rock
from ..core import ToolError, tool

# ---------------------------------------------------------------------------
# Tables of the chapter
# ---------------------------------------------------------------------------

# tab:squeezing-classification, lower bound inclusive (same labels as the Chapter 14 tools)
_SQUEEZE = ((1.0, "few_problems", "Few support problems", 0.0),
            (2.5, "minor", "Minor squeezing", 1.0),
            (5.0, "severe", "Severe squeezing", 2.5),
            (10.0, "very_severe", "Very severe squeezing", 5.0),
            (math.inf, "extreme", "Extreme squeezing", 10.0))

# sec:screening-brittle, severity sigma_max/CI, lower bound inclusive
_SEVERITY = ((1.0, "stable"), (1.5, "minor_spalling"), (2.0, "moderate_overbreak"), (math.inf, "serious_overbreak"))

# tab:rmr-span-standup and tab:rmr-support: lower bound of the class (RMR >= bound), class, span range (m),
# stand-up time, excavation method, support (written for a 10 m span)
_RMR = (
    (81, "I", 15.0, 30.0, ">10 years", "Full face, 3 m advance",
     "Generally no support, except spot bolting where needed"),
    (61, "II", 10.0, 15.0, "months to years", "Full face, 1-1.5 m advance",
     "Bolts 3 m @ 2.5 m in crown; 50 mm sprayed concrete in crown"),
    (41, "III", 5.0, 10.0, "weeks to months", "Top heading and bench",
     "Systematic bolts 4 m @ 1.5-2 m; 50-100 mm sprayed concrete"),
    (21, "IV", 2.5, 5.0, "hours to days", "Top heading and bench",
     "Systematic bolts 4-5 m @ 1-1.5 m; 100-150 mm sprayed concrete; light ribs"),
    (-math.inf, "V", 0.0, 2.5, "minutes (immediate collapse)", "Multiple drifts",
     "Systematic bolts 5-6 m @ 1-1.5 m; 150-200 mm sprayed concrete; heavy ribs"),
)

# tab:rmr-orientation-adjustment
_ORIENT = ("very_favourable", "favourable", "fair", "unfavourable", "very_unfavourable")
_ADJ = {"tunnels": (0, -2, -5, -10, -12), "foundations": (0, -2, -7, -15, -25)}

# tab:esr: excavation type -> (ESR low, ESR high)
_ESR = {
    "temporary_mine_opening": (3.0, 5.0),
    "permanent_mine_opening_or_water_tunnel": (1.6, 1.6),
    "minor_road_rail_tunnel_or_surge_chamber": (1.3, 1.3),
    "power_station_major_tunnel_civil_defence": (1.0, 1.0),
    "underground_railway_station_or_sports_facility": (0.8, 0.8),
    "very_important_cavern_long_lifetime": (0.5, 0.5),
}

# tab:q-support-categories
_QCAT = {
    1: "Unsupported or spot bolting",
    2: "Spot bolting",
    3: "Systematic bolting, fibre-reinforced sprayed concrete 5-6 cm",
    4: "Fibre-reinforced sprayed concrete 6-9 cm + bolting",
    5: "Fibre-reinforced sprayed concrete 9-12 cm + bolting",
    6: "Sprayed concrete 12-15 cm + RRS I + bolting",
    7: "Sprayed concrete >15 cm + RRS II + bolting",
    8: "Cast concrete lining",
    9: "Special evaluation",
}
_QCAT_SC = {3: (5, 6), 4: (6, 9), 5: (9, 12), 6: (12, 15), 7: (15, None)}

# Q quality classes (Chapter 10, tab:q_quality), as drawn in fig:rating-uncertainty
_Q_EDGES = [0.01, 0.1, 1, 4, 10, 40, 100, 400]
_Q_CLASSES = ["exceptionally_poor", "extremely_poor", "very_poor", "poor", "fair", "good", "very_good",
              "extremely_good", "exceptionally_good"]

# sec:screening-structural: ground the empirical case base does not cover
_BEHAVIOUR = ["structurally_controlled", "minor_spalling", "severe_spalling", "squeezing", "rockburst"]
BEHAVIOUR = {"ground_behaviour": {
    "type": "string", "enum": _BEHAVIOUR, "default": "structurally_controlled",
    "description": "governing ground behaviour; RMR and Q charts are built on structurally controlled cases and do "
                   "not cover severe brittle failure, squeezing or rockburst. The book does not define 'severe': "
                   "whether spalling is minor or severe is the engineer's judgement (as a guide, the "
                   "moderate_overbreak and serious_overbreak classes of spalling_depth_martin, sigma_max/CI >= 1.5, "
                   "are the nearest to severe_spalling)"}}


def _check_behaviour(gb: str, system: str) -> list[str]:
    if gb in ("severe_spalling", "squeezing", "rockburst"):
        raise ToolError(f"ground behaviour '{gb}' lies outside the case base of the {system} support chart: severe "
                        "brittle failure, high stress and squeezing need the analysis of Chapter 14 (and Chapter 16), "
                        "and rockburst cannot be addressed by a classification rating alone")
    if gb == "minor_spalling":
        return [f"minor spalling: the {system} recommendation covers the structural mode only; check the spalling "
                "depth separately (spalling_depth_martin)"]
    return []


def _rmr_row(rmr: float):
    for row in _RMR:
        if rmr >= row[0]:
            return row
    raise AssertionError


def _q_quality(q: float) -> str:
    return _Q_CLASSES[bisect.bisect_right(_Q_EDGES, q)]


def _squeeze(strain_pct: float):
    for hi, key, label, lo in _SQUEEZE:
        if strain_pct < hi:
            return key, label, lo, (None if math.isinf(hi) else hi)
    raise AssertionError


def _severity(x: float) -> str:
    for hi, key in _SEVERITY:
        if x < hi:
            return key
    raise AssertionError


def _hm_strength(sigma_ci_mpa: float, mi: float, gsi: float) -> float:
    """Hoek and Marinos (2000): 0.0034 m_i^0.8 sigma_ci [1.029 + 0.025 exp(-0.1 m_i)]^GSI."""
    return 0.0034 * mi ** 0.8 * sigma_ci_mpa * (1.029 + 0.025 * math.exp(-0.1 * mi)) ** gsi


def _bolts(span_m: float):
    l1 = 0.125 * span_m + 2.25
    l2 = 0.3 * span_m
    return l1, l2, max(l1, l2)


# ---------------------------------------------------------------------------
# Screening the governing mechanism
# ---------------------------------------------------------------------------

@tool("empirical_mechanism_screen", chapters="15", book_ref="sec:mechanism-screening",
      summary="Martin et al. (2003) decision tree: structurally controlled, stress-induced spalling, squeezing or transition",
      params={"gsi": {"type": "number", "minimum": 0, "maximum": 100, "description": "Geological Strength Index (-)"},
              "sigma_ci_mpa": {"type": "number", "exclusiveMinimum": 0,
                               "description": "uniaxial compressive strength of the INTACT rock (MPa)"},
              "sigma_v_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                              "description": "vertical in-situ stress at tunnel depth (MPa); the test for GSI < 30"},
              "sigma1_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                             "description": "major in-situ principal stress at tunnel depth (MPa); the test for GSI > 40"}},
      returns={"branch": "weak (GSI < 30), brittle (GSI > 40) or transitional (30 to 40)",
               "mechanism": "structurally_controlled, stress_induced_yielding, stress_induced_spalling or "
                            "transitional_detailed_analysis",
               "ratio": "the ratio tested: sigma_ci/sigma_v (weak) or sigma_1/sigma_ci (brittle) (-)",
               "threshold": "the limit of the test: 2 or 0.15 (-)"})
def empirical_mechanism_screen(gsi, sigma_ci_mpa, sigma_v_mpa=None, sigma1_mpa=None):
    """Screen the governing failure mode at preliminary stage (Chapter 15, Martin et al. 2003). Weak rock, GSI below
    30: sigma_ci/sigma_v < 2 means stress-induced plastic yielding (squeezing), otherwise structurally controlled.
    Brittle rock, GSI above 40: sigma_1/sigma_ci > 0.15 means stress-induced spalling, otherwise structurally
    controlled. GSI 30 to 40 is a transition in which neither test applies: detailed analysis. Stresses in MPa."""
    if gsi < 30:
        if sigma_v_mpa is None:
            raise ToolError("GSI below 30: the weak-rock test sigma_ci/sigma_v < 2 needs the vertical stress sigma_v_mpa")
        r = sigma_ci_mpa / sigma_v_mpa
        mech = "stress_induced_yielding" if r < 2 else "structurally_controlled"
        return {"branch": "weak", "mechanism": mech, "ratio": r, "threshold": 2.0,
                "notes": ["stress-induced yielding: estimate the squeezing strain (squeezing_strain_hm)"]
                if mech == "stress_induced_yielding" else []}
    if gsi > 40:
        if sigma1_mpa is None:
            raise ToolError("GSI above 40: the brittle-rock test sigma_1/sigma_ci > 0.15 needs the major stress "
                            "sigma1_mpa")
        r = sigma1_mpa / sigma_ci_mpa
        mech = "stress_induced_spalling" if r > 0.15 else "structurally_controlled"
        return {"branch": "brittle", "mechanism": mech, "ratio": r, "threshold": 0.15,
                "notes": ["stress-induced spalling: estimate the depth (spalling_depth_martin)"]
                if mech == "stress_induced_spalling" else []}
    return {"branch": "transitional", "mechanism": "transitional_detailed_analysis", "ratio": None, "threshold": None,
            "notes": ["GSI 30 to 40: mixed mechanisms are possible and neither test applies; refer to detailed "
                      "analysis"]}


# ---------------------------------------------------------------------------
# Stress-induced brittle failure: Martin's depth of spalling and the severity
# ---------------------------------------------------------------------------

@tool("spalling_depth_martin", chapters="15", book_ref="sec:screening-brittle",
      summary="Martin (1999) depth of brittle spalling r/a = 0.5 + 1.25 sigma_max/UCS and severity sigma_max/CI",
      params={"sigma1_mpa": {"type": "number", "exclusiveMinimum": 0,
                             "description": "major principal stress IN THE PLANE of the tunnel cross-section (MPa)"},
              "sigma3_mpa": {"type": "number", "minimum": 0,
                             "description": "minor principal stress in the plane of the cross-section (MPa)"},
              "ucs_mpa": {"type": "number", "exclusiveMinimum": 0,
                          "description": "laboratory uniaxial compressive strength of the intact rock (MPa)"},
              "a_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                      "description": "tunnel RADIUS a (m), not the diameter; optional, gives the depth in metres"},
              "rock_mass": {"type": "string", "enum": ["massive", "moderately_jointed", "highly_fractured", "weak",
                                                       "anisotropic"], "default": "massive",
                            "description": "rock mass condition; the relation is for massive hard rock"},
              "ci_low_fraction": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 0.4,
                                  "description": "lower bound of crack initiation CI as a fraction of UCS (-)"},
              "ci_high_fraction": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 0.6,
                                   "description": "upper bound of CI as a fraction of UCS (-)"}},
      returns={"sigma_max_mpa": "maximum boundary tangential stress 3 sigma1 - sigma3 (MPa)",
               "sigma_max_over_ucs": "sigma_max/UCS (-)", "spalling": "true if sigma_max/UCS >= 0.4",
               "r_over_a": "radius to the outer limit of spalling over the tunnel radius (-)",
               "depth_over_a": "depth of spalling as a share of the radius, r/a - 1 (-)",
               "depth_m": "depth of spalling (m), if a_m is given",
               "ci_low_mpa": "CI at the low fraction (MPa)", "ci_high_mpa": "CI at the high fraction (MPa)",
               "severity_low": "sigma_max/CI with the low CI (-)", "severity_high": "sigma_max/CI with the high CI (-)",
               "severity_class_low": "stable, minor_spalling, moderate_overbreak or serious_overbreak",
               "severity_class_high": "the same with the high CI"})
def spalling_depth_martin(sigma1_mpa, sigma3_mpa, ucs_mpa, a_m=None, rock_mass="massive", ci_low_fraction=0.4,
                          ci_high_fraction=0.6):
    """Depth of brittle spalling (Chapter 15, Martin et al. 1999): sigma_max = 3 sigma1 - sigma3 (Kirsch, circular
    opening, stresses in the plane of the section), r/a = 0.5 + 1.25 sigma_max/UCS, depth = (r/a - 1) a; spalling
    starts at sigma_max/UCS = 0.4. Severity sigma_max/CI with CI = 0.4 to 0.6 UCS: < 1 stable, 1-1.5 minor spalling,
    1.5-2 moderate overbreak, > 2 serious overbreak. Massive hard rock only; not for weak, highly fractured or
    anisotropic rock masses. Units: MPa, m."""
    if rock_mass in ("highly_fractured", "weak", "anisotropic"):
        raise ToolError(f"rock mass '{rock_mass}': Martin's spalling relation applies only to brittle spalling in "
                        "massive hard rock, not to weak, highly fractured or anisotropic rock masses")
    if sigma3_mpa > sigma1_mpa:
        raise ToolError("sigma3 exceeds sigma1: sigma1 must be the major stress in the plane of the section")
    if ci_low_fraction > ci_high_fraction:
        raise ToolError("ci_low_fraction exceeds ci_high_fraction")
    notes = ["sigma1 and sigma3 are the in-plane stresses; in-situ principal stresses apply directly only where the "
             "tunnel axis is parallel to one of them"]
    for f in (ci_low_fraction, ci_high_fraction):
        if not 0.4 <= f <= 0.6:
            notes.append(f"CI fraction {f:g} lies outside the typical 0.4 to 0.6 of the UCS given by the book")
    if rock_mass == "moderately_jointed":
        notes.append("the relation was derived for massive rock; in jointed rock check structural failure as well")
    smax = 3 * sigma1_mpa - sigma3_mpa
    x = smax / ucs_mpa
    spall = x >= 0.4
    ra = 0.5 + 1.25 * x if spall else 1.0
    if not spall:
        notes.append("sigma_max/UCS below 0.4: no spalling expected")
    ci_lo, ci_hi = ci_low_fraction * ucs_mpa, ci_high_fraction * ucs_mpa
    s_lo, s_hi = smax / ci_lo, smax / ci_hi
    return {"sigma_max_mpa": smax, "sigma_max_over_ucs": x, "spalling": spall, "r_over_a": ra,
            "depth_over_a": ra - 1.0, "depth_m": None if a_m is None else (ra - 1.0) * a_m,
            "ci_low_mpa": ci_lo, "ci_high_mpa": ci_hi, "severity_low": s_lo, "severity_high": s_hi,
            "severity_class_low": _severity(s_lo), "severity_class_high": _severity(s_hi), "notes": notes}


# ---------------------------------------------------------------------------
# Squeezing: Hoek-Marinos strength and strain
# ---------------------------------------------------------------------------

HM = {"sigma_ci_mpa": {"type": "number", "exclusiveMinimum": 0,
                       "description": "uniaxial compressive strength of the INTACT rock sigma_ci (MPa)"},
      "mi": {"type": "number", "exclusiveMinimum": 0, "maximum": 40, "description": "Hoek-Brown intact constant m_i (-)"},
      "gsi": {"type": "number", "minimum": 0, "maximum": 100, "description": "Geological Strength Index (-), not RMR"}}


@tool("squeezing_rock_mass_strength", chapters="15", book_ref="fig:rock-mass-strength-hm",
      summary="Hoek-Marinos (2000) rock mass strength for the squeezing strain, and its ratio to sigma_ci s^a",
      params=HM,
      returns={"sigma_cm_hm_mpa": "Hoek-Marinos rock mass strength (MPa)",
               "sigma_cm_uniaxial_mpa": "uniaxial rock mass strength sigma_ci s^a, D = 0 (MPa)",
               "ratio_hm_to_uniaxial": "sigma_cm_hm / sigma_cm_uniaxial (-)",
               "sigma_cm_hm_over_sigma_ci": "sigma_cm_hm / sigma_ci (-)"})
def squeezing_rock_mass_strength(sigma_ci_mpa, mi, gsi):
    """The rock mass strength the Hoek-Marinos strain relation is defined with (Chapter 15):
    sigma_cm = 0.0034 m_i^0.8 sigma_ci [1.029 + 0.025 exp(-0.1 m_i)]^GSI, a strength averaged over the confinement
    around a tunnel. It exceeds the uniaxial value sigma_ci s^a of Chapter 12 (about three times in poor rock); use
    this one, not the uniaxial value, in squeezing_strain_hm. Units: MPa."""
    hm = _hm_strength(sigma_ci_mpa, mi, gsi)
    uni = rock.rock_mass_ucs(sigma_ci_mpa, rock.hb_constants(gsi, mi))
    return {"sigma_cm_hm_mpa": hm, "sigma_cm_uniaxial_mpa": uni, "ratio_hm_to_uniaxial": hm / uni,
            "sigma_cm_hm_over_sigma_ci": hm / sigma_ci_mpa,
            "notes": ["using the uniaxial value in the strain relation overstates the strain by the square of the "
                      "ratio"]}


@tool("squeezing_strain_hm", chapters="15", book_ref="sec:screening-squeezing",
      summary="Hoek-Marinos squeezing strain e = 0.2 (sigma_cm/p0)^-2 (%) and the squeezing class",
      params={"sigma_cm_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "Hoek-Marinos rock mass strength (MPa); or give sigma_ci_mpa, mi and gsi"},
              "sigma_ci_mpa": {**HM["sigma_ci_mpa"], "default": None}, "mi": {**HM["mi"], "default": None},
              "gsi": {**HM["gsi"], "default": None},
              "p0_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "MEAN in-situ stress (sigma1 + sigma2 + sigma3)/3 (MPa); or give the three "
                                        "principal stresses"},
              "sigma1_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None, "description": "major principal stress (MPa)"},
              "sigma2_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None, "description": "intermediate principal stress (MPa)"},
              "sigma3_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None, "description": "minor principal stress (MPa)"}},
      returns={"sigma_cm_mpa": "rock mass strength used (MPa)", "p0_mpa": "mean in-situ stress used (MPa)",
               "sigma_cm_over_p0": "strength to stress ratio (-)", "strain_pct": "closure strain of the unsupported "
               "tunnel (%)", "squeezing_class": "few_problems, minor, severe, very_severe or extreme",
               "class_label": "the class as printed", "class_min_pct": "lower strain of the class (%)",
               "class_max_pct": "upper strain of the class (%), null for extreme"})
def squeezing_strain_hm(sigma_cm_mpa=None, sigma_ci_mpa=None, mi=None, gsi=None, p0_mpa=None, sigma1_mpa=None,
                        sigma2_mpa=None, sigma3_mpa=None):
    """First estimate of squeezing (Chapter 15, Hoek and Marinos 2000): closure strain of the unsupported tunnel
    e = 0.2 (sigma_cm/p0)^-2 in per cent, with p0 the MEAN in-situ stress (not sigma1 or sigma_v) and sigma_cm the
    Hoek-Marinos strength (not the uniaxial sigma_ci s^a). Classes: < 1 % few problems, 1-2.5 minor, 2.5-5 severe,
    5-10 very severe, > 10 extreme. An approximate curve fit, for preliminary assessment only. Units: MPa, %."""
    hm_given = [v is not None for v in (sigma_ci_mpa, mi, gsi)]
    notes = ["approximate curve fit: preliminary assessment only"]
    if sigma_cm_mpa is not None:
        if any(hm_given):
            raise ToolError("give either sigma_cm_mpa or (sigma_ci_mpa, mi, gsi), not both")
        scm = sigma_cm_mpa
    else:
        if not all(hm_given):
            raise ToolError("the strain needs the rock mass strength: sigma_cm_mpa, or sigma_ci_mpa, mi and gsi for "
                            "the Hoek-Marinos strength")
        scm = _hm_strength(sigma_ci_mpa, mi, gsi)
    principals = [sigma1_mpa, sigma2_mpa, sigma3_mpa]
    if any(v is not None for v in principals):
        if not all(v is not None for v in principals):
            raise ToolError("p0 is the mean of all three principal stresses; one or two of them are not enough")
        if not sigma1_mpa >= sigma2_mpa >= sigma3_mpa:
            raise ToolError("principal stresses must satisfy sigma1 >= sigma2 >= sigma3")
        p_mean = sum(principals) / 3.0
        if p0_mpa is not None and abs(p0_mpa - p_mean) > 0.02 * p_mean:
            raise ToolError(f"p0 = {p0_mpa:g} MPa contradicts the mean of the principal stresses, {p_mean:.3g} MPa")
        p0 = p_mean
    elif p0_mpa is not None:
        p0 = p0_mpa
    else:
        raise ToolError("the strain needs the mean in-situ stress p0_mpa, or all three principal stresses")
    ratio = scm / p0
    strain = 0.2 * ratio ** -2
    key, label, lo, hi = _squeeze(strain)
    if ratio > 1:
        notes.append("sigma_cm/p0 above 1: squeezing is not expected")
    return {"sigma_cm_mpa": scm, "p0_mpa": p0, "sigma_cm_over_p0": ratio, "strain_pct": strain,
            "squeezing_class": key, "class_label": label, "class_min_pct": lo, "class_max_pct": hi, "notes": notes}


# ---------------------------------------------------------------------------
# RMR: orientation adjustment, stand-up time and support, bolt length
# ---------------------------------------------------------------------------

@tool("rmr_orientation_adjust", chapters="15", book_ref="tab:rmr-orientation-adjustment",
      summary="Adjusted RMR = RMR + orientation adjustment of the most unfavourable joint set",
      params={"rmr": {"type": "number", "minimum": 0, "maximum": 100, "description": "basic RMR before adjustment (-)"},
              "joint_set_ratings": {"type": "array", "minItems": 1, "maxItems": 10,
                                    "items": {"type": "string", "enum": list(_ORIENT)},
                                    "description": "orientation rating of each joint set relative to the excavation"},
              "structure": {"type": "string", "enum": list(_ADJ), "default": "tunnels",
                            "description": "tunnels or foundations (the two rows of the table)"}},
      returns={"adjustment": "adjustment of the governing (most unfavourable) set (-)",
               "governing_set": "index (from 0) of the governing set", "adjusted_rmr": "RMR + adjustment (-)",
               "rmr_class": "class of the adjusted RMR (I to V)"})
def rmr_orientation_adjust(rmr, joint_set_ratings, structure="tunnels"):
    """RMR adjustment for joint orientation (Chapter 15, Bieniawski 1989). Tunnels: very favourable 0, favourable
    -2, fair -5, unfavourable -10, very unfavourable -12; foundations 0, -2, -7, -15, -25. The most unfavourable joint
    set governs: the adjustments are not added. The orientation rating of each set is a judgement of strike and dip
    relative to the drive."""
    adj = [_ADJ[structure][_ORIENT.index(r)] for r in joint_set_ratings]
    i = min(range(len(adj)), key=lambda k: adj[k])
    out = rmr + adj[i]
    notes = []
    if out < 0:
        notes.append("adjusted RMR below 0 taken as 0")
        out = 0.0
    return {"adjustment": adj[i], "governing_set": i, "adjusted_rmr": out, "rmr_class": _rmr_row(out)[1],
            "notes": notes}


@tool("rmr_support_class", chapters="15", book_ref="tab:rmr-support",
      summary="RMR class, unsupported span and stand-up time, and the excavation and support for a 10 m span",
      params={"rmr": {"type": "number", "minimum": 0, "maximum": 100,
                      "description": "RMR AFTER the orientation adjustment (-), not GSI or Q"},
              "span_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "span of the opening (m); optional, compared with the unsupported span"},
              **BEHAVIOUR},
      returns={"rmr_class": "I to V (V is below 21)", "max_span_min_m": "lower approximate maximum unsupported "
               "span (m)", "max_span_max_m": "upper approximate maximum unsupported span (m)",
               "standup_time": "approximate stand-up time", "excavation": "recommended excavation method",
               "support": "recommended support, written for a 10 m span",
               "exceeds_unsupported_span": "true if span_m exceeds the upper unsupported span of the class"})
def rmr_support_class(rmr, span_m=None, ground_behaviour="structurally_controlled"):
    """RMR support design (Chapter 15, Bieniawski 1989): class (81-100 I, 61-80 II, 41-60 III, 21-40 IV, below 21 V),
    the approximate maximum unsupported span and stand-up time (Table tab:rmr-span-standup), and the excavation and
    support of Table tab:rmr-support, written for a 10 m span. For another span the table gives the class of support,
    not its quantities; only the bolt length is scaled (rmr_bolt_length). Indicative chart readings only."""
    notes = _check_behaviour(ground_behaviour, "RMR")
    lo, cls, s_lo, s_hi, t, exc, sup = _rmr_row(rmr)
    if rmr != round(rmr) and any(0 < abs(rmr - b) < 1 for b in (21, 41, 61, 81)):
        notes.append(f"RMR {rmr:g} lies between the integer limits of two classes; taken in class {cls}")
    exceeds = None
    if span_m is not None:
        exceeds = span_m > s_hi
        if abs(span_m - 10) > 2:
            notes.append(f"span {span_m:g} m: the support table is written for 10 m and gives the class of support, "
                         "not its quantities; scale the bolt length only")
    return {"rmr_class": cls, "max_span_min_m": s_lo, "max_span_max_m": s_hi, "standup_time": t,
            "excavation": exc, "support": sup, "exceeds_unsupported_span": exceeds, "notes": notes}


@tool("rmr_bolt_length", chapters="15", book_ref="fig:bolt-length-span",
      summary="RMR bolt length for a span of 6 to 18 m: L = 0.125B + 2.25 and L = 0.3B, the longer adopted",
      params={"span_m": {"type": "number", "exclusiveMinimum": 0, "description": "span B of the opening (m)"}},
      returns={"l_linear_m": "L = 0.125 B + 2.25 (m)", "l_proportional_m": "L = 0.3 B (m)",
               "l_adopted_m": "the longer of the two (m)", "crossing_span_m": "span at which the two agree (m)"})
def rmr_bolt_length(span_m):
    """Bolt length for the RMR support recommendation scaled to the span (Chapter 15): L = 0.125 B + 2.25 or
    L = 0.3 B, L and B in metres. Both are computed and the longer adopted, unless the shorter can be justified
    against local experience. They cross at B = 12.9 m. Valid for a span B between 6 and 18 m only."""
    if not 6 <= span_m <= 18:
        raise ToolError(f"span {span_m:g} m: the RMR bolt length relations are in use for spans of 6 to 18 m only")
    l1, l2, la = _bolts(span_m)
    return {"l_linear_m": l1, "l_proportional_m": l2, "l_adopted_m": la, "crossing_span_m": 2.25 / (0.3 - 0.125),
            "notes": []}


# ---------------------------------------------------------------------------
# Q-system
# ---------------------------------------------------------------------------

@tool("q_support_dimensions", chapters="15", book_ref="sec:q-support-design",
      summary="Q-chart entry: ESR, equivalent dimension D_e = span/ESR (roof and wall), Q_wall and maximum unsupported span",
      params={"q": {"type": "number", "minimum": 0.001, "maximum": 1000, "description": "rock mass quality Q (-)"},
              "span_m": {"type": "number", "exclusiveMinimum": 0, "description": "physical span of the roof (m)"},
              "esr": {"type": "number", "exclusiveMinimum": 0, "default": None,
                      "description": "excavation support ratio; or give excavation_type"},
              "excavation_type": {"type": "string", "enum": list(_ESR), "default": None,
                                  "description": "excavation type of Table tab:esr, used to set the ESR"},
              "wall_height_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                "description": "wall height (m), for the wall design"},
              **BEHAVIOUR},
      returns={"esr": "excavation support ratio used (-)", "de_roof_m": "equivalent dimension of the roof, span/ESR (m)",
               "q_wall": "wall rating: 5Q (Q > 10), 2.5Q (0.1 < Q <= 10), Q (Q <= 0.1) (-)",
               "de_wall_m": "equivalent dimension of the walls, wall height/ESR (m)",
               "span_max_m": "maximum unsupported span 2 ESR Q^0.4 (m)",
               "exceeds_unsupported_span": "true if the span exceeds span_max_m",
               "bolt_length_entry_m": "span with which the bolt-length axis (drawn for ESR 1) is entered: the "
                                      "PHYSICAL span, not D_e (m)",
               "q_quality": "quality class of Q (Chapter 10)"})
def q_support_dimensions(q, span_m, esr=None, excavation_type=None, wall_height_m=None,
                         ground_behaviour="structurally_controlled"):
    """Quantities with which the Q-system support chart is entered (Chapter 15, Barton et al. 1974, 1994):
    D_e = span (or wall height)/ESR, ESR from Table tab:esr (1.0 major tunnel, 0.8 railway station, ...); walls use
    Q_wall = 5Q where Q > 10, 2.5Q where 0.1 < Q <= 10, Q where Q <= 0.1 (the book leaves Q = 10 and Q = 0.1 open;
    the lower branch is taken); maximum unsupported span 2 ESR Q^0.4 (m).
    The bolt-length axis is drawn for ESR 1, so it is entered with the physical span. The chart reading itself
    (category, bolt spacing and length) is not computed: see q_support_category_table. Q from 0.001 to 1000."""
    notes = _check_behaviour(ground_behaviour, "Q-system")
    if esr is None and excavation_type is None:
        raise ToolError("the equivalent dimension needs the ESR: give esr or the excavation_type (Table tab:esr)")
    if esr is None:
        lo, hi = _ESR[excavation_type]
        if lo != hi:
            raise ToolError(f"ESR for '{excavation_type}' ranges from {lo:g} to {hi:g}: choose a value and give esr")
        esr = lo
    elif excavation_type is not None:
        lo, hi = _ESR[excavation_type]
        if not lo <= esr <= hi:
            notes.append(f"ESR {esr:g} differs from Table tab:esr for '{excavation_type}' ({lo:g}-{hi:g})")
    q_wall = 5 * q if q > 10 else (2.5 * q if q > 0.1 else q)
    if q in (10, 0.1):
        notes.append(f"Q = {q:g}: the book's wall rule is open at this value; the lower branch is taken")
    de = span_m / esr
    smax = 2 * esr * q ** 0.4
    return {"esr": esr, "de_roof_m": de, "q_wall": q_wall,
            "de_wall_m": None if wall_height_m is None else wall_height_m / esr,
            "span_max_m": smax, "exceeds_unsupported_span": span_m > smax, "bolt_length_entry_m": span_m,
            "q_quality": _q_quality(q), "notes": notes}


@tool("q_support_category_table", chapters="15", book_ref="tab:q-support-categories",
      summary="Description of a Q-system support category (1 to 9) read from the chart",
      params={"category": {"type": "integer", "minimum": 1, "maximum": 9,
                           "description": "support category read from the Q chart (1 to 9)"}},
      returns={"description": "support of the category", "sprayed_concrete_min_cm": "lower sprayed concrete "
               "thickness (cm), null if none", "sprayed_concrete_max_cm": "upper thickness (cm), null if open or none",
               "ribs": "reinforced ribs of sprayed concrete: none, RRS I or RRS II"})
def q_support_category_table(category):
    """Simplified Q-system support categories (Chapter 15, Table tab:q-support-categories): 1 unsupported or spot
    bolting ... 5 fibre-reinforced sprayed concrete 9-12 cm + bolting ... 8 cast concrete lining, 9 special
    evaluation. The category itself is read from the Q chart (Q against D_e), which the book does not print."""
    sc = _QCAT_SC.get(category, (None, None))
    ribs = "RRS I" if category == 6 else ("RRS II" if category == 7 else "none")
    return {"description": _QCAT[category], "sprayed_concrete_min_cm": sc[0], "sprayed_concrete_max_cm": sc[1],
            "ribs": ribs, "notes": []}


# ---------------------------------------------------------------------------
# Uncertainty of the ratings
# ---------------------------------------------------------------------------

@tool("empirical_rating_uncertainty", chapters="15", book_ref="fig:rating-uncertainty",
      summary="Class of an RMR or Q rating at its central value and at its bounds: does the class change?",
      params={"system": {"type": "string", "enum": ["rmr", "q"], "description": "rating system"},
              "value": {"type": "number", "exclusiveMinimum": 0, "description": "central rating (-)"},
              "minus": {"type": "number", "minimum": 0, "default": None,
                        "description": "uncertainty below the value, in rating units (-)"},
              "plus": {"type": "number", "minimum": 0, "default": None,
                       "description": "uncertainty above the value, in rating units (-)"},
              "pct": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 100, "default": None,
                      "description": "symmetric perturbation in per cent of the value (the chapter's check uses 10)"}},
      returns={"low": "lower bound (-)", "high": "upper bound (-)",
               "class_scale": "rmr_class (I to V, keyed to the RMR support table) or q_quality_class (Chapter 10 "
                              "quality classes, NOT the Q support categories)",
               "class_central": "class at the value",
               "class_low": "class at the lower bound", "class_high": "class at the upper bound",
               "classes_spanned": "number of classes between the bounds", "class_changes": "true if the bounds "
               "fall in different classes of class_scale",
               "support_class_changes": "RMR: true if the support class changes; Q: null, because the support "
                                        "category is read from the Q chart (Q against D_e), not from the quality "
                                        "class: re-read the chart at each bound"})
def empirical_rating_uncertainty(system, value, minus=None, plus=None, pct=None):
    """Effect of rating uncertainty on the recommendation (Chapter 15): the classes of the rating at its bounds.
    RMR classes V (< 21) to I (81-100), to which the support table is keyed: inside one class only the quantity
    within the class changes; across a boundary the recommendation changes discontinuously. For Q the classes are
    the quality classes of Chapter 10 (limits 0.01, 0.1, 1, 4, 10, 40, 100, 400); the Q support category may change
    and must be re-read from the chart at each bound. Give minus and plus in rating units, or pct."""
    if pct is not None:
        if minus is not None or plus is not None:
            raise ToolError("give either pct or minus/plus, not both")
        minus = plus = value * pct / 100.0
    if minus is None and plus is None:
        raise ToolError("give the uncertainty: minus and/or plus in rating units, or pct")
    minus, plus = minus or 0.0, plus or 0.0
    low, high = value - minus, value + plus
    notes = []
    if system == "rmr":
        if value > 100:
            raise ToolError(f"RMR {value:g} exceeds the RMR scale (0 to 100)")
        if high > 100:
            notes.append(f"upper bound {high:g} clipped at 100, the top of the RMR scale")
            high = 100.0
        if low < 0:
            notes.append(f"lower bound {low:g} clipped at 0, the bottom of the RMR scale")
            low = 0.0
        order = [r[1] for r in reversed(_RMR)]
        cls = lambda x: _rmr_row(x)[1]   # noqa: E731
        scale = "rmr_class"
    else:
        if low <= 0:
            raise ToolError(f"lower bound {low:g}: Q must stay positive; use a perturbation in per cent")
        order = _Q_CLASSES
        cls = _q_quality
        scale = "q_quality_class"
    c0, cl, ch = cls(value), cls(low), cls(high)
    n = order.index(ch) - order.index(cl) + 1
    if system == "rmr":
        support = n > 1
        if support:
            notes.append("the bounds cross an RMR class boundary: the support recommendation changes")
    else:
        support = None
        notes.append(f"the bounds span {n} Q quality class{'es' if n > 1 else ''}; the support category may change, "
                     "so re-read the Q chart (Q against D_e) at each bound")
    return {"low": low, "high": high, "class_scale": scale, "class_central": c0, "class_low": cl, "class_high": ch,
            "classes_spanned": n, "class_changes": n > 1, "support_class_changes": support, "notes": notes}
