"""Chapter 4: engineering geology.

Discontinuity shear strength (the Barton JRC-JCS relation printed in Appendix E and the Patton bilinear envelope of
fig:geo-joint-shear), joint wall strength of fresh and weathered walls, weathering grades and the mixed-face screen
of fig:geo-weathering-profile, the problem ground of Table tab:problem-ground, and the three kinds of geological
uncertainty of fig:geo-uncertainty. The joint relations are reimplemented from the figure script
(tools/figs/f1.py, geo_joint_shear), which is not imported; the golden tests check the same numbers.
"""

from __future__ import annotations

import math
import re

from ..core import ToolError, tool

# Plotting limit of the figure script tools/figs/f1.py geo_joint_shear (np.minimum(..., 70.0)); the cap is not
# printed in the book's text, the caption or the Appendix E equation
_PHI_CAP_DEG = 70.0

SIGMA_N = {"type": "number", "exclusiveMinimum": 0,
           "description": "EFFECTIVE normal stress on the joint sigma_n' (MPa): subtract the water pressure in the "
                          "joint from the total normal stress; MPa, not kPa"}
PHI_B = {"type": "number", "exclusiveMinimum": 0, "maximum": 50,
         "description": "basic friction angle phi_b of the clean unweathered surface (deg), Table tab:joint: 25-41"}


@tool("joint_barton_shear", chapters=["4", "E"], book_ref="sec:discontinuities",
      summary="Peak shear strength of a rough unfilled joint from the Barton JRC-JCS relation",
      params={"sigma_n_mpa": SIGMA_N,
              "jrc": {"type": "number", "minimum": 0, "maximum": 20,
                      "description": "joint roughness coefficient JRC (-): 0-2 smooth planar to 18-20 very rough"},
              "jcs_mpa": {"type": "number", "exclusiveMinimum": 0,
                          "description": "joint wall compressive strength JCS (MPa): sigma_ci for a fresh wall, a "
                                         "quarter of it or less for a weathered wall; not the intact strength "
                                         "when the walls are weathered"},
              "phi_b_deg": PHI_B,
              "infill_thickness_mm": {"type": "number", "minimum": 0, "default": 0.0,
                                      "description": "thickness of any infilling (mm); 0 = clean, unfilled"},
              "asperity_amplitude_mm": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                        "description": "amplitude of the asperities (mm); needed when infilled"},
              "joint_length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                 "description": "length of the joint in the field (m), for the scale warning"}},
      returns={"roughness_term_deg": "JRC log10(JCS/sigma_n') (deg), zero at and beyond JCS",
               "phi_peak_deg": "mobilised peak friction angle (deg)", "tau_mpa": "peak shear strength (MPa)",
               "tau_basic_mpa": "strength on the basic friction angle alone (MPa)",
               "angle_capped": "true if the peak angle reached the 70 deg plotting limit of the figure script "
                               "(f1.py geo_joint_shear; not printed in the text)"})
def joint_barton_shear(sigma_n_mpa, jrc, jcs_mpa, phi_b_deg, infill_thickness_mm=0.0, asperity_amplitude_mm=None,
                       joint_length_m=None):
    """Barton (1977) shear strength of a rough UNFILLED joint (Chapter 4, Appendix E):
    tau = sigma_n' tan(phi_b + JRC log10(JCS/sigma_n')). The roughness term falls as the effective normal stress
    rises and vanishes at sigma_n' = JCS; the angle is limited to 70 deg, the plotting limit of the figure script
    (f1.py geo_joint_shear; not printed in the text). Units: MPa, deg. Not valid where an infilling thicker than the
    asperity amplitude decouples the walls: the strength is then that of the infill. JRC from a 100 mm specimen
    overestimates the roughness of a joint several metres across."""
    notes = []
    if infill_thickness_mm > 0:
        if asperity_amplitude_mm is None:
            raise ToolError("the joint is infilled: give the asperity amplitude, since an infill thicker than the "
                            "asperities decouples the walls and the Barton relation then does not apply")
        if infill_thickness_mm > asperity_amplitude_mm:
            raise ToolError(f"infill {infill_thickness_mm:g} mm is thicker than the asperity amplitude "
                            f"{asperity_amplitude_mm:g} mm: the walls are decoupled and the strength is that of the "
                            "infill (clay gouge typically phi' 10-20 deg, little cohesion; Appendix E), not Barton's")
        if infill_thickness_mm == asperity_amplitude_mm:
            notes.append("infill as thick as the asperity amplitude: at the limit of decoupling; the strength may be "
                         "that of the infill, so treat the Barton value with caution")
        notes.append("infill not thicker than the asperity amplitude still reduces the angle; the value is an upper "
                     "bound")
    if sigma_n_mpa >= jcs_mpa:
        rough = 0.0
        notes.append("sigma_n' at or above JCS: the roughness term has vanished, only phi_b remains")
    else:
        rough = jrc * math.log10(jcs_mpa / sigma_n_mpa)
    phi = phi_b_deg + rough
    capped = phi > _PHI_CAP_DEG
    if capped:
        phi = _PHI_CAP_DEG
        notes.append("peak angle capped at 70 deg (very low normal stress): the plotting limit of the figure script "
                     "f1.py geo_joint_shear, not printed in the text")
    if joint_length_m is not None and joint_length_m > 1.0:
        notes.append("roughness is scale-dependent: a JRC measured on a 100 mm specimen overestimates the strength "
                     "of a joint several metres across (Ch 4); no scale correction applied (the 1 m trigger for "
                     "this note is a heuristic, not a book value)")
    return {"roughness_term_deg": rough, "phi_peak_deg": phi,
            "tau_mpa": sigma_n_mpa * math.tan(math.radians(phi)),
            "tau_basic_mpa": sigma_n_mpa * math.tan(math.radians(phi_b_deg)), "angle_capped": capped,
            "notes": notes}


@tool("joint_patton_bilinear", chapters="4", book_ref="sec:discontinuities",
      summary="Shear strength of a rough joint on Patton's bilinear envelope (asperities intact or sheared through)",
      params={"sigma_n_mpa": SIGMA_N, "phi_b_deg": PHI_B,
              "i_deg": {"type": "number", "minimum": 0, "maximum": 45,
                        "description": "asperity (dilation) angle i (deg)"},
              "sigma_n_transition_mpa": {"type": "number", "exclusiveMinimum": 0,
                                         "description": "effective normal stress at which the asperities are "
                                                        "sheared through (MPa)"}},
      returns={"tau_mpa": "shear strength (MPa)", "branch": "asperities_intact or sheared_through",
               "tau_transition_mpa": "strength at the transition (MPa)",
               "intercept_upper_mpa": "shear-stress intercept of the upper branch (MPa)",
               "phi_secant_deg": "secant friction angle atan(tau/sigma_n') (deg)"})
def joint_patton_bilinear(sigma_n_mpa, phi_b_deg, i_deg, sigma_n_transition_mpa):
    """Patton (1966) bilinear envelope as drawn in fig:geo-joint-shear (Chapter 4). Below the transition stress the
    asperities ride over one another: tau = sigma_n' tan(phi_b + i). Above it they are sheared through and the
    envelope continues from the transition point at the basic angle: tau = tau_t + (sigma_n' - sigma_t) tan phi_b.
    Units: MPa, deg. For a continuous relation in JRC and JCS use joint_barton_shear."""
    if phi_b_deg + i_deg >= 90:
        raise ToolError(f"phi_b + i = {phi_b_deg + i_deg:g} deg: the envelope has no finite slope; check the angles")
    tt = sigma_n_transition_mpa * math.tan(math.radians(phi_b_deg + i_deg))
    if sigma_n_mpa <= sigma_n_transition_mpa:
        tau, branch = sigma_n_mpa * math.tan(math.radians(phi_b_deg + i_deg)), "asperities_intact"
    else:
        tau = tt + (sigma_n_mpa - sigma_n_transition_mpa) * math.tan(math.radians(phi_b_deg))
        branch = "sheared_through"
    return {"tau_mpa": tau, "branch": branch, "tau_transition_mpa": tt,
            "intercept_upper_mpa": tt - sigma_n_transition_mpa * math.tan(math.radians(phi_b_deg)),
            "phi_secant_deg": math.degrees(math.atan(tau / sigma_n_mpa))}


@tool("joint_wall_strength", chapters=["4", "E"], book_ref="sec:discontinuities-and-soils",
      summary="Joint wall compressive strength JCS from the intact strength and the wall condition",
      params={"sigma_ci_mpa": {"type": "number", "exclusiveMinimum": 0,
                               "description": "uniaxial compressive strength of the intact rock sigma_ci (MPa)"},
              "wall": {"type": "string", "enum": ["fresh", "weathered"],
                       "description": "condition of the joint walls"}},
      returns={"jcs_mpa": "joint wall compressive strength (MPa); for a weathered wall an upper estimate"})
def joint_wall_strength(sigma_ci_mpa, wall):
    """JCS for the Barton relation (Appendix E, fig:geo-joint-shear): JCS = sigma_ci for fresh walls and falls to a
    quarter of sigma_ci or less for weathered ones. The weathered value returned is the quarter, an upper estimate;
    a measured wall strength (Schmidt hammer) supersedes it. Units: MPa."""
    if wall == "fresh":
        return {"jcs_mpa": sigma_ci_mpa, "notes": []}
    return {"jcs_mpa": 0.25 * sigma_ci_mpa,
            "notes": ["weathered wall: a quarter of sigma_ci or less (Appendix E); measure where it matters"]}


_GRADES = {6: ("VI", "residual_soil"), 5: ("V", "completely_weathered"), 4: ("IV", "highly_weathered"),
           3: ("III", "moderately_weathered"), 2: ("II", "slightly_weathered"), 1: ("I", "fresh")}
_BY_TERM = {t: g for g, (_, t) in _GRADES.items()}
_BY_ROMAN = {r: g for g, (r, _) in _GRADES.items()}


@tool("weathering_grade", chapters="4", book_ref="sec:rock-materials",
      summary="Weathering grade (I fresh to VI residual soil) from its term, or the term from the grade",
      params={"term": {"type": "string", "enum": list(_BY_TERM), "default": None,
                       "description": "weathering term as logged"},
              "grade": {"type": "string", "enum": list(_BY_ROMAN), "default": None,
                        "description": "grade as a roman numeral, I to VI"}},
      returns={"grade": "roman numeral", "grade_number": "1 (fresh) to 6 (residual soil)", "term": "weathering term",
               "soil_like": "true for grades IV to VI, above the rockhead; the division follows the figure script "
                            "of fig:geo-weathering-profile (f1.py geo_weathering draws the rockhead at the base of "
                            "grade IV), not a definition printed in the text"})
def weathering_grade(term=None, grade=None):
    """Weathering profile of Chapter 4: residual soil (VI), completely (V), highly (IV), moderately (III), slightly
    (II) weathered, and fresh rock (I). The rockhead of fig:geo-weathering-profile is drawn at the base of grade IV
    (figure script f1.py geo_weathering), so grades IV to VI are returned as soil-like. A grade is not a proxy for
    strength across a change of lithology."""
    if term is None and grade is None:
        raise ToolError("give the weathering term or the grade")
    g = _BY_TERM[term] if term is not None else _BY_ROMAN[grade]
    if term is not None and grade is not None and _BY_ROMAN[grade] != g:
        raise ToolError(f"term {term} is grade {_GRADES[g][0]}, not {grade}: the two disagree")
    return {"grade": _GRADES[g][0], "grade_number": g, "term": _GRADES[g][1], "soil_like": g >= 4,
            "notes": ["weathering grade is not a proxy for strength across a lithological change"]}


@tool("weathering_face_condition", chapters="4", book_ref="sec:rock-materials",
      summary="Whether a tunnel face is in rock, mixed or in soil-like ground, from the rockhead depth",
      params={"rockhead_depth_m": {"type": "number", "minimum": 0,
                                   "description": "depth below ground to the rockhead (m), drawn at the base of "
                                                  "grade IV in fig:geo-weathering-profile"},
              "axis_depth_m": {"type": "number", "exclusiveMinimum": 0,
                               "description": "depth to the tunnel AXIS (m), not the cover to the crown"},
              "diameter_m": {"type": "number", "exclusiveMinimum": 0,
                             "description": "excavated DIAMETER (m), not the radius"}},
      returns={"face_condition": "rock, mixed or soil_like", "crown_depth_m": "depth to the crown (m)",
               "invert_depth_m": "depth to the invert (m)",
               "soil_height_m": "height of the face in soil-like ground (m)",
               "soil_height_fraction": "soil_height / diameter (-)",
               "rock_cover_m": "rock above the crown (m); 0 if the rockhead is below the crown"})
def weathering_face_condition(rockhead_depth_m, axis_depth_m, diameter_m):
    """Mixed-face screen of fig:geo-weathering-profile (Chapter 4): the face is in rock where the rockhead lies
    above the crown, mixed where it lies between crown and invert, and in soil-like ground where it lies below the
    invert. Crown = axis depth - D/2. Units: m. A rockhead found above the tunnel at boreholes tens of metres apart
    does not exclude a trough between them."""
    crown, invert = axis_depth_m - diameter_m / 2, axis_depth_m + diameter_m / 2
    if crown < 0:
        raise ToolError(f"crown at {crown:g} m: the tunnel would break the surface; check axis depth and diameter")
    if rockhead_depth_m <= crown:
        cond, h = "rock", 0.0
    elif rockhead_depth_m >= invert:
        cond, h = "soil_like", diameter_m
    else:
        cond, h = "mixed", rockhead_depth_m - crown
    notes = ["the rockhead between boreholes may be far more irregular than the holes show"]
    if cond == "rock" and crown - rockhead_depth_m < diameter_m:
        notes.append("less than one diameter of rock above the crown (a screening heuristic, not a book criterion)")
    return {"face_condition": cond, "crown_depth_m": crown, "invert_depth_m": invert, "soil_height_m": h,
            "soil_height_fraction": h / diameter_m, "rock_cover_m": max(crown - rockhead_depth_m, 0.0),
            "notes": notes}


_PROBLEM = {
    "karst_carbonates": {
        "signature": "Carbonate formation with known karst development in the region",
        "consequence": "Solution cavities and conduits up to metres across, filled with air, water or sediment, and "
                       "essentially invisible between boreholes",
        "terms": ["karst", "carbonate", "solution", "conduit", "cave", "doline", "sinkhole", "limestone",
                  "dolomit", "chalk", "marble"]},
    "swelling_ground": {
        "signature": "Mudrock with a recorded swelling history; smectite-rich mudrocks; anhydrite",
        "consequence": "Invert heave that continues for years and can lift a completed lining (anhydrite to gypsum: "
                       "volume increase of roughly 60 per cent on hydration)",
        "terms": ["swell", "smectit", "anhydrite", "gypsum", "heave", "expansive", "mudrock", "mudstone",
                  "claystone", "marl", "shale"]},
    "gas_bearing_strata": {
        "signature": "Coal seam within the influence zone; coal measures and organic-rich sediments",
        "consequence": "Methane and an explosion risk that changes the construction regime",
        "terms": ["coal", "methane", "gas", "organic"]},
    "ultra_weak_heterogeneous": {
        "signature": "Tectonised sequence such as flysch",
        "consequence": "Intact rock testing and conventional classification do not apply; the proportion and "
                       "connectivity of the weak member govern",
        "terms": ["flysch", "tectonised", "tectonized", "melange", "ultra-weak", "heterogeneous"]},
}


@tool("geology_problem_ground", chapters="4", book_ref="tab:problem-ground",
      summary="Problem ground type, desk-study signature and consequence (Table tab:problem-ground)",
      params={"ground_type": {"type": "string", "enum": list(_PROBLEM), "default": None,
                              "description": "row of the table to return"},
              "keyword": {"type": "string", "default": None,
                          "description": "a geological word from the desk study (e.g. a mineral or rock name) "
                                         "to match against the table"}},
      returns={"matches": "rows of tab:problem-ground: ground_type, signature, consequence"})
def geology_problem_ground(ground_type=None, keyword=None):
    """Table tab:problem-ground (Chapter 4): karst carbonates, swelling ground, gas-bearing strata and ultra-weak
    heterogeneous rock masses, each with the signature a desk study can find and its consequence. Give the ground
    type, or a keyword (anhydrite, mudrock, limestone, coal, flysch ...) to find the row it signals; a table term
    must begin a word of the keyword. No match is not evidence that the ground is free of problems."""
    if ground_type is None and not keyword:
        raise ToolError("give a ground_type or a keyword")
    keys = [ground_type] if ground_type is not None else []
    if keyword:
        k = keyword.lower()
        hits = [g for g, r in _PROBLEM.items()
                if any(re.search(r"\b" + re.escape(t), k) for t in r["terms"])]
        keys = [g for g in keys if g in hits] if ground_type is not None else hits
    rows = [{"ground_type": g, "signature": _PROBLEM[g]["signature"], "consequence": _PROBLEM[g]["consequence"]}
            for g in keys]
    if rows:
        notes = ["a match flags the row for checking against its full signature (e.g. known karst development, a "
                 "recorded swelling history); the rock name alone is not a diagnosis"] if keyword else []
    else:
        notes = ["no row of tab:problem-ground matches; that does not show the ground is benign"]
    return {"matches": rows, "notes": notes}


_KINDS = ["positional", "interpretive", "parametric"]


@tool("geology_uncertainty_after", chapters="4", book_ref="sec:geological-hazards",
      summary="Remaining positional, interpretive or parametric uncertainty after n well-placed observations",
      params={"kind": {"type": "string", "enum": _KINDS, "description": "kind of geological uncertainty"},
              "n_observations": {"type": "integer", "minimum": 0,
                                 "description": "number of observations (bracketing holes, or specimens)"},
              "discriminating": {"type": "boolean", "default": False,
                                 "description": "interpretive only: whether a discriminating observation is among them"}},
      returns={"relative_uncertainty": "positional: share of the initial uncertainty; parametric: share of the "
                                       "one-specimen value (-)",
               "ratio_to_material_scatter": "parametric: uncertainty at an unsampled point / material scatter (-)",
               "resolved": "interpretive: true once a discriminating observation is made"})
def geology_uncertainty_after(kind, n_observations, discriminating=False):
    """Three kinds of geological uncertainty (Chapter 4, fig:geo-uncertainty). Positional halves with each hole
    that brackets a boundary: 0.5^n. Interpretive collapses at a discriminating observation, not with the count.
    Parametric at an unsampled point is proportional to sqrt(1 + 1/n) of the material scatter, so it falls only
    towards that scatter and never below it."""
    n = n_observations
    if kind == "positional":
        return {"relative_uncertainty": 0.5 ** n, "notes": ["each hole must bracket the boundary"]}
    if kind == "interpretive":
        return {"resolved": bool(discriminating),
                "notes": ["falls at a discriminating observation, not with the number of observations; carry both "
                          "interpretations until one is made"]}
    if n < 1:
        raise ToolError("parametric uncertainty is undefined with no specimen tested")
    r = math.sqrt(1 + 1 / n)
    return {"relative_uncertainty": r / math.sqrt(2), "ratio_to_material_scatter": r,
            "notes": ["never below the material's own scatter"]}


@tool("geology_observations_needed", chapters="4", book_ref="sec:geological-hazards",
      summary="Observations needed to bring positional or parametric uncertainty to a target",
      params={"kind": {"type": "string", "enum": _KINDS, "description": "kind of geological uncertainty"},
              "target_ratio": {"type": "number", "exclusiveMinimum": 0,
                               "description": "positional: target share of the initial uncertainty (0-1); "
                                              "parametric: target uncertainty at an unsampled point as a multiple "
                                              "of the material's own scatter (> 1)"}},
      returns={"n_needed": "number of well-placed observations (-)", "achieved_ratio": "ratio at n_needed (-)"})
def geology_observations_needed(kind, target_ratio):
    """Inverse of fig:geo-uncertainty (Chapter 4). Positional: smallest n with 0.5^n <= target. Parametric: smallest
    n with sqrt(1 + 1/n) <= target, the target a multiple of the material scatter; a target at or below the scatter
    cannot be reached by any number of specimens. Interpretive: one discriminating observation, placed to test the
    alternatives; adding holes that cannot discriminate does not reduce it."""
    if kind == "positional":
        if target_ratio >= 1:
            return {"n_needed": 0, "achieved_ratio": 1.0, "notes": ["target already met"]}
        n = math.ceil(math.log2(1 / target_ratio) - 1e-12)
        return {"n_needed": n, "achieved_ratio": 0.5 ** n, "notes": ["each hole must bracket the boundary"]}
    if kind == "interpretive":
        return {"n_needed": 1, "achieved_ratio": None,
                "notes": ["one discriminating observation; the count of non-discriminating holes does not matter"]}
    if target_ratio <= 1:
        raise ToolError(f"target {target_ratio:g} x the material scatter: parametric uncertainty falls only towards "
                        "the material's own variability and never below it, whatever the number of specimens")
    n = math.ceil(1 / (target_ratio ** 2 - 1) - 1e-12)
    return {"n_needed": n, "achieved_ratio": math.sqrt(1 + 1 / n), "notes": []}
