"""Chapter 5: site investigation and data reliability.

RQD of a core run (Deere), its descriptive classes, the spread between boreholes, RQD from discontinuity frequency
for randomly spaced joints (Priest and Hudson), the orientation bias of RQD, the sensitivity of rock mass strength
to GSI, and the specific energy of drilling (Teale) for measurement while drilling. The RQD, orientation and MWD
relations exist only in the figure script tools/figs/f2.py and are reimplemented here; the Hoek-Brown constants
reuse geo_platform.rock, as the figure script does.
"""

from __future__ import annotations

import math

from ... import rock
from ..core import ToolError, tool

THRESHOLD_MM = 100.0          # Deere: sound pieces of at least 100 mm count

# Table tab:rqd (Deere 1964); lower bound inclusive
_DEERE = [(90.0, 100.0, "Excellent"), (75.0, 90.0, "Good"), (50.0, 75.0, "Fair"), (25.0, 50.0, "Poor"),
          (0.0, 25.0, "Very poor")]


def _deere(rqd: float) -> tuple[str, float, float, int]:
    """Class name, bounds and rank (0 = Excellent ... 4 = Very poor)."""
    for i, (lo, hi, name) in enumerate(_DEERE):
        if rqd >= lo:
            return name, lo, hi, i
    return _DEERE[-1][2], 0.0, 25.0, len(_DEERE) - 1


def _rqd_from_lambda(lam: float) -> float:
    """RQD (%) for randomly spaced joints at mean frequency lam (1/m), threshold 0.1 m (Priest and Hudson 1976)."""
    x = 0.1 * lam
    return 100.0 * math.exp(-x) * (1.0 + x)


RQD_PCT = {"type": "number", "minimum": 0, "maximum": 100,
           "description": "Rock Quality Designation (%), 0-100, a percentage, not a fraction"}


@tool("rqd_core_run", chapters="5", book_ref="sec:rqd-definition",
      summary="RQD and total core recovery of one core run from the lengths of its pieces (Deere, pieces >= 100 mm)",
      params={
          "pieces_mm": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0}, "minItems": 1,
                        "maxItems": 500,
                        "description": "lengths (mm) of ALL recovered pieces of sound core, short ones included; "
                                       "the tool counts those of at least 100 mm. Do not put soft or weathered "
                                       "pieces here"},
          "soft_pieces_mm": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0}, "default": [],
                             "description": "lengths (mm) of recovered pieces of soft or weathered core; they count "
                                            "in recovery but never in RQD, however long"},
          "run_length_m": {"type": ["number", "null"], "exclusiveMinimum": 0, "maximum": 10, "default": None,
                           "description": "length of the core run (m, NOT mm; a core barrel is at most a few metres), "
                                          "lost core included; the bottom depth of the run minus its top depth, "
                                          "not the depth itself. Give this or lost_core_mm"},
          "lost_core_mm": {"type": ["number", "null"], "minimum": 0, "default": None,
                           "description": "length of core lost in the run (mm); it stays in the run length. Give "
                                          "this (0 if none was lost) or run_length_m; with neither the run length "
                                          "is unknown"}},
      returns={"rqd_pct": "Rock Quality Designation (%)", "rqd_class": "Deere class (tab:rqd)",
               "tcr_pct": "total core recovery (%)", "counted_mm": "sum of sound pieces >= 100 mm (mm)",
               "recovered_mm": "recovered core, sound and soft (mm)", "run_length_mm": "run length used (mm)",
               "lost_core_mm": "lost core (mm)"})
def rqd_core_run(pieces_mm, soft_pieces_mm=(), run_length_m=None, lost_core_mm=None):
    """Deere's RQD of one core run (Chapter 5): RQD = 100 x (sum of sound pieces >= 100 mm)/(length of the run).
    Soft or weathered pieces never count, however long; lost core is not recovered but stays in the run length, so
    ignoring it inflates the index. Give the run length, or the lost core (0 if none) and the tool adds it to the
    recovered length; with neither the tool refuses. Also returns the total core recovery and the Deere class.
    Lengths in mm, run length in m."""
    pieces = [float(x) for x in pieces_mm]
    soft = [float(x) for x in (soft_pieces_mm or [])]
    recovered = sum(pieces) + sum(soft)
    if run_length_m is None and lost_core_mm is None:
        raise ToolError("neither run_length_m nor lost_core_mm given: the run length is unknown, and taking it as "
                        "the recovered core would assume no core loss and inflate RQD; give the length of the run "
                        "(m) or the lost core (mm, 0 if none)")
    if run_length_m is None:
        run = recovered + lost_core_mm
        notes = [] if lost_core_mm > 0 else ["lost core stated as 0: run length is the recovered length "
                                             "(100 per cent recovery)"]
    else:
        run = 1000.0 * run_length_m
        notes = []
        if recovered > run * 1.001:
            raise ToolError(f"recovered core {recovered:.0f} mm exceeds the run length {run:.0f} mm: the log is "
                            "self-contradictory (check the run length and its unit, m)")
        lost_implied = run - recovered
        if lost_core_mm is not None and abs(lost_implied - lost_core_mm) > max(5.0, 0.01 * run):
            raise ToolError(f"run length {run:.0f} mm, recovered {recovered:.0f} mm implies {lost_implied:.0f} mm "
                            f"of lost core, not the {lost_core_mm:.0f} mm stated: the log is self-contradictory")
        lost_core_mm = lost_implied
    counted = sum(x for x in pieces if x >= THRESHOLD_MM)
    rqd = 100.0 * counted / run
    name, lo, hi, _ = _deere(rqd)
    if any(x >= THRESHOLD_MM for x in soft):
        notes.append("soft or weathered pieces of 100 mm or more excluded from RQD")
    tcr = 100.0 * recovered / run
    if tcr < 85:
        notes.append(f"core recovery {tcr:.0f} per cent: the lost core is likely the weakest ground")
    return {"rqd_pct": rqd, "rqd_class": name, "class_lower_pct": lo, "class_upper_pct": hi, "tcr_pct": tcr,
            "counted_mm": counted, "recovered_mm": recovered, "run_length_mm": run, "lost_core_mm": lost_core_mm,
            "notes": notes}


@tool("rqd_deere_class", chapters="5", book_ref="tab:rqd",
      summary="Descriptive class of an RQD value (Deere 1964): Excellent, Good, Fair, Poor, Very poor",
      params={"rqd_pct": RQD_PCT},
      returns={"rqd_class": "Deere class", "class_lower_pct": "lower bound of the class (%)",
               "class_upper_pct": "upper bound of the class (%)"})
def rqd_deere_class(rqd_pct):
    """Deere's classes of Table tab:rqd: 90-100 Excellent, 75-90 Good, 50-75 Fair, 25-50 Poor, < 25 Very poor.
    The printed ranges share their end points; this tool assigns a value on a boundary to the higher class, a
    convention of the tool, not printed in tab:rqd. RQD is a geometric index only: the class says nothing of joint
    condition, orientation, intact strength or deformability."""
    name, lo, hi, _ = _deere(rqd_pct)
    notes = (["value on a class boundary of tab:rqd, which prints shared end points: assigned to the higher class "
              "by the tool's convention"] if rqd_pct in (25, 50, 75, 90) else [])
    return {"rqd_class": name, "class_lower_pct": lo, "class_upper_pct": hi, "notes": notes}


@tool("rqd_borehole_spread", chapters="5", book_ref="tab:borehole",
      summary="Spread of the RQD values that several boreholes log for one unit or interval, and their Deere classes",
      params={"rqd_values_pct": {"type": "array", "items": RQD_PCT, "minItems": 2, "maxItems": 50,
                                 "description": "RQD (%) of the same interval or unit from different boreholes"}},
      returns={"spread_points": "max - min RQD (percentage points)", "rqd_min_pct": "lowest RQD (%)",
               "rqd_max_pct": "highest RQD (%)", "rqd_mean_pct": "mean RQD (%)", "classes": "Deere class of each value",
               "class_steps": "number of Deere classes between the lowest and the highest value"})
def rqd_borehole_spread(rqd_values_pct):
    """Compares the RQD that several holes return for one unit or depth interval (Chapter 5, Table tab:borehole):
    the spread in points, the Deere class of each and how many classes apart the extremes fall. A unit parameter
    summarises this distribution; one hole samples it once, so design takes a characteristic value."""
    vals = [float(v) for v in rqd_values_pct]
    lo, hi = min(vals), max(vals)
    return {"spread_points": hi - lo, "rqd_min_pct": lo, "rqd_max_pct": hi, "rqd_mean_pct": sum(vals) / len(vals),
            "classes": [_deere(v)[0] for v in vals], "class_steps": _deere(lo)[3] - _deere(hi)[3],
            "notes": [f"{len(vals)} holes: a sample of the distribution, not the distribution"]}


@tool("rqd_priest_hudson", chapters="5", book_ref="fig:rqd-orientation-bias",
      summary="RQD expected along a line from the discontinuity frequency, randomly spaced joints (Priest and Hudson)",
      params={"frequency_per_m": {"type": "number", "minimum": 0,
                                  "description": "discontinuity frequency along the hole, lambda (joints per metre); "
                                                 "the INVERSE of the mean spacing, not the spacing in m"}},
      returns={"rqd_pct": "RQD (%)", "rqd_class": "Deere class", "mean_spacing_m": "1/lambda (m)"})
def rqd_priest_hudson(frequency_per_m):
    """RQD = 100 e^(-0.1 lambda)(1 + 0.1 lambda), lambda the number of joints per metre along the hole, for randomly
    (negative exponentially) spaced joints and the 0.1 m threshold (Priest and Hudson 1976, Chapter 5). lambda is
    the frequency seen along the hole: for an inclined hole through several sets use rqd_directional_bias."""
    lam = frequency_per_m
    rqd = _rqd_from_lambda(lam)
    notes = ["assumes randomly spaced joints; regularly spaced joints do not follow this relation"]
    if lam > 30:
        notes.append("very high frequency: little core of 100 mm survives, RQD is near its floor")
    return {"rqd_pct": rqd, "rqd_class": _deere(rqd)[0],
            "mean_spacing_m": (1.0 / lam) if lam > 0 else None, "notes": notes}


@tool("rqd_directional_bias", chapters="5", book_ref="sec:orientation-bias",
      summary="Frequency and RQD seen by a hole crossing several joint sets at given angles to their normals",
      params={"set_frequencies_per_m": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 1,
                                        "maxItems": 10,
                                        "description": "true frequency of each set, measured along its normal "
                                                       "(joints per metre), not the spacing"},
              "angles_to_normal_deg": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 180},
                                       "minItems": 1, "maxItems": 10,
                                       "description": "angle (deg) between the hole axis and the normal of each set, "
                                                      "same order; 0 = hole perpendicular to the joints, 90 = parallel"}},
      returns={"frequency_per_m": "frequency along the hole, lambda (1/m)", "rqd_pct": "RQD (%)",
               "rqd_class": "Deere class", "set_contributions_per_m": "lambda_i |cos delta_i| of each set (1/m)"})
def rqd_directional_bias(set_frequencies_per_m, angles_to_normal_deg):
    """Orientation bias of RQD (Chapter 5): lambda = sum of each set's frequency times |cos| of the angle between the
    hole and the set normal, then RQD = 100 e^(-0.1 lambda)(1 + 0.1 lambda) for randomly spaced joints. A hole
    parallel to a set (90 deg) does not see it, so RQD is always a value measured along one direction."""
    if len(set_frequencies_per_m) != len(angles_to_normal_deg):
        raise ToolError(f"{len(set_frequencies_per_m)} set frequencies but {len(angles_to_normal_deg)} angles: give "
                        "one angle to the normal for each set")
    parts = [f * abs(math.cos(math.radians(d))) for f, d in zip(set_frequencies_per_m, angles_to_normal_deg)]
    lam = sum(parts)
    rqd = _rqd_from_lambda(lam)
    notes = [f"set {i + 1} is nearly parallel to the hole and barely sampled"
             for i, d in enumerate(angles_to_normal_deg) if abs(math.cos(math.radians(d))) < 0.1]
    return {"frequency_per_m": lam, "rqd_pct": rqd, "rqd_class": _deere(rqd)[0], "set_contributions_per_m": parts,
            "notes": notes}


@tool("rqd_inclined_hole", chapters="5", book_ref="fig:rqd-orientation-bias",
      summary="RQD of a hole at an inclination through horizontal bedding and a sub-vertical set (orientation bias)",
      params={"bedding_frequency_per_m": {"type": "number", "minimum": 0,
                                          "description": "frequency of the horizontal bedding (joints per metre), not "
                                                         "the spacing"},
              "subvertical_frequency_per_m": {"type": "number", "minimum": 0,
                                              "description": "frequency of the sub-vertical set (joints per metre)"},
              "hole_inclination_deg": {"type": "number", "minimum": 0, "maximum": 90,
                                       "description": "inclination of the hole FROM THE VERTICAL (deg): 0 = vertical, "
                                                      "90 = horizontal; not the plunge, which is measured from the "
                                                      "horizontal"}},
      returns={"frequency_per_m": "lambda along the hole (1/m)", "rqd_pct": "RQD of the hole (%)",
               "rqd_class": "Deere class", "rqd_vertical_pct": "RQD of a vertical hole (%)",
               "rqd_horizontal_pct": "RQD of a horizontal hole (%)",
               "rqd_min_pct": "lowest RQD of any inclination (%)",
               "inclination_at_min_deg": "inclination giving the lowest RQD (deg from vertical)"})
def rqd_inclined_hole(bedding_frequency_per_m, subvertical_frequency_per_m, hole_inclination_deg):
    """The orientation-bias case of Figure fig:rqd-orientation-bias: lambda(theta) = lambda_b cos theta +
    lambda_v sin theta for a hole inclined theta from the vertical in the plane normal to the sub-vertical set, then
    RQD = 100 e^(-0.1 lambda)(1 + 0.1 lambda). Returns the RQD at theta and at the vertical, the horizontal and the
    worst inclination. Both values are correct for their direction; neither alone characterises the rock mass."""
    lb, lv = bedding_frequency_per_m, subvertical_frequency_per_m
    t = math.radians(hole_inclination_deg)
    lam = lb * math.cos(t) + lv * math.sin(t)
    rqd = _rqd_from_lambda(lam)
    t_min = math.degrees(math.atan2(lv, lb)) if (lb > 0 or lv > 0) else 0.0
    rqd_min = _rqd_from_lambda(math.hypot(lb, lv))
    return {"frequency_per_m": lam, "rqd_pct": rqd, "rqd_class": _deere(rqd)[0],
            "rqd_vertical_pct": _rqd_from_lambda(lb), "rqd_horizontal_pct": _rqd_from_lambda(lv),
            "rqd_min_pct": rqd_min, "inclination_at_min_deg": t_min,
            "notes": ["hole assumed in the vertical plane normal to the strike of the sub-vertical set",
                      "randomly spaced joints assumed (Priest and Hudson)"]}


@tool("investigation_gsi_sensitivity", chapters="5", book_ref="tab:sensitivity",
      summary="Change in rock mass strength sigma_cm = sigma_ci s^a (Hoek-Brown) between two GSI values",
      params={"gsi_base": {"type": "number", "minimum": 0, "maximum": 100,
                           "description": "GSI of the reference case, the value the change is measured FROM"},
              "gsi_alt": {"type": "number", "minimum": 0, "maximum": 100,
                          "description": "GSI of the compared case, the value the change is measured TO"},
              "sigma_ci_mpa": {"type": ["number", "null"], "exclusiveMinimum": 0, "default": None,
                               "description": "intact uniaxial compressive strength (MPa); needed only for the "
                                              "absolute strengths, not for the ratio"},
              "mi": {"type": ["number", "null"], "exclusiveMinimum": 0, "default": None,
                     "description": "intact material constant m_i; needed only for m_b"},
              "d": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.0,
                    "description": "disturbance factor D (0 undisturbed to 1)"}},
      returns={"s_base": "s at gsi_base", "a_base": "a_HB at gsi_base", "mb_base": "m_b at gsi_base (if m_i given)",
               "s_alt": "s at gsi_alt", "a_alt": "a_HB at gsi_alt", "mb_alt": "m_b at gsi_alt (if m_i given)",
               "sigma_cm_base_mpa": "sigma_cm at gsi_base (MPa, if sigma_ci given)",
               "sigma_cm_alt_mpa": "sigma_cm at gsi_alt (MPa, if sigma_ci given)",
               "strength_ratio": "sigma_cm(alt)/sigma_cm(base) (-)",
               "change_pct": "100 (ratio - 1): percentage change from base to alt (%)"})
def investigation_gsi_sensitivity(gsi_base, gsi_alt, sigma_ci_mpa=None, mi=None, d=0.0):
    """Sensitivity of rock mass strength to GSI (Chapter 5, Table tab:sensitivity), generalised Hoek-Brown:
    m_b = m_i e^((GSI-100)/(28-14D)), s = e^((GSI-100)/(9-3D)), a = 1/2 + (e^(-GSI/15) - e^(-20/3))/6 and
    sigma_cm = sigma_ci s^a. The ratio does not involve sigma_ci or m_i, so it holds for any rock at the same GSI
    and D. The change is measured from gsi_base to gsi_alt: change_pct = 100 (sigma_cm(alt)/sigma_cm(base) - 1),
    a percentage of the base value."""
    hb0 = rock.hb_constants(gsi_base, mi if mi is not None else 1.0, d)
    hb1 = rock.hb_constants(gsi_alt, mi if mi is not None else 1.0, d)
    ratio = (hb1.s ** hb1.a) / (hb0.s ** hb0.a)
    out = {"s_base": hb0.s, "a_base": hb0.a, "s_alt": hb1.s, "a_alt": hb1.a, "strength_ratio": ratio,
           "change_pct": 100.0 * (ratio - 1.0), "notes": []}
    if mi is not None:
        out.update(mb_base=hb0.mb, mb_alt=hb1.mb)
    if sigma_ci_mpa is not None:
        out.update(sigma_cm_base_mpa=rock.rock_mass_ucs(sigma_ci_mpa, hb0),
                   sigma_cm_alt_mpa=rock.rock_mass_ucs(sigma_ci_mpa, hb1))
    else:
        out["notes"].append("sigma_ci not given: ratio and percentage only")
    if min(gsi_base, gsi_alt) < 35:
        out["notes"].append("GSI below 35: a_HB departs from 0.5 and the change per 10 points grows as GSI falls "
                            "(factor about 2.0 from 25 to 35, against 1.8 from 45 to 55)")
    return out


@tool("mwd_specific_energy", chapters="5", book_ref="sec:mwd-parameters",
      summary="Specific energy of rotary drilling (Teale 1965) from MWD feed force, torque, rotation and penetration",
      params={"hole_diameter_mm": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "hole (bit) DIAMETER (mm), not the radius"},
              "feed_force_kn": {"type": "number", "minimum": 0, "description": "feed force F (kN)"},
              "torque_nm": {"type": "number", "minimum": 0, "description": "rotation torque T (N m, not kN m)"},
              "rotation_rpm": {"type": "number", "minimum": 0,
                               "description": "rotation speed N (revolutions per MINUTE)"},
              "penetration_m_min": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "penetration rate u (m per MINUTE, not m/h or mm/s)"},
              "percussive": {"type": "boolean", "default": False,
                             "description": "true for percussive (hammer) drilling: the tool then refuses, because "
                                            "Teale's rotary form lacks the energy of the blows, which the book says "
                                            "must be logged for a complete index"}},
      returns={"specific_energy_mj_m3": "e_s (MJ/m3 = MPa)", "thrust_term_mj_m3": "F/A (MJ/m3)",
               "rotary_term_mj_m3": "2 pi N T/(A u) (MJ/m3)", "rotary_share_pct": "rotary term / e_s (%)",
               "hole_area_m2": "cross-section A (m2)"})
def mwd_specific_energy(hole_diameter_mm, feed_force_kn, torque_nm, rotation_rpm, penetration_m_min,
                        percussive=False):
    """Teale's specific energy for rotary drilling (Chapter 5): e_s = F/A + 2 pi N T/(A u), the work done per unit
    volume excavated, in MJ/m3 (= MPa). Normalises the logged parameters for the operator and the machine. For
    percussive drilling the energy of the blows must be logged and added; the tool refuses that case."""
    if percussive:
        raise ToolError("percussive drilling: Teale's rotary expression omits the energy of the blows, which the rig "
                        "must log for a complete specific energy; the rotary form does not apply")
    area = math.pi * (hole_diameter_mm / 1000.0) ** 2 / 4.0
    thrust = feed_force_kn * 1e3 / area / 1e6
    n_rev_s = rotation_rpm / 60.0
    u_m_s = penetration_m_min / 60.0
    rotary = 2.0 * math.pi * n_rev_s * torque_nm / (area * u_m_s) / 1e6
    total = thrust + rotary
    notes = []
    if hole_diameter_mm > 400:
        notes.append("diameter above 400 mm: check the unit (mm) and that this is a drill hole")
    return {"specific_energy_mj_m3": total, "thrust_term_mj_m3": thrust, "rotary_term_mj_m3": rotary,
            "rotary_share_pct": 100.0 * rotary / total if total > 0 else None, "hole_area_m2": area, "notes": notes}
