"""Chapter 10: rock mass classification (RMR89, the Q-system and the Geological Strength Index).

The rating tables of the chapter (tab:rmr_strength to tab:rmr_classes, tab:q_quality) and the GSI correlations
(sec:geological-strength-index, Appendix E tab:gsi) and the category (b) rows of tab:srf exist only in the book and in the figure script f4.py, so they
are reimplemented here. Band limits follow the chapter's rule (sec:rmr-system): a value lying exactly on a shared
limit is assigned to the band of which it is the lower limit, so an RQD of 90 % rates 20.
"""

from __future__ import annotations

import bisect
import math

from ..core import ToolError, tool

# ---------------------------------------------------------------------------
# Rating tables (Chapter 10)
# ---------------------------------------------------------------------------

# tab:rmr_strength: UCS (MPa) and point load index Is(50) (MPa), paired at a ratio of 25
_R1_UCS_EDGES, _R1_UCS = [1, 5, 25, 50, 100, 250], [0, 1, 2, 4, 7, 12, 15]
_R1_IS_EDGES, _R1_IS = [1, 2, 4, 10], [None, 4, 7, 12, 15]
# tab:rmr_rqd
_R2_EDGES, _R2 = [25, 50, 75, 90], [3, 8, 13, 17, 20]
_R2_DESC = ["very poor", "poor", "fair", "good", "excellent"]
# tab:rmr_spacing (m)
_R3_EDGES, _R3 = [0.06, 0.2, 0.6, 2.0], [5, 8, 10, 15, 20]
# tab:rmr_condition
_R4 = {"very_rough_unweathered": 30, "slightly_rough_slightly_weathered": 25,
       "slightly_rough_highly_weathered": 20, "slickensided_or_gouge_under_5mm_or_separation_1_5mm": 10,
       "soft_gouge_over_5mm_or_separation_over_5mm": 0}
# tab:rmr_groundwater: by u/sigma_1 (exactly 0 rates 15), by inflow per 10 m (L/min), by general condition
_R5_U_EDGES, _R5_U = [0.1, 0.2, 0.5], [10, 7, 4, 0]
_R5_Q_EDGES, _R5_Q = [10, 25, 125], [10, 7, 4, 0]
_R5_COND = {"completely_dry": 15, "damp": 10, "wet": 7, "dripping": 4, "flowing": 0}
# tab:rmr_classes: lowest RMR of the class (81-100, 61-80, 41-60, 21-40, <21), class, description, cohesion
# (kPa), friction angle (deg)
_RMR_CLASSES = [(81, "I", "Excellent", 400, None, 45, None), (61, "II", "Good", 300, 400, 35, 45),
                (41, "III", "Fair", 200, 300, 25, 35), (21, "IV", "Poor", 100, 200, 15, 25),
                (-math.inf, "V", "Very poor", None, 100, None, 15)]
# tab:q_quality
_Q_EDGES = [0.01, 0.1, 1, 4, 10, 40, 100, 400]
_Q_CLASSES = ["Exceptionally poor", "Extremely poor", "Very poor", "Poor", "Fair", "Good", "Very good",
              "Extremely good", "Exceptionally good"]
# tab:jw: water pressure bands (MPa) and the J_w of the categories in each band; E and F are ranges [min, max]
_JW_BANDS = [(0.1, "A", {"A": 1.0}), (0.25, "B", {"B": 0.66}), (1.0, "C or D", {"C": 0.5, "D": 0.33}),
             (math.inf, "E or F", {"E": [0.1, 0.2], "F": [0.05, 0.1]})]
# tab:srf category (b), competent rock: sigma_ci / sigma_1^IS bands (ascending) and the SRF range of each
_SRF_B_EDGES = [2, 3, 5, 10, 200]
_SRF_B = [("heavy rock burst", "< 2", 200, 400), ("spalling or rock burst", "3-2", 50, 200),
          ("moderate spalling/slabbing", "5-3", 5, 50), ("high stress, very tight structure", "10-5", 0.5, 2),
          ("medium stress, favourable conditions", "200-10", 1.0, 1.0),
          ("low stress, near surface, open joints", "> 200", 2.5, 2.5)]
# Appendix E tab:gsi: structure x surface (good, fair, poor); None = combination does not occur
_GSI_CHART = {"intact_or_massive": [(80, 90), None, None], "blocky": [(65, 80), (55, 70), (40, 55)],
              "very_blocky": [(55, 70), (45, 60), (30, 45)],
              "blocky_disturbed_seamy": [(45, 60), (35, 50), (25, 40)],
              "disintegrated": [(30, 45), (25, 40), (15, 30)], "laminated_sheared": [None, (15, 30), (10, 20)]}
_SURFACE = {"very_good": 0, "good": 0, "fair": 1, "poor": 2, "very_poor": 2}


def _band(x, edges, values):
    """Value of the band holding x; a value on a shared limit takes the band it is the lower limit of."""
    return values[bisect.bisect_right(edges, x)]


def _r1(ucs_mpa, is50_mpa):
    if ucs_mpa is None and is50_mpa is None:
        raise ToolError("R1 needs the uniaxial compressive strength (ucs_mpa) or the point load index (is50_mpa)")
    r_ucs = None if ucs_mpa is None else _band(ucs_mpa, _R1_UCS_EDGES, _R1_UCS)
    r_is = None if is50_mpa is None else _band(is50_mpa, _R1_IS_EDGES, _R1_IS)
    notes = []
    if r_ucs is None:
        if r_is is None:
            raise ToolError(f"Is(50) = {is50_mpa:g} MPa is below 1 MPa, where Table tab:rmr_strength gives no "
                            "point load rating: the uniaxial compressive strength is needed")
        return r_is, "point_load", r_ucs, r_is, notes
    if r_is is not None and r_is != r_ucs:
        notes.append(f"point load gives R1 = {r_is}, UCS gives {r_ucs}: the UCS governs (the table pairs the two "
                     "at a ratio of 25; a one-band disagreement is expected)")
    if r_is is None and is50_mpa is not None:
        notes.append("Is(50) below 1 MPa has no point load rating; the UCS governs")
    return r_ucs, "ucs", r_ucs, r_is, notes


def _priest_hudson(rqd_pct):
    lam = (110.4 - rqd_pct) / 3.68
    if not 6 < lam < 16:
        raise ToolError(f"RQD {rqd_pct:g} % gives lambda = {lam:.1f} joints/m, outside 6 < lambda < 16 (RQD about "
                        "51-88 %) where the linear Priest-Hudson approximation holds; outside it the book says it "
                        "'gives no more than a rough guide': measure the spacing")
    return lam, 1.0 / lam


def _rqd_notes(rqd_pct):
    if rqd_pct <= 1.0:
        return [f"RQD = {rqd_pct:g}: RQD enters as a percentage (70 % is 70, not 0.70); check the input"]
    return []


def _rmr_class(rmr):
    for lo, cls, desc, c_lo, c_hi, f_lo, f_hi in _RMR_CLASSES:
        if rmr >= lo:
            return {"rmr_class": cls, "description": desc, "cohesion_min_kpa": c_lo, "cohesion_max_kpa": c_hi,
                    "friction_min_deg": f_lo, "friction_max_deg": f_hi}
    raise AssertionError


def _gsi_rmr(rmr89):
    if rmr89 <= 23:
        raise ToolError(f"RMR'89 = {rmr89:g}: GSI = RMR'89 - 5 holds only for RMR'89 > 23 (Appendix E); in poor "
                        "ground estimate GSI from the chart (structure and surface condition)")
    return rmr89 - 5


# ---------------------------------------------------------------------------
# RMR89
# ---------------------------------------------------------------------------

STRENGTH = {
    "ucs_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                "description": "uniaxial compressive strength of the intact rock sigma_ci (MPa)"},
    "is50_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                 "description": "point load index Is(50) (MPa), a field substitute for the UCS"},
}
RQD = {"rqd_pct": {"type": "number", "minimum": 0, "maximum": 100,
                   "description": "RQD as a PERCENTAGE (70 % is 70, not 0.70)"}}


@tool("rmr_strength_rating", chapters="10", book_ref="tab:rmr_strength",
      summary="RMR89 rating R1 for intact rock strength from the UCS or the point load index",
      params=STRENGTH,
      returns={"r1": "rating R1 adopted (-)", "governed_by": "ucs or point_load",
               "r1_from_ucs": "rating from the UCS (-)", "r1_from_point_load": "rating from Is(50) (-)"})
def rmr_strength_rating(ucs_mpa=None, is50_mpa=None):
    """RMR89 strength rating R1 (Chapter 10, Table tab:rmr_strength): 15 above 250 MPa UCS (Is50 > 10), 12 for
    100-250 (4-10), 7 for 50-100 (2-4), 4 for 25-50 (1-2), 2, 1 and 0 below. Where both are given the UCS
    governs; a one-band disagreement between the two is expected. Below Is50 = 1 MPa the point load index has no
    rating and the UCS is needed."""
    r1, gov, r_ucs, r_is, notes = _r1(ucs_mpa, is50_mpa)
    return {"r1": r1, "governed_by": gov, "r1_from_ucs": r_ucs, "r1_from_point_load": r_is, "notes": notes}


@tool("rqd_joint_frequency", chapters="10", book_ref="sec:rmr-system",
      summary="Discontinuity frequency and mean spacing from RQD (Priest-Hudson linear), with the RMR R3 rating",
      params=RQD,
      returns={"frequency_per_m": "discontinuity frequency lambda (joints/m)", "spacing_m": "mean spacing 1/lambda (m)",
               "r3": "RMR89 spacing rating of that spacing (-)"})
def rqd_joint_frequency(rqd_pct):
    """Linear approximation of Priest and Hudson (Chapter 10): RQD = 110.4 - 3.68 lambda, s = 1/lambda, used to
    estimate the discontinuity spacing for R3 when it was not measured. Valid only for 6 < lambda < 16 joints/m,
    i.e. RQD between about 51 % and 88 %; outside that range the tool refuses and the spacing must be measured."""
    lam, s = _priest_hudson(rqd_pct)
    return {"frequency_per_m": lam, "spacing_m": s, "r3": _band(s, _R3_EDGES, _R3), "notes": _rqd_notes(rqd_pct)}


@tool("rmr_groundwater_from_pressure", chapters="10", book_ref="sec:classification-field-record",
      summary="Joint water pressure ratio u/sigma_1 from depth, water table and stress ratio; R5 and the Q J_w band",
      params={"depth_m": {"type": "number", "exclusiveMinimum": 0, "description": "depth of the excavation below surface (m)"},
              "water_table_depth_m": {"type": "number", "minimum": 0,
                                      "description": "depth of the water table below surface (m), not the head"},
              "k": {"type": "number", "exclusiveMinimum": 0,
                    "description": "ratio of horizontal to vertical in-situ stress (-)"},
              "unit_weight_kn_m3": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 40,
                                    "description": "unit weight of the rock (kN/m3), not the density in kg/m3"},
              "gamma_w_kn_m3": {"type": "number", "exclusiveMinimum": 0, "default": 9.81,
                                "description": "unit weight of water (kN/m3)"}},
      returns={"u_mpa": "joint water pressure (MPa)", "sigma_v_mpa": "vertical stress (MPa)",
               "sigma1_mpa": "major principal in-situ stress (MPa)", "u_over_sigma1": "pressure ratio (-)",
               "r5": "RMR89 groundwater rating (-)", "jw_category": "Q-system J_w category of the pressure band",
               "jw_options": "J_w of each category of that band, category -> value, or [min, max] for E and F (-)"})
def rmr_groundwater_from_pressure(depth_m, water_table_depth_m, k, unit_weight_kn_m3, gamma_w_kn_m3=9.81):
    """Groundwater rating R5 from the ratio of joint water pressure to the MAJOR principal stress (Chapter 10, the
    limestone example): u = gamma_w (z - z_w), sigma_1 = max(k, 1) gamma z. With k > 1 the vertical stress is the
    minor one and must not be used. Also returns the J_w category band of Table tab:jw for the same pressure,
    assuming the excavation does not drain the joints."""
    head = max(depth_m - water_table_depth_m, 0.0)
    u = gamma_w_kn_m3 * head / 1000.0
    sv = unit_weight_kn_m3 * depth_m / 1000.0
    s1 = max(k, 1.0) * sv
    ratio = u / s1
    r5 = 15 if ratio == 0 else _band(ratio, _R5_U_EDGES, _R5_U)
    for lim, cat, opts in _JW_BANDS:
        if u < lim:
            break
    notes = ["water table below the excavation: completely dry"] if head == 0 else []
    if len(opts) > 1:
        notes.append(f"J_w: the choice within category {cat} rests on the inflow and outwash observed")
    return {"u_mpa": u, "sigma_v_mpa": sv, "sigma1_mpa": s1, "u_over_sigma1": ratio, "r5": r5,
            "jw_category": cat, "jw_options": opts, "notes": notes}


@tool("rmr_from_field_data", chapters="10", book_ref="sec:rmr-system",
      summary="Basic RMR89 from field data (R1-R5), its class, the dry RMR'89 and GSI = RMR'89 - 5",
      params={**STRENGTH, **RQD,
              "spacing_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                            "description": "mean discontinuity spacing (m): give the MEASURED spacing when it is "
                                           "known; only if it was not measured omit it, and it is estimated from "
                                           "RQD (Priest-Hudson, valid for RQD about 51-88 %)"},
              "condition": {"type": "string", "enum": list(_R4),
                            "description": "discontinuity condition row of Table tab:rmr_condition (R4 = 30, 25, 20, 10, 0)"},
              "groundwater_condition": {"type": "string", "enum": list(_R5_COND), "default": None,
                                        "description": "general groundwater condition (R5 = 15, 10, 7, 4, 0)"},
              "inflow_per_10m_l_min": {"type": "number", "minimum": 0, "default": None,
                                       "description": "inflow per 10 m of tunnel length (L/min)"},
              "u_over_sigma1": {"type": "number", "minimum": 0, "default": None,
                                "description": "joint water pressure over the MAJOR principal stress (-)"}},
      returns={"r1": "strength rating", "r2": "RQD rating", "r3": "spacing rating", "r4": "condition rating",
               "r5": "groundwater rating", "rmr_basic": "basic RMR89, sum of R1-R5 (-)",
               "rmr_class": "class I-V of the basic RMR", "rmr89_dry": "RMR'89, R5 set to 15 (-)",
               "gsi": "GSI = RMR'89 - 5 (-), None if RMR'89 <= 23", "spacing_m": "spacing used (m)"})
def rmr_from_field_data(rqd_pct, condition, ucs_mpa=None, is50_mpa=None, spacing_m=None, groundwater_condition=None,
                        inflow_per_10m_l_min=None, u_over_sigma1=None):
    """Rock Mass Rating of Bieniawski (1989), Chapter 10: RMR = R1 + R2 + R3 + R4 + R5 from the intact strength,
    RQD, discontinuity spacing, discontinuity condition and groundwater, without the orientation adjustment (the
    basic RMR). Give exactly one groundwater input. Also returns RMR'89 = RMR_basic - R5 + 15 (dry) and
    GSI = RMR'89 - 5. Ratings on a shared band limit take the band the value is the lower limit of."""
    gw = [v is not None for v in (groundwater_condition, inflow_per_10m_l_min, u_over_sigma1)]
    if sum(gw) != 1:
        raise ToolError("give exactly one groundwater input: groundwater_condition, inflow_per_10m_l_min or "
                        "u_over_sigma1" + (" (several given; choose the one that governs)" if sum(gw) > 1 else ""))
    r1, gov, _, _, notes = _r1(ucs_mpa, is50_mpa)
    notes += _rqd_notes(rqd_pct)
    r2 = _band(rqd_pct, _R2_EDGES, _R2)
    if spacing_m is None:
        _, spacing_m = _priest_hudson(rqd_pct)
        notes.append(f"spacing estimated from RQD by Priest-Hudson: {spacing_m:.3f} m")
    r3 = _band(spacing_m, _R3_EDGES, _R3)
    r4 = _R4[condition]
    if groundwater_condition is not None:
        r5 = _R5_COND[groundwater_condition]
    elif inflow_per_10m_l_min is not None:
        r5 = 15 if inflow_per_10m_l_min == 0 else _band(inflow_per_10m_l_min, _R5_Q_EDGES, _R5_Q)
    else:
        r5 = 15 if u_over_sigma1 == 0 else _band(u_over_sigma1, _R5_U_EDGES, _R5_U)
    basic = r1 + r2 + r3 + r4 + r5
    dry = basic - r5 + 15
    gsi = dry - 5 if dry > 23 else None
    if gsi is None:
        notes.append("RMR'89 <= 23: GSI = RMR'89 - 5 does not apply; use the GSI chart")
    cls = _rmr_class(basic)
    return {"r1": r1, "r1_governed_by": gov, "r2": r2, "r3": r3, "r4": r4, "r5": r5, "rmr_basic": basic,
            "rmr_class": cls["rmr_class"], "description": cls["description"], "rmr89_dry": dry, "gsi": gsi,
            "spacing_m": spacing_m, "notes": notes}


@tool("rmr_class", chapters="10", book_ref="tab:rmr_classes",
      summary="RMR class (I-V), description and the indicative cohesion and friction ranges of the class",
      params={"rmr": {"type": "number", "minimum": 0, "maximum": 100, "description": "Rock Mass Rating (-)"}},
      returns={"rmr_class": "I to V", "description": "Excellent to Very poor",
               "cohesion_min_kpa": "lower cohesion of the class (kPa)", "cohesion_max_kpa": "upper (kPa)",
               "friction_min_deg": "lower friction angle (deg)", "friction_max_deg": "upper (deg)"})
def rmr_class(rmr):
    """Rock mass class from RMR (Chapter 10, Table tab:rmr_classes): 81-100 I Excellent, 61-80 II Good, 41-60 III
    Fair, 21-40 IV Poor, below 21 V Very poor (a non-integer RMR takes the class whose lowest value it reaches, so
    20.5 is V). The cohesion and friction ranges are indicative back-analysed values
    for broad classes and are no substitute for the Hoek-Brown derivation of Chapter 12."""
    out = _rmr_class(rmr)
    out["notes"] = ["c and phi of the class are indicative only; derive design values from Hoek-Brown (Chapter 12)"]
    if rmr != int(rmr):
        out["notes"].append(f"RMR = {rmr:g} is not an integer; the table's ranges are integer (81-100, ..., <21), "
                            "so the class is taken from the lowest RMR of each class (21, 41, 61, 81)")
    return out


# ---------------------------------------------------------------------------
# Q-system
# ---------------------------------------------------------------------------

QPARAMS = {
    "jn": {"type": "number", "minimum": 0.5, "maximum": 20, "description": "joint set number J_n (Table tab:jn)"},
    "jr": {"type": "number", "minimum": 0.5, "maximum": 4,
           "description": "joint roughness number J_r of the Q-system (Table tab:jr), NOT the RMR condition rating"},
    "ja": {"type": "number", "minimum": 0.75, "maximum": 20, "description": "joint alteration number J_a (Table tab:ja)"},
}


def _q_class(q):
    return _band(q, _Q_EDGES, _Q_CLASSES)


@tool("q_system_value", chapters="10", book_ref="sec:q-system",
      summary="Q = (RQD/Jn)(Jr/Ja)(Jw/SRF): the three quotients, Q, the quality class and Q'",
      params={**RQD, **QPARAMS,
              "jw": {"type": "number", "minimum": 0.05, "maximum": 1, "description": "joint water reduction factor J_w (Table tab:jw)"},
              "srf": {"type": "number", "minimum": 0.5, "maximum": 400, "description": "stress reduction factor SRF (Table tab:srf)"}},
      returns={"q": "rock mass quality Q (-)", "block_size": "RQD/Jn (-)", "inter_block_shear": "Jr/Ja (-)",
               "active_stress": "Jw/SRF (-)", "quality": "class of Table tab:q_quality",
               "q_prime": "Q' = (RQD/Jn)(Jr/Ja), Jw and SRF set to 1 (-)"})
def q_system_value(rqd_pct, jn, jr, ja, jw, srf):
    """Q-system of Barton et al. (1974), Chapter 10: Q = (RQD/Jn) x (Jr/Ja) x (Jw/SRF); block size, inter-block
    shear strength and active stress. RQD enters as a percentage: the decimal form returns a Q one hundred times
    too small. All six parameters are needed; SRF in particular is a judgement and is never assumed. Returns the
    quality class (Exceptionally poor below 0.01 to Exceptionally good above 400) and Q' for the GSI correlation."""
    b, s, a = rqd_pct / jn, jr / ja, jw / srf
    q = b * s * a
    if q <= 0:
        raise ToolError("RQD = 0 gives Q = 0, outside the quality scale")
    return {"q": q, "block_size": b, "inter_block_shear": s, "active_stress": a, "quality": _q_class(q),
            "q_prime": b * s, "notes": _rqd_notes(rqd_pct)}


@tool("q_system_class", chapters="10", book_ref="tab:q_quality",
      summary="Rock mass quality class of a given Q value",
      params={"q": {"type": "number", "exclusiveMinimum": 0, "description": "rock mass quality Q (-)"}},
      returns={"quality": "class of Table tab:q_quality", "q_min": "lower limit of the class (-)",
               "q_max": "upper limit of the class (-)"})
def q_system_class(q):
    """Quality class of Q on the logarithmic scale of Table tab:q_quality (Chapter 10): <0.01 Exceptionally poor,
    0.01-0.1 Extremely poor, 0.1-1 Very poor, 1-4 Poor, 4-10 Fair, 10-40 Good, 40-100 Very good, 100-400 Extremely
    good, >400 Exceptionally good. A value on a limit takes the class it is the lower limit of."""
    i = bisect.bisect_right(_Q_EDGES, q)
    return {"quality": _Q_CLASSES[i], "q_min": _Q_EDGES[i - 1] if i > 0 else None,
            "q_max": _Q_EDGES[i] if i < len(_Q_EDGES) else None}


@tool("q_system_srf_stress_band", chapters="10", book_ref="tab:srf",
      summary="SRF category (b), competent rock: the ratio sigma_ci/sigma_1^IS, its stress row and SRF range",
      params={"sigma_ci_mpa": {"type": "number", "exclusiveMinimum": 0,
                               "description": "uniaxial compressive strength of the intact rock sigma_ci (MPa)"},
              "sigma1_insitu_mpa": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "MAJOR in-situ principal stress sigma_1^IS (MPa): NOT the vertical "
                                                   "stress when k > 1 (then sigma_1 = k gamma z), and NOT the major "
                                                   "principal stress at failure sigma_1^f from a failure criterion"}},
      returns={"ratio": "sigma_ci / sigma_1^IS (-)", "stress_condition": "row of category (b) of Table tab:srf",
               "ratio_band": "the ratio band of that row", "srf_min": "lower SRF of the row (-)",
               "srf_max": "upper SRF of the row (-)"})
def q_system_srf_stress_band(sigma_ci_mpa, sigma1_insitu_mpa):
    """Stress reduction factor of the Q-system for competent rock with stress problems (Chapter 10, Table tab:srf,
    category (b)): the row is read from sigma_ci / sigma_1^IS (> 200: 2.5; 200-10: 1.0; 10-5: 0.5-2; 5-3: 5-50;
    3-2: 50-200; < 2: 200-400). sigma_1^IS is the major IN-SITU principal stress (the demand), not the failure
    stress; with k > 1 it is horizontal. Category (b) applies only to competent rock: where the excavation crosses
    weakness zones, heavily jointed or poorly interlocked rock, category (a) governs whatever the ratio."""
    ratio = sigma_ci_mpa / sigma1_insitu_mpa
    cond, band, lo, hi = _band(ratio, _SRF_B_EDGES, _SRF_B)
    notes = ["category (b) assumes competent rock; weakness zones, heavily jointed or poorly interlocked rock take "
             "category (a) whatever the stress level", "the value within the range is a judgement"]
    if ratio in _SRF_B_EDGES:
        notes.append(f"ratio {ratio:g} lies on a band limit; taken in the band of which it is the lower limit")
    return {"ratio": ratio, "stress_condition": cond, "ratio_band": band, "srf_min": lo, "srf_max": hi,
            "notes": notes}


# ---------------------------------------------------------------------------
# GSI
# ---------------------------------------------------------------------------


@tool("gsi_from_rmr89", chapters=["10", "E"], book_ref="sec:geological-strength-index",
      summary="GSI = RMR'89 - 5 from the dry 1989 rating, or from the basic RMR and its groundwater rating R5",
      params={"rmr89_dry": {"type": "number", "minimum": 0, "maximum": 100, "default": None,
                            "description": "RMR'89: 1989 rating with R5 = 15 (dry) and no orientation adjustment"},
              "rmr_basic": {"type": "number", "minimum": 0, "maximum": 100, "default": None,
                            "description": "basic RMR89 carrying the groundwater rating actually assessed"},
              "r5": {"type": "number", "minimum": 0, "maximum": 15, "default": None,
                     "description": "groundwater rating R5 included in rmr_basic"}},
      returns={"rmr89_dry": "RMR'89 (-)", "gsi": "GSI (-)"})
def gsi_from_rmr89(rmr89_dry=None, rmr_basic=None, r5=None):
    """GSI from the Rock Mass Rating (Chapter 10): GSI = RMR'89 - 5, where RMR'89 = RMR_basic - R5 + 15 is the 1989
    rating with the groundwater rating set to the dry value and no orientation adjustment. Entering the basic RMR
    directly counts the groundwater penalty twice. Valid only for RMR'89 > 23 (Appendix E); below, use the chart."""
    if rmr89_dry is None:
        if rmr_basic is None or r5 is None:
            raise ToolError("give rmr89_dry, or rmr_basic together with the groundwater rating r5 it contains")
        rmr89_dry = rmr_basic - r5 + 15
    elif rmr_basic is not None or r5 is not None:
        raise ToolError("give either rmr89_dry or rmr_basic with r5, not both")
    return {"rmr89_dry": rmr89_dry, "gsi": _gsi_rmr(rmr89_dry)}


@tool("gsi_from_q_prime", chapters=["10", "E"], book_ref="tab:gsi",
      summary="GSI = 9 ln Q' + 44 with Q' = (RQD/Jn)(Jr/Ja), J_w and SRF set to unity",
      params={"q_prime": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "modified quality index Q' (-), NOT Q: Jw and SRF excluded"},
              "rqd_pct": {**RQD["rqd_pct"], "default": None},
              "jn": {**QPARAMS["jn"], "default": None}, "jr": {**QPARAMS["jr"], "default": None},
              "ja": {**QPARAMS["ja"], "default": None}},
      returns={"q_prime": "Q' (-)", "gsi": "GSI (-)"})
def gsi_from_q_prime(q_prime=None, rqd_pct=None, jn=None, jr=None, ja=None):
    """GSI from the Q-system (Appendix E, cross-check of Chapter 10): GSI = 9 ln Q' + 44, where
    Q' = (RQD/Jn)(Jr/Ja) is Q with Jw and SRF set to unity, since GSI excludes groundwater and stress. Give q_prime,
    or the four parameters RQD (%), Jn, Jr, Ja. It agrees with the chart to about five points in competent rock and
    diverges in poor ground, where the chart is preferred. Refuses a GSI outside 0-100."""
    four = [rqd_pct, jn, jr, ja]
    if q_prime is None:
        if any(v is None for v in four):
            raise ToolError("give q_prime, or all of rqd_pct, jn, jr and ja")
        q_prime = rqd_pct / jn * jr / ja
    elif any(v is not None for v in four):
        raise ToolError("give either q_prime or rqd_pct, jn, jr, ja, not both")
    if q_prime <= 0:
        raise ToolError("Q' must be positive")
    gsi = 9 * math.log(q_prime) + 44
    notes = _rqd_notes(rqd_pct) if rqd_pct is not None else []
    if not 0 <= gsi <= 100:
        raise ToolError(f"Q' = {q_prime:g} gives GSI = {gsi:.1f}, outside the GSI scale (GSI = 100 is intact rock, "
                        "Chapter 12; the chart of Table tab:gsi runs from 10 to 90): check Q' and use the chart")
    if not 10 <= gsi <= 90:
        notes.append(f"GSI {gsi:.1f} lies outside the 10-90 span of the chart (Table tab:gsi)")
    notes.append("a cross-check: agrees with the chart to about five points in competent rock and diverges in poor "
                 "ground, where the chart is preferred (Appendix E)")
    return {"q_prime": q_prime, "gsi": gsi, "notes": notes}


@tool("gsi_from_joint_correlations", chapters="10", book_ref="sec:geological-strength-index",
      summary="GSI = 1.5 Jcond89 + RQD/2 and GSI = 52(Jr/Ja)/(1 + Jr/Ja) + RQD/2",
      params={**RQD,
              "jcond89": {"type": "number", "minimum": 0, "maximum": 30, "default": None,
                          "description": "RMR89 discontinuity condition rating R4 (0-30), NOT the Q-system J_r"},
              "jr": {**QPARAMS["jr"], "default": None}, "ja": {**QPARAMS["ja"], "default": None}},
      returns={"gsi_jcond": "GSI from Jcond89 and RQD (-)", "gsi_jr_ja": "GSI from Jr/Ja and RQD (-)"})
def gsi_from_joint_correlations(rqd_pct, jcond89=None, jr=None, ja=None):
    """Two empirical GSI correlations of Chapter 10, used as checks on the chart value:
    GSI = 1.5 Jcond89 + RQD/2, with Jcond89 the RMR condition rating R4; and GSI = 52(Jr/Ja)/(1 + Jr/Ja) + RQD/2
    with the Q-system Jr and Ja. Jcond89 is not Jr: the similar symbols are a known source of error. Give jcond89,
    or jr and ja, or all three."""
    if jcond89 is None and (jr is None or ja is None):
        raise ToolError("give jcond89 (RMR condition rating), or jr and ja (Q-system), or both")
    if (jr is None) != (ja is None):
        raise ToolError("the Jr/Ja correlation needs both jr and ja")
    out = {"gsi_jcond": None if jcond89 is None else 1.5 * jcond89 + rqd_pct / 2,
           "gsi_jr_ja": None if jr is None else 52 * (jr / ja) / (1 + jr / ja) + rqd_pct / 2,
           "notes": _rqd_notes(rqd_pct)}
    if jcond89 is not None and jcond89 <= 4 and jr is None:
        out["notes"].append(f"jcond89 = {jcond89:g} is low for an RMR condition rating (0-30); check it is not J_r")
    return out


@tool("gsi_range_from_structure", chapters=["10", "E"], book_ref="tab:gsi",
      summary="Indicative GSI range from rock mass structure and discontinuity surface condition (the chart)",
      params={"structure": {"type": "string", "enum": list(_GSI_CHART),
                            "description": "structure, from intact or massive to laminated or sheared"},
              "surface": {"type": "string", "enum": list(_SURFACE),
                          "description": "surface condition of Chapter 10 (very good to very poor)"}},
      returns={"gsi_min": "lower GSI of the range (-)", "gsi_max": "upper GSI of the range (-)"})
def gsi_range_from_structure(structure, surface):
    """Chart GSI (Chapter 10, reproduced as Appendix E Table tab:gsi): a RANGE from the structure (intact/massive,
    blocky, very blocky, blocky/disturbed/seamy, disintegrated, laminated/sheared) and the surface condition (very
    good and good collapsed to good; poor and very poor collapsed to poor). The chart value is the primary GSI;
    correlations are checks. Some combinations do not occur."""
    r = _GSI_CHART[structure][_SURFACE[surface]]
    if r is None:
        raise ToolError(f"{structure} with {surface} surfaces does not occur on the GSI chart (Table tab:gsi)")
    return {"gsi_min": r[0], "gsi_max": r[1],
            "notes": ["adopt a representative value within the range, with its descriptive basis recorded"]}
