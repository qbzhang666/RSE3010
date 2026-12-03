"""Appendix E (typical material constants) and Appendix G (codes, standards and guidance) as lookup tools.

The tables are transcribed from backmatter/appendix-g-material-constants.tex (printed as Appendix E) and
backmatter/appendix-i-codes-standards.tex (printed as Appendix G). They are typical ranges for checking a measured
value and for preliminary study, not design values, and the tools say so. Rock and soil names are matched by their
words, so "micritic limestone" and "Limestone, micritic" find the same row; a name the table does not print is
refused with the list of names it does print.
"""

from __future__ import annotations

import re

from ..core import ToolError, tool

_STOP = {"rock", "the", "a", "an", "of", "and", "type", "intact", "fully"}


def _words(s: str) -> frozenset:
    s = re.sub(r"(\d)\s*mm\b", r"\1mm", str(s).lower())          # "25 mm" and "25mm" read alike
    return frozenset(w for w in re.sub(r"[^a-z0-9]+", " ", s).split() if w not in _STOP)


def _match(name: str, table: dict, aliases: dict, what: str):
    """Row key of ``table`` whose words equal the words of ``name`` (aliases map extra word sets to a key)."""
    w = _words(name)
    for key in table:
        if w == _words(key):
            return key
    for alias, key in aliases.items():
        if w == _words(alias):
            return key
    raise ToolError(f"{what} '{name}' is not printed in the table; the table lists: {', '.join(table)}")


# ---------------------------------------------------------------------------
# Appendix E, Table tab:intact-props
# ---------------------------------------------------------------------------

# rock: (sigma_ci MPa), (E_i GPa), (nu), (unit weight kN/m3)
_INTACT = {
    "granite": ((100, 250), (40, 70), (0.15, 0.25), (26, 27)),
    "basalt": ((100, 300), (40, 80), (0.15, 0.25), (27, 30)),
    "sandstone": ((20, 170), (5, 40), (0.15, 0.30), (22, 26)),
    "limestone": ((30, 250), (20, 70), (0.15, 0.30), (24, 27)),
    "siltstone": ((10, 120), (5, 30), (0.15, 0.30), (23, 26)),
    "shale mudstone": ((5, 100), (2, 20), (0.20, 0.35), (22, 26)),
    "gneiss": ((80, 250), (30, 70), (0.15, 0.25), (26, 29)),
    "schist": ((20, 150), (5, 50), (0.15, 0.30), (25, 28)),
    "slate": ((60, 250), (20, 60), (0.15, 0.25), (26, 28)),
}
_INTACT_ALIAS = {"shale": "shale mudstone", "mudstone": "shale mudstone"}
_ANISOTROPIC = {"schist", "slate", "shale mudstone", "phyllite"}


def _where(v, lo, hi):
    return "below" if v < lo else "above" if v > hi else "within"


@tool("constants_intact_rock", chapters="E", book_ref="tab:intact-props",
      summary="Indicative intact rock properties by rock type (sigma_ci, E_i, nu, unit weight) and a plausibility check",
      params={"rock_type": {"type": "string",
                            "description": "rock type as printed: granite, basalt, sandstone, limestone, siltstone, "
                                           "shale (or mudstone), gneiss, schist, slate"},
              "sigma_ci_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "measured uniaxial compressive strength to check (MPa, not kPa or psi)"},
              "ei_gpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "measured intact Young's modulus to check (GPa, not MPa)"},
              "nu": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "default": None,
                     "description": "measured Poisson's ratio to check"},
              "unit_weight_kn_m3": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                    "description": "measured UNIT WEIGHT (kN/m3) to check; a density in kg/m3 must "
                                                   "be converted (x 9.81/1000)"}},
      returns={"sigma_ci_min_mpa": "lower end of sigma_ci (MPa)", "sigma_ci_max_mpa": "upper end (MPa)",
               "ei_min_gpa": "lower end of E_i (GPa)", "ei_max_gpa": "upper end (GPa)",
               "nu_min": "lower Poisson's ratio", "nu_max": "upper Poisson's ratio",
               "unit_weight_min_kn_m3": "lower unit weight (kN/m3)", "unit_weight_max_kn_m3": "upper (kN/m3)",
               "mr_min": "modulus ratio E_i/sigma_ci implied end for end, lower (-)", "mr_max": "upper (-)",
               "ei_est_min_gpa": "E_i = MR_min sigma_ci estimated from the given sigma_ci (GPa)",
               "ei_est_max_gpa": "E_i = MR_max sigma_ci (GPa)",
               "mr_measured": "E_i/sigma_ci of the given pair (-), when both are given",
               "mr_check": "mr_measured against the end-for-end range: within, below or above",
               "checks": "for each value given: within, below or above the range",
               "implausible": "names of the given values outside the range", "plausible": "true if none outside"})
def constants_intact_rock(rock_type, sigma_ci_mpa=None, ei_gpa=None, nu=None, unit_weight_kn_m3=None):
    """Indicative intact rock properties of Appendix E (Table tab:intact-props): ranges of sigma_ci (MPa), E_i (GPa),
    nu and unit weight (kN/m3) by rock type, and the modulus ratio MR = E_i/sigma_ci implied by taking the ranges end
    for end (E_i,min/sigma_ci,min and E_i,max/sigma_ci,max). Where E_i has not been measured, E_i = MR sigma_ci gives
    its range from a given sigma_ci; given both, the measured MR is checked against the range. Given measured values,
    says which lie outside the range. The table identifies an implausible value; it does not supply a design value."""
    key = _match(rock_type, _INTACT, _INTACT_ALIAS, "rock type")
    (s0, s1), (e0, e1), (n0, n1), (g0, g1) = _INTACT[key]
    mr = sorted((e0 * 1000 / s0, e1 * 1000 / s1))
    checks = {}
    for name, v, lo, hi in (("sigma_ci_mpa", sigma_ci_mpa, s0, s1), ("ei_gpa", ei_gpa, e0, e1),
                            ("nu", nu, n0, n1), ("unit_weight_kn_m3", unit_weight_kn_m3, g0, g1)):
        if v is not None:
            checks[name] = _where(v, lo, hi)
    out = {}
    if sigma_ci_mpa is not None:
        out.update(ei_est_min_gpa=mr[0] * sigma_ci_mpa / 1000, ei_est_max_gpa=mr[1] * sigma_ci_mpa / 1000)
        if ei_gpa is not None:
            out["mr_measured"] = ei_gpa * 1000 / sigma_ci_mpa
            out["mr_check"] = _where(out["mr_measured"], mr[0], mr[1])
    bad = [k for k, v in checks.items() if v != "within"]
    notes = ["typical range for checking, not a design value"]
    if key in _ANISOTROPIC:
        notes.append("anisotropic rock: the range spans the variation with the angle between loading and fabric")
    if unit_weight_kn_m3 is not None and unit_weight_kn_m3 > 100:
        notes.append("unit weight above 100 kN/m3: was a density in kg/m3 given?")
    if sigma_ci_mpa is not None and ei_gpa is None:
        notes.append("E_i estimated as MR sigma_ci with the end-for-end MR range; a measured E_i takes precedence")
    return {"rock_type": key, "sigma_ci_min_mpa": s0, "sigma_ci_max_mpa": s1, "ei_min_gpa": e0, "ei_max_gpa": e1,
            "nu_min": n0, "nu_max": n1, "unit_weight_min_kn_m3": g0, "unit_weight_max_kn_m3": g1,
            "mr_min": mr[0], "mr_max": mr[1], **out, "checks": checks, "implausible": bad,
            "plausible": not bad if checks else None, "notes": notes}


# ---------------------------------------------------------------------------
# Appendix E, Table tab:mi
# ---------------------------------------------------------------------------

_MI = {"granite": 32, "granodiorite": 29, "diorite": 25, "gabbro": 27, "basalt": 25, "rhyolite": 25,
       "andesite": 25, "gneiss": 28, "schist": 12, "phyllite": 7, "amphibolite": 26, "sandstone": 17,
       "siltstone": 7, "claystone": 4, "greywacke": 18, "limestone crystalline": 12, "limestone micritic": 9,
       "dolomite": 9, "marble": 9, "quartzite": 20, "slate": 7, "chalk": 7}
_MI_ALIAS = {"graywacke": "greywacke", "crystalline limestone": "limestone crystalline",
             "micritic limestone": "limestone micritic"}
_FOLIATED = {"gneiss", "schist", "phyllite", "slate"}
# Ch 11 line 687: rocks not in Ch 11 Table tab:mi_values are in App E Table tab:mi, so the two tables together are
# the book's m_i list. These two rows are printed only in Ch 11 (c11-rock-mechanics.tex lines 711-712).
_MI_CH11 = {"mudstone": (4, 2), "shale": (6, 2)}


@tool("constants_hb_mi", chapters="E", book_ref="tab:mi",
      summary="Hoek-Brown constant m_i of intact rock by rock type (Appendix E table)",
      params={"rock_type": {"type": "string",
                            "description": "rock type as printed, e.g. granite, granodiorite, greywacke, claystone; "
                                           "limestone must carry its texture: 'crystalline limestone' or "
                                           "'micritic limestone'; mudstone and shale come from Chapter 11"}},
      returns={"mi": "Hoek-Brown constant m_i (-)", "rock_type": "the row matched"})
def constants_hb_mi(rock_type):
    """Hoek-Brown m_i of Appendix E (Table tab:mi): the curvature of the intact failure envelope by rock type and
    texture. Values are approximate, quoted with an uncertainty of a few units; foliated rocks are quoted for loading
    normal to the fabric and fall substantially at an unfavourable angle. Limestone needs its texture (crystalline 12,
    micritic 9). Mudstone (4) and shale (6), printed only in Chapter 11 Table tab:mi_values, are returned with a note;
    hoek_brown_intact_mi gives the Chapter 11 +/- ranges. A rock in neither table is refused: the appendix says to
    interpolate by texture and mineralogy, not by name."""
    if _words(rock_type) == _words("limestone"):
        raise ToolError("the limestone texture is needed to choose the row: Table tab:mi lists crystalline "
                        "limestone (m_i 12) and micritic limestone (m_i 9); ask which")
    for name, (mi, pm) in _MI_CH11.items():
        if _words(rock_type) == _words(name):
            return {"rock_type": name, "mi": mi,
                    "notes": [f"{name} is not in Appendix E Table tab:mi; m_i = {mi} +/- {pm} from Chapter 11 Table "
                              "tab:mi_values (see hoek_brown_intact_mi)",
                              "approximate: quoted with an uncertainty of a few units"]}
    try:
        key = _match(rock_type, _MI, _MI_ALIAS, "rock type")
    except ToolError as e:
        raise ToolError(f"{e}. For a rock not listed, interpolate by texture and mineralogy rather than by name: "
                        "coarse-grained crystalline rocks tend to high m_i, fine-grained clay-rich rocks to low") from None
    notes = ["approximate: quoted with an uncertainty of a few units"]
    if key in _FOLIATED:
        notes.append("foliated rock: value for loading normal to the fabric; lower at an unfavourable angle")
    return {"rock_type": key, "mi": _MI[key], "notes": notes}


# ---------------------------------------------------------------------------
# Appendix E, Table tab:joint
# ---------------------------------------------------------------------------

_PHI_B = {"granite": (29, 35), "basalt": (31, 38), "limestone": (31, 37), "dolomite": (27, 35), "gneiss": (26, 29),
          "sandstone": (26, 35), "siltstone": (27, 31), "shale": (27, 32), "slate": (25, 30), "chalk": (30, 41)}


@tool("constants_joint_basic_friction", chapters="E", book_ref="tab:joint",
      summary="Basic friction angle phi_b of clean unweathered joint surfaces by rock, or the strength of clay infill",
      params={"rock_type": {"type": "string", "description": "rock type as printed: granite, basalt, limestone, "
                                                             "dolomite, gneiss, sandstone, siltstone, shale, slate, chalk"},
              "infilled": {"type": "boolean", "default": False,
                           "description": "true if a clay gouge infill is thicker than the asperity amplitude"}},
      returns={"phi_b_min_deg": "lower basic friction angle (deg)", "phi_b_max_deg": "upper (deg)",
               "phi_infill_min_deg": "clay gouge friction, lower (deg), when infilled",
               "phi_infill_max_deg": "clay gouge friction, upper (deg)", "governs": "surface or infill"})
def constants_joint_basic_friction(rock_type, infilled=False):
    """Basic friction angle phi_b of Appendix E (Table tab:joint) for clean, unweathered surfaces; residual angles of
    weathered surfaces are several degrees lower. Where a clay infill is thicker than the asperity amplitude, the
    surfaces are decoupled and the infill governs: phi' = 10 to 20 deg with little or no cohesion. The roughness term
    JRC log10(JCS/sigma_n') is added to phi_b by the Barton relation (joint_barton_shear)."""
    key = _match(rock_type, _PHI_B, {}, "rock type")
    lo, hi = _PHI_B[key]
    out = {"rock_type": key, "phi_b_min_deg": lo, "phi_b_max_deg": hi, "governs": "surface",
           "notes": ["clean unweathered surface; weathered (residual) angles are several degrees lower"]}
    if infilled:
        out.update(phi_infill_min_deg=10, phi_infill_max_deg=20, governs="infill")
        out["notes"].append("infill thicker than the asperities: the clay gouge governs, c' about zero")
    return out


# ---------------------------------------------------------------------------
# Appendix E, Table tab:soil-params
# ---------------------------------------------------------------------------

# soil: phi' (deg), c' (kPa), E' (MPa), s_u (kPa) or None
_SOIL = {"loose sand": ((28, 32), (0, 0), (10, 25), None),
         "dense sand": ((35, 45), (0, 0), (50, 150), None),
         "gravel": ((35, 45), (0, 0), (60, 200), None),
         "soft clay": ((18, 25), (0, 10), (2, 10), (20, 40)),
         "stiff clay": ((20, 28), (5, 30), (20, 60), (75, 150)),
         "hard clay residual": ((24, 32), (10, 50), (40, 150), (150, None))}
_SOIL_ALIAS = {"hard clay": "hard clay residual", "residual clay": "hard clay residual",
               "residual soil": "hard clay residual"}
SOFT_SU_KPA, STIFF_SU_KPA, HARD_SU_KPA = 40.0, 75.0, 150.0


def _clay_row(su_kpa: float) -> str:
    # tab:soil-params prints soft clay s_u 20--40 and stiff clay 75--150 kPa, so both ends belong to a row
    if su_kpa <= SOFT_SU_KPA:
        return "soft clay"
    if su_kpa < STIFF_SU_KPA:
        raise ToolError(f"s_u = {su_kpa:g} kPa is firm clay (between 40 and 75 kPa), which lies between the soft and "
                        "stiff clay rows; Appendix E tabulates no row for it")
    return "stiff clay" if su_kpa <= HARD_SU_KPA else "hard clay residual"


@tool("constants_soil_parameters", chapters="E", book_ref="tab:soil-params",
      summary="Indicative drained phi', c', E' and undrained s_u of tunnelling soils; clay row chosen from s_u",
      params={"soil": {"type": "string",
                       "description": "loose sand, dense sand, gravel, soft clay, stiff clay, hard clay (residual), "
                                      "or 'clay' with su_kpa to pick the row"},
              "su_kpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "undrained shear strength s_u in kPa (not MPa)"}},
      returns={"soil": "row used", "phi_min_deg": "drained phi', lower (deg)", "phi_max_deg": "upper (deg)",
               "c_min_kpa": "c', lower (kPa)", "c_max_kpa": "upper (kPa)", "e_min_mpa": "E', lower (MPa)",
               "e_max_mpa": "upper (MPa)", "su_min_kpa": "s_u, lower (kPa)", "su_max_kpa": "upper (kPa), None = open",
               "e0_min_mpa": "small-strain stiffness 3 x E'_min (MPa)", "e0_max_mpa": "5 x E'_max (MPa)"})
def constants_soil_parameters(soil, su_kpa=None):
    """Indicative soil parameters of Appendix E (Table tab:soil-params): drained phi', c' and E' for long-term
    conditions and undrained s_u of clays. Clay is soft up to 40 kPa and stiff from 75 kPa (the printed rows);
    firm clay strictly between has no row and is refused. Small-strain stiffness outside the yield zone is 3 to 5
    times E' (caption): e0_min = 3 E'_min and e0_max = 5 E'_max are derived from that factor. Face
    stability in clay during excavation is a total-stress check on s_u, not on phi' and c'."""
    w = _words(soil)
    if w == _words("clay"):
        if su_kpa is None:
            raise ToolError("'clay' needs su_kpa (or name the row: soft, stiff or hard clay)")
        key = _clay_row(su_kpa)
    else:
        key = _match(soil, _SOIL, _SOIL_ALIAS, "soil")
        if su_kpa is not None and key in ("soft clay", "stiff clay", "hard clay residual"):
            row = _clay_row(su_kpa)
            if row != key:
                raise ToolError(f"'{soil}' contradicts s_u = {su_kpa:g} kPa, which is {row} in Appendix E "
                                "(soft up to 40 kPa, stiff from 75 kPa)")
    (p0, p1), (c0, c1), (e0, e1), su = _SOIL[key]
    out = {"soil": key, "phi_min_deg": p0, "phi_max_deg": p1, "c_min_kpa": c0, "c_max_kpa": c1,
           "e_min_mpa": e0, "e_max_mpa": e1, "e0_min_mpa": 3 * e0, "e0_max_mpa": 5 * e1,
           "notes": ["drained values apply to long-term conditions; typical ranges, not design values"]}
    if su is not None:
        out.update(su_min_kpa=su[0], su_max_kpa=su[1])
        out["notes"].append("face stability in clay during excavation is a total-stress check on s_u")
    if su_kpa is not None and su_kpa < 1:
        out["notes"].append("s_u below 1 kPa: was it given in MPa?")
    return out


# ---------------------------------------------------------------------------
# Appendix E, Table tab:support-props and the text on steel sets
# ---------------------------------------------------------------------------

_SUPPORT = {"grouted rebar 20mm": (130, 180, "kN", "bar yield load"),
            "grouted rebar 25mm": (200, 280, "kN", "bar yield load"),
            "friction bolt split set": (40, 100, "kN", "low capacity, high deformability"),
            "expandable friction bolt": (100, 200, "kN", ""),
            "cable single strand": (200, 260, "kN", ""),
            "cable multi strand anchor": (500, 2000, "kN", "pre-tensioned; long free length"),
            "energy absorbing bolt": (100, 200, "kN", "rated in kJ, not kN: 20 to 50 kJ typical"),
            "welded mesh": (20, 40, "kN/m", "brittle failure at welds"),
            "chain link mesh": (30, 60, "kN/m", "large deformation capacity")}
_SUPPORT_ALIAS = {"rebar 20mm": "grouted rebar 20mm", "grouted rebar bolt 20mm": "grouted rebar 20mm",
                  "rebar bolt 20mm": "grouted rebar 20mm", "rebar 25mm": "grouted rebar 25mm",
                  "grouted rebar bolt 25mm": "grouted rebar 25mm", "rebar bolt 25mm": "grouted rebar 25mm",
                  "grouted rebar bolts 25mm": "grouted rebar 25mm", "grouted rebar bolts 20mm": "grouted rebar 20mm",
                  "split set": "friction bolt split set", "friction bolt": "friction bolt split set",
                  "split set bolt": "friction bolt split set", "swellex": "expandable friction bolt",
                  "single strand cable": "cable single strand", "multi strand cable": "cable multi strand anchor",
                  "multi strand anchor": "cable multi strand anchor", "energy absorbing": "energy absorbing bolt",
                  "yielding bolt": "energy absorbing bolt", "mesh welded": "welded mesh",
                  "chain link": "chain link mesh", "chainlink mesh": "chain link mesh"}


@tool("constants_support_capacity", chapters="E", book_ref="tab:support-props",
      summary="Representative capacity of a support element (bolts, cables, mesh), with its unit",
      params={"element": {"type": "string",
                          "description": "grouted rebar 20mm, grouted rebar 25mm, friction bolt split set, expandable "
                                         "friction bolt, cable single strand, cable multi strand anchor, energy "
                                         "absorbing bolt, welded mesh, chain link mesh"}},
      returns={"capacity_min_kn": "lower capacity (kN), bolts and cables", "capacity_max_kn": "upper (kN)",
               "capacity_min_kn_m": "lower capacity (kN/m), mesh", "capacity_max_kn_m": "upper (kN/m), mesh",
               "capacity_min": "lower capacity, in capacity_unit", "capacity_max": "upper capacity",
               "capacity_unit": "kN for bolts and cables, kN/m for mesh",
               "energy_min_kj": "energy rating, lower (kJ), energy-absorbing bolts only", "energy_max_kj": "upper (kJ)"})
def constants_support_capacity(element):
    """Representative support element capacities of Appendix E (Table tab:support-props). Rebar values are the bar
    yield load, which scales with bar area; an installed bar may give less where a short embedment lets the bond
    govern. Mesh is in kN/m. An energy-absorbing bolt is rated in kJ (20 to 50 kJ), not in kN."""
    key = _match(element, _SUPPORT, _SUPPORT_ALIAS, "element")
    lo, hi, unit, rem = _SUPPORT[key]
    sfx = "kn" if unit == "kN" else "kn_m"
    out = {"element": key, f"capacity_min_{sfx}": lo, f"capacity_max_{sfx}": hi, "capacity_min": lo,
           "capacity_max": hi, "capacity_unit": unit, "remarks": rem,
           "notes": ["representative range, not a design value"]}
    if _words(element) == _words("friction bolt"):
        out["notes"].append("a bare 'friction bolt' is read as the split set (40-100 kN); the expandable friction "
                            "bolt row gives 100-200 kN")
    if key == "energy absorbing bolt":
        out.update(energy_min_kj=20, energy_max_kj=50)
    if key.startswith("grouted rebar"):
        out["notes"].append("bar yield load; a short embedment lets the bond govern before the bar yields")
    return out


@tool("constants_steel_set_ranges", chapters="E", book_ref="sec:support-elements-and-concrete",
      summary="Typical modulus, yield stress, section area and spacing of steel sets, and a check of given values",
      params={"area_cm2": {"type": "number", "exclusiveMinimum": 0, "default": None,
                           "description": "section area (cm2, not mm2)"},
              "yield_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None, "description": "yield stress (MPa)"},
              "spacing_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                            "description": "longitudinal spacing (m)"}},
      returns={"es_min_gpa": "steel modulus, lower (GPa)", "es_max_gpa": "upper (GPa)",
               "yield_min_mpa": "yield stress, lower (MPa)", "yield_max_mpa": "upper (MPa)",
               "area_min_cm2": "section area, lower (cm2)", "area_max_cm2": "upper (cm2)",
               "spacing_min_m": "spacing, lower (m)", "spacing_max_m": "upper (m)",
               "checks": "for each value given: within, below or above"})
def constants_steel_set_ranges(area_cm2=None, yield_mpa=None, spacing_m=None):
    """Steel-set constants of Appendix E (sec:support-elements-and-concrete) for the steel-set expressions of
    Appendix D: modulus 200 to 210 GPa, yield stress 275 to 355 MPa, section area about 30 to 80 cm2, longitudinal
    spacing 0.75 to 1.5 m. Given values are checked against these ranges."""
    rng = {"area_cm2": (30, 80), "yield_mpa": (275, 355), "spacing_m": (0.75, 1.5)}
    checks = {k: _where(v, *rng[k]) for k, v in (("area_cm2", area_cm2), ("yield_mpa", yield_mpa),
                                                  ("spacing_m", spacing_m)) if v is not None}
    notes = []
    if area_cm2 is not None and area_cm2 > 1000:
        notes.append("area above 1000 cm2: was it given in mm2?")
    return {"es_min_gpa": 200, "es_max_gpa": 210, "yield_min_mpa": 275, "yield_max_mpa": 355,
            "area_min_cm2": 30, "area_max_cm2": 80, "spacing_min_m": 0.75, "spacing_max_m": 1.5,
            "checks": checks, "notes": notes}


# ---------------------------------------------------------------------------
# Appendix E, concrete and sprayed concrete
# ---------------------------------------------------------------------------

# age (h): (strength MPa), (modulus GPa) or None. The accelerated series is printed to one day only; at 28 days
# the book prints the modulus (25-30 GPa) of the accelerated mix and the SPECIFIED strength 30-45 MPa, which is not a
# point of the accelerated series (accelerator lowers long-term strength by 15-30 % against the unaccelerated mix).
_SHOT_AGE = [(1, (0.2, 0.5), None), (3, (1, 3), None), (12, (5, 10), None), (24, (15, 25), (10, 10))]
_SHOT_28D_H = 672


@tool("constants_sprayed_concrete_early", chapters="E", book_ref="sec:support-elements-and-concrete",
      summary="Early strength (and modulus) of wet-mix accelerated sprayed concrete at an age in HOURS, up to one day",
      params={"age_h": {"type": "number", "exclusiveMinimum": 0,
                        "description": "age since spraying in HOURS (1 day = 24 h, 28 days = 672 h)"}},
      returns={"strength_min_mpa": "compressive strength, lower (MPa), ages up to 24 h",
               "strength_max_mpa": "upper (MPa)", "strength_mid_mpa": "mid-range (MPa)",
               "modulus_min_gpa": "modulus, lower (GPa), where printed (24 h and 28 days)",
               "modulus_max_gpa": "upper (GPa)", "printed_age_h": "the printed age(s) used (h)",
               "specified_strength_min_mpa": "at 28 days only: the SPECIFIED 28-day strength, lower (MPa), not the "
                                             "strength of the accelerated mix",
               "specified_strength_max_mpa": "upper (MPa)"})
def constants_sprayed_concrete_early(age_h):
    """Indicative early strength of wet-mix accelerated sprayed concrete (Appendix E): 0.2-0.5 MPa at 1 h, 1-3 MPa at
    3 h, 5-10 MPa at 12 h and 15-25 MPa at one day; modulus about 10 GPa at one day and 25-30 GPa at 28 days. Between
    printed ages the tool brackets (lower end of the earlier age, upper end of the later) rather than interpolating.
    The strength series stops at one day: at 28 days (672 h) only the modulus and the SPECIFIED strength 30-45 MPa are
    printed, and accelerator lowers long-term strength by 15-30 % (constants_accelerated_design_strength); ages
    between one and 28 days are refused. The creep coefficient of young sprayed concrete is 2 to 3."""
    notes = ["young sprayed concrete creeps (coefficient of order 2 to 3): early load relaxes"]
    last = _SHOT_AGE[-1][0]
    if last < age_h < _SHOT_28D_H:
        raise ToolError(f"Appendix E prints the early strength of accelerated sprayed concrete up to one day (24 h) "
                        f"and the 28-day (672 h) modulus; it prints no value at {age_h:g} h")
    if age_h >= _SHOT_28D_H:
        notes.append("28 days: the 30-45 MPa is the specified strength; accelerator dosage reduces long-term strength "
                     "by 15 to 30 per cent relative to the unaccelerated mix (constants_accelerated_design_strength)")
        if age_h > _SHOT_28D_H:
            notes.append("beyond 28 days: no later value is printed; the 28-day values are returned")
        return {"printed_age_h": [_SHOT_28D_H], "specified_strength_min_mpa": 30, "specified_strength_max_mpa": 45,
                "modulus_min_gpa": 25, "modulus_max_gpa": 30, "notes": notes}
    exact = [r for r in _SHOT_AGE if abs(r[0] - age_h) < 1e-9]
    if exact:
        a, (s0, s1), mod = exact[0]
        out = {"printed_age_h": [a], "strength_min_mpa": s0, "strength_max_mpa": s1}
    elif age_h < _SHOT_AGE[0][0]:
        mod = None
        out = {"printed_age_h": [0, 1], "strength_min_mpa": 0.0, "strength_max_mpa": _SHOT_AGE[0][1][1]}
        notes.append("younger than the earliest printed age (1 h): bracketed between zero and the 1 h value")
    else:
        lo = max(r for r in _SHOT_AGE if r[0] < age_h)
        hi = min(r for r in _SHOT_AGE if r[0] > age_h)
        mod = None
        out = {"printed_age_h": [lo[0], hi[0]], "strength_min_mpa": lo[1][0], "strength_max_mpa": hi[1][1]}
        notes.append(f"{age_h:g} h is not a printed age: bracketed by {lo[0]} h and {hi[0]} h, not interpolated")
    out["strength_mid_mpa"] = 0.5 * (out["strength_min_mpa"] + out["strength_max_mpa"])
    if mod is not None:
        out.update(modulus_min_gpa=mod[0], modulus_max_gpa=mod[1])
    if age_h < 2 and age_h != 1:
        notes.append("an age below 2 h: was the age given in days?")
    out["notes"] = notes
    return out


_LINING = {"sprayed concrete": {"strength": (30, 45), "modulus": (25, 30)},
           "precast segment": {"strength": (45, 60), "fibre": (30, 45)}}


@tool("constants_lining_concrete", chapters="E", book_ref="sec:support-elements-and-concrete",
      summary="Specified 28-day strength of sprayed concrete or precast segments, fibre dosage and modulus",
      params={"material": {"type": "string", "enum": ["sprayed_concrete", "precast_segment"],
                           "description": "sprayed_concrete (shotcrete lining) or precast_segment (segmental "
                                          "lining)"}},
      returns={"strength_min_mpa": "specified 28-day strength, lower (MPa)", "strength_max_mpa": "upper (MPa)",
               "modulus_min_gpa": "28-day modulus, lower (GPa), sprayed concrete",
               "modulus_max_gpa": "upper (GPa)", "fibre_min_kg_m3": "steel fibre dosage, lower (kg/m3), segments",
               "fibre_max_kg_m3": "upper (kg/m3)"})
def constants_lining_concrete(material):
    """Lining concrete of Appendix E: sprayed concrete is specified at 30 to 45 MPa at 28 days (modulus 25 to 30 GPa);
    precast segments at 45 to 60 MPa with 30 to 45 kg/m3 of steel fibre, residual flexural strength rather than
    dosage being the specified performance. The accelerator loss of sprayed concrete belongs in the design strength
    (constants_accelerated_design_strength)."""
    d = _LINING[material.replace("_", " ")]
    out = {"material": material, "strength_min_mpa": d["strength"][0], "strength_max_mpa": d["strength"][1],
           "notes": []}
    if "modulus" in d:
        out.update(modulus_min_gpa=d["modulus"][0], modulus_max_gpa=d["modulus"][1])
        out["notes"].append("accelerator dosage reduces long-term strength by 15 to 30 per cent")
    if "fibre" in d:
        out.update(fibre_min_kg_m3=d["fibre"][0], fibre_max_kg_m3=d["fibre"][1])
        out["notes"].append("specify residual flexural strength, not fibre dosage")
    return out


@tool("constants_accelerated_design_strength", chapters="E", book_ref="sec:support-elements-and-concrete",
      summary="Design strength of accelerated sprayed concrete: specified strength less the 15-30 % accelerator loss",
      params={"f_spec_mpa": {"type": "number", "exclusiveMinimum": 0,
                             "description": "specified 28-day strength of the unaccelerated mix (MPa)"},
              "reduction_pct": {"type": "number", "minimum": 0, "default": None,
                                "description": "accelerator strength loss in PER CENT (20 for a fifth, not 0.2); "
                                             "omit to use the printed 15 to 30 per cent"}},
      returns={"f_design_mpa": "design strength at the given loss (MPa)",
               "f_design_min_mpa": "at 30 per cent loss (MPa)", "f_design_max_mpa": "at 15 per cent loss (MPa)"})
def constants_accelerated_design_strength(f_spec_mpa, reduction_pct=None):
    """Accelerated sprayed concrete (Appendix E): accelerator dosage reduces long-term strength by 15 to 30 per cent
    relative to the unaccelerated mix, an allowance that belongs in the design strength rather than in the test
    results. The book prints no equation: f_design = f_spec (1 - r) is this tool's reading of that text. Without a
    loss the printed range gives f_design,min (30 %) and f_design,max (15 %)."""
    notes = []
    if reduction_pct is None:
        lo, hi = f_spec_mpa * 0.70, f_spec_mpa * 0.85
        out = {"f_design_min_mpa": lo, "f_design_max_mpa": hi, "f_design_mpa": None}
    else:
        if reduction_pct >= 100:
            raise ToolError(f"a strength loss of {reduction_pct:g} per cent leaves no strength; give the loss in per cent")
        if reduction_pct < 1:
            notes.append(f"loss {reduction_pct:g} per cent: was a fraction given instead of a percentage?")
        elif not 15 <= reduction_pct <= 30:
            notes.append("loss outside the printed 15 to 30 per cent")
        out = {"f_design_mpa": f_spec_mpa * (1 - reduction_pct / 100),
               "f_design_min_mpa": f_spec_mpa * 0.70, "f_design_max_mpa": f_spec_mpa * 0.85}
    if not 30 <= f_spec_mpa <= 45:
        notes.append("specified strength outside the usual 30 to 45 MPa")
    out["notes"] = notes
    return out


# ---------------------------------------------------------------------------
# Appendix E, Table tab:volume-loss
# ---------------------------------------------------------------------------

_VL = {("closed_face", "stiff clay"): ((0.5, 1.5), (0.4, 0.5)),
       ("closed_face", "soft clay"): ((1.0, 2.0), (0.5, 0.5)),
       ("closed_face", "sand below water"): ((0.5, 1.5), (0.25, 0.35)),
       ("sprayed_concrete_lining", "stiff clay"): ((0.5, 1.5), (0.4, 0.5)),
       ("sprayed_concrete_lining", "weak rock"): ((0.3, 1.0), (0.3, 0.4)),
       ("open_face", "stiff clay"): ((1.0, 3.0), (0.5, 0.5))}
_GROUNDS = {"stiff clay": "stiff clay", "soft clay": "soft clay", "sand below water": "sand below water",
            "weak rock": "weak rock"}
# a plain "sand" is not aliased: the table prints sand BELOW the water table only
_GROUND_ALIAS = {"saturated sand": "sand below water", "sand below water table": "sand below water",
                 "sand below the water table": "sand below water"}


@tool("constants_volume_loss", chapters="E", book_ref="tab:volume-loss",
      summary="Indicative volume loss V_L and trough width parameter K by method and ground; i = K z0 if z0 given",
      params={"method": {"type": "string", "enum": ["closed_face", "sprayed_concrete_lining", "open_face"],
                         "description": "closed_face = EPB or slurry machine; sprayed_concrete_lining = SCL/NATM; "
                                        "open_face = open-face shield or hand excavation without face support"},
              "ground": {"type": "string",
                         "description": "stiff clay, soft clay, sand below water (the table has no row for sand "
                                        "above the water table), weak rock, or 'clay' with su_kpa"},
              "su_kpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "undrained shear strength of a clay in kPa (not MPa), to pick soft or stiff"},
              "z0_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                       "description": "depth to the tunnel AXIS z0 (m), not the cover to the crown"}},
      returns={"vl_min_pct": "volume loss, lower (%)", "vl_max_pct": "upper (%)", "k_min": "trough width K, lower",
               "k_max": "upper", "i_min_m": "trough width i = K_min z0 (m)", "i_max_m": "i = K_max z0 (m)"})
def constants_volume_loss(method, ground, su_kpa=None, z0_m=None):
    """Volume loss achievable with good construction control and trough width parameter K (Appendix E, Table
    tab:volume-loss), with i = K z0 where z0 is the depth to the tunnel axis. Clay is soft up to 40 kPa and stiff
    from 75 kPa (the division of Table tab:soil-params); firm clay between has no row. Sand is tabulated only below
    the water table. Poor control,
    mixed faces or inadequate grouting can double V_L or more. Combinations the table does not print are refused."""
    w = _words(ground)
    if w == _words("clay"):
        if su_kpa is None:
            raise ToolError("'clay' needs su_kpa to choose the soft or stiff clay row")
        g = _clay_row(su_kpa)
        if g == "hard clay residual":
            raise ToolError(f"s_u = {su_kpa:g} kPa is hard clay; Table tab:volume-loss has no hard clay row")
    else:
        g = _match(ground, _GROUNDS, _GROUND_ALIAS, "ground")
        if su_kpa is not None and g in ("soft clay", "stiff clay") and _clay_row(su_kpa) != g:
            raise ToolError(f"'{ground}' contradicts s_u = {su_kpa:g} kPa (soft up to 40, stiff from 75)")
    if (method, g) not in _VL:
        rows = ", ".join(f"{m} in {x}" for m, x in _VL)
        raise ToolError(f"Table tab:volume-loss prints no row for {method} in {g}; it prints: {rows}")
    (v0, v1), (k0, k1) = _VL[(method, g)]
    out = {"method": method, "ground": g, "vl_min_pct": v0, "vl_max_pct": v1, "k_min": k0, "k_max": k1,
           "notes": ["good construction control; poor control can multiply V_L by two or more"]}
    if z0_m is not None:
        out.update(i_min_m=k0 * z0_m, i_max_m=k1 * z0_m)
    return out


# ---------------------------------------------------------------------------
# Appendix E, conversions
# ---------------------------------------------------------------------------

# to kPa (pressure) or kN (force), from the printed factors
_PRESSURE_KPA = {"mpa": 1000.0, "mn_m2": 1000.0, "kpa": 1.0, "kgf_cm2": 1000.0 / 10.2, "psi": 1000.0 / 145.0,
                 "bar": 100.0, "m_water": 9.81}
_FORCE_KN = {"kn": 1.0, "tonne_force": 9.81}


@tool("constants_convert", chapters="E", book_ref="sec:settlement-parameters-and-conversions",
      summary="Unit conversion with the factors Appendix E prints (MPa, kgf/cm2, psi, bar, m of water, tonne force)",
      params={"value": {"type": "number", "description": "the value to convert, in from_unit"},
              "from_unit": {"type": "string", "enum": list(_PRESSURE_KPA) + list(_FORCE_KN)},
              "to_unit": {"type": "string", "enum": list(_PRESSURE_KPA) + list(_FORCE_KN)}},
      returns={"converted": "the value in to_unit", "factor": "multiplier from from_unit to to_unit"})
def constants_convert(value, from_unit, to_unit):
    """Conversions printed in Appendix E: 1 MPa = 10.2 kgf/cm2 = 145 psi; 1 MN/m2 = 1 MPa; 1 bar = 100 kPa; a head of
    1 m of water = 9.81 kPa; 1 tonne force = 9.81 kN. Pressure converts only to pressure and force only to force.
    For the Lugeon use groundwater_lugeon_conductivity."""
    for table in (_PRESSURE_KPA, _FORCE_KN):
        if from_unit in table and to_unit in table:
            f = table[from_unit] / table[to_unit]
            return {"converted": value * f, "factor": f}
    raise ToolError(f"cannot convert {from_unit} to {to_unit}: one is a pressure and the other a force")


# ---------------------------------------------------------------------------
# Appendix G, Table tab:codes-map
# ---------------------------------------------------------------------------

_CODES = {
    "basis_of_design": ("Basis of design, reliability, actions", [21, 20],
                        ["EN 1990-1", "EN 1997-1", "ISO 2394", "AS/NZS 1170.0", "AS 1170.4"]),
    "site_investigation": ("Site investigation and ground model", [5, 6], ["EN 1997-2", "AS 1726"]),
    "ground_properties": ("Ground properties, intact rock and rock mass", [10, 11, 12], ["EN 1997-2"]),
    "design_methods": ("Empirical, analytical and numerical design", [15, 16, 17], ["EN 1997-1"]),
    "rock_bolts_surface_support": ("Rock bolts and surface support", [18], ["EN 1997-3", "EN 14487"]),
    "linings": ("Linings", [19], ["EN 1992-1-1", "fib Model Code", "AS 3600", "ITA segmental lining guidelines"]),
    "excavation_blasting_vibration": ("Excavation, blasting and vibration", [22],
                                      ["AS 2187.2", "DIN 4150-3", "BS 5228-2", "BS 6472-1"]),
    "mechanised_tunnelling": ("Mechanised tunnelling and specification", [23], ["Specification for Tunnelling"]),
    "ground_improvement_safety": ("Ground improvement and construction safety", [25],
                                  ["EN 1997-3", "EN 12715", "EN 12716", "BS 6164", "ITA health and safety guidelines"]),
    "ground_movement_observational": ("Ground movement and observational design", [26], ["EN 1997-1"]),
    "operation_fire_assets": ("Operation, fire and asset management", [27],
                              ["AS 4825", "Austroads Guide to Road Tunnels", "ISO 55000"]),
    "risk_approvals_delivery": ("Risk, approvals and delivery", [28],
                                ["Code of practice for risk management of tunnel works", "ISO 31000",
                                 "Environment Effects Act", "Environmental Planning and Assessment Act"]),
    "carbon_climate": ("Carbon and climate adaptation", [3], ["PAS 2080", "EN 17472", "ISO 14090", "ISO 14091"]),
    "digital_information": ("Digital information", [2, 28], ["ISO 19650", "ISO 16739-1"]),
}
_ROLE = {("design_methods", "EN 1997-1"): "verification by prescriptive measures and by calculation",
         ("ground_movement_observational", "EN 1997-1"): "observational method",
         ("rock_bolts_surface_support", "EN 1997-3"): "rock bolts and rock surface support",
         ("digital_information", "ISO 16739-1"): "IFC 4.3"}
_RULES = ["a document applies to a check only where its scope covers it; the Eurocodes do not cover underground "
          "structures as such and are applied to the components within their scope",
          "where two documents give different values for one quantity (e.g. vibration limits), name the one adopted "
          "with the value",
          "editions current in November 2026; the edition in force is the one the project's technical requirements name"]


def _docnorm(s: str) -> str:
    s = re.sub(r"\(.*?\)", " ", str(s).lower())
    return re.sub(r"[^a-z0-9]+", "", s)


@tool("codes_for_subject", chapters="G", book_ref="tab:codes-map",
      summary="Documents commonly adopted for a subject or a chapter of the book (Appendix G)",
      params={"subject": {"type": "string", "enum": list(_CODES), "default": None,
                          "description": "subject row of Table tab:codes-map"},
              "chapter": {"type": "integer", "minimum": 1, "maximum": 28, "default": None,
                          "description": "chapter number of the book (1-28)"}},
      returns={"rows": "matching rows: subject, chapters, documents with role",
               "documents": "the documents of the matching rows, in printed order"})
def codes_for_subject(subject=None, chapter=None):
    """Appendix G (Table tab:codes-map): the documents most often adopted for the subject of each part of the book,
    second-generation Eurocodes, international association guidance and Australian standards. Give a subject or a
    chapter number, not both. No single code governs a tunnel: the project's design basis states which document
    governs each check. A chapter the table does not map is refused."""
    if (subject is None) == (chapter is None):
        raise ToolError("give either subject or chapter")
    keys = [subject] if subject is not None else [k for k, v in _CODES.items() if chapter in v[1]]
    if not keys:
        mapped = sorted({c for v in _CODES.values() for c in v[1]})
        raise ToolError(f"Table tab:codes-map maps no document to chapter {chapter} (it maps chapters "
                        f"{', '.join(map(str, mapped))}); the project's design basis must name one")
    rows, docs = [], []
    for k in keys:
        title, chs, ds = _CODES[k]
        rows.append({"subject": k, "title": title, "chapters": chs,
                     "documents": [d + (f" ({_ROLE[(k, d)]})" if (k, d) in _ROLE else "") for d in ds]})
        docs += [d for d in ds if d not in docs]
    return {"rows": rows, "documents": docs, "notes": list(_RULES)}


@tool("codes_document_lookup", chapters="G", book_ref="tab:codes-map",
      summary="Subjects and chapters for which Appendix G lists a document, and whether it is listed for a chapter",
      params={"document": {"type": "string", "description": "document designation, e.g. 'EN 1997-3', 'AS 2187.2'"},
              "chapter": {"type": "integer", "minimum": 1, "maximum": 28, "default": None,
                          "description": "optional chapter number to check the document against"}},
      returns={"document": "designation as printed", "subjects": "subject rows listing it",
               "chapters": "chapters of those rows", "listed_for_chapter": "true/false when a chapter is given"})
def codes_document_lookup(document, chapter=None):
    """Reverse lookup of Appendix G (Table tab:codes-map): where a document is listed. A document listed for one
    subject is not thereby applicable to another; it applies to a check only where its scope covers that check. An
    edition year (':2024' or '-2006') is ignored, and a part of a series listed without a part number (EN 14487-1)
    is matched to the series."""
    base = re.sub(r"\s*[-:]\s*(?:19|20)\d{2}\b.*$", "", str(document).strip())

    def find(want):
        hits, printed = [], None
        for k, (title, chs, ds) in _CODES.items():
            for d in ds:
                if _docnorm(d) == want:
                    hits.append(k)
                    printed = d
        return hits, printed

    hits, printed = find(_docnorm(base))
    part_note = None
    if not hits:
        m = re.match(r"^(.*\d)\s*-\s*(\d{1,2})$", base)
        if m:
            hits, printed = find(_docnorm(m.group(1)))
            if hits:
                part_note = f"part {m.group(2)} of the series {printed}, which the table lists without a part number"
    if not hits:
        raise ToolError(f"'{document}' is not listed in Table tab:codes-map")
    chs = sorted({c for k in hits for c in _CODES[k][1]})
    out = {"document": printed, "subjects": hits, "chapters": chs,
           "roles": [_ROLE[(k, printed)] for k in hits if (k, printed) in _ROLE], "notes": [_RULES[0]]}
    if part_note:
        out["notes"].append(part_note)
    if chapter is not None:
        out["listed_for_chapter"] = chapter in chs
    return out
