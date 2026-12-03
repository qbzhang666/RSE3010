"""Chapter 1: challenges and opportunities in modern practice.

A judgement chapter with few calculations: the share of the ground that cored boreholes sample (f = d^2/(D s),
fig:chal-sampling-fraction), the units of the shallow metro sequence (tab:shallow-metro-units) with their
Hoek--Brown rock mass strength and modulus (the dashed lines of fig:chal-metro-units, computed with
geo_platform.rock as the figure script f1.metro_units does), the units a tunnel face meets in that sequence, the
Gaussian trough of the shallow setting (fig:chal-shallow-setting, computed with geo_platform.settlement), and the
comparison of shallow and deep design settings (tab:shallow-deep).
"""

from __future__ import annotations

from ... import rock, settlement
from ..core import ToolError, tool

# tab:shallow-metro-units: unit, sigma_ci (MPa), m_i, E_i (GPa), nu, weathering, GSI, top (m), base (m)
_UNITS = {
    1: (19.0, 13.0, 6.0, 0.20, "slightly weathered to fresh", 55, 30.0, None),
    2: (61.0, 3.0, 3.5, 0.20, "moderately weathered", 45, 15.0, 30.0),
    3: (21.0, 3.0, 1.5, 0.25, "highly weathered", 35, 5.0, 15.0),
    4: (1.0, None, 0.4, 0.30, "extremely weathered", None, 0.0, 5.0),
}
_BOUNDARIES = (5.0, 15.0, 30.0)
# the table describes a shallow sequence ("Below 30" for Unit 1); fig:chal-metro-units plots it to 40 m
_SEQUENCE_DEPTH_M = 40.0

# tab:shallow-deep, one entry per setting (wording of the table and of sec:shallow-setting, sec:deep-setting and
# sec:case-deep)
_SETTINGS = {
    "shallow_urban": {
        "governing_concern": "ground_movement_serviceability",
        "governing_concern_text": "ground movement and serviceability",
        "depth": "shallow to moderate",
        "weathering": "strongly depth-dependent",
        "stress_regime": "low to moderate",
        "ground_control": "settlement, mixed face, interaction with assets",
        "groundwater": "surface and shallow interaction; drawdown",
        "construction": "mechanised tunnelling and cut-and-cover",
        "linked_quantities": ["volume loss", "drawdown", "tolerance of what is above"],
        "investigation_emphasis": ("staged screening of third-party assets, with movement limits and monitoring "
                                   "agreed before construction; serviceability limits set volume loss targets, "
                                   "face pressure and ground treatment"),
        "notes": ["tab:shallow-deep, shallow urban column; collapse only rarely governs; a stable tunnel can still "
                  "fail its design intent through differential settlement of the assets above"],
    },
    "deep_civil": {
        "governing_concern": "stability_support_capacity",
        "governing_concern_text": "stability, support capacity, constructability",
        "depth": "hundreds of metres",
        "weathering": "generally fresh; structure governs",
        "stress_regime": "high; stress-induced failure may govern",
        "ground_control": "instability, squeezing, spalling, water pressure",
        "groundwater": "potentially high-pressure systems",
        "construction": "mechanised and drill-and-blast",
        # sec:case-deep (the challenges of the deep scheme) and sec:deep-setting (rock temperature)
        "linked_quantities": ["geological uncertainty over a long alignment",
                              "high in-situ stress (stress-induced damage)",
                              "complex hydrogeology with high-pressure inflow",
                              "rock mass variability: faults and shear zones in nominally strong rock",
                              "elevated rock temperature"],
        "investigation_emphasis": ("early ground characterisation and forward investigation (probe drilling, "
                                   "look-ahead geophysics); on deep projects outcomes correlate with the quality "
                                   "of early characterisation, an argument for investigation expenditure rather "
                                   "than design conservatism"),
        "notes": ["tab:shallow-deep, deep scheme column; usually no sensitive third-party asset above; limited "
                  "access means an unexpected condition costs months rather than days"],
    },
}
_SETTINGS["deep_mining"] = {
    **_SETTINGS["deep_civil"],
    "notes": ["tab:shallow-deep has one deep column: these are its entries, with the deep pumped-storage "
              "statements of sec:case-deep; sec:deep-setting adds that in deep mining large-scale subsidence "
              "remains a surface constraint even at great depth (block and sublevel caving)"],
}


def _r(x: float) -> float:
    """Round a derived depth so that 15 - 1e-15 is taken as the boundary at 15 m."""
    return round(x, 9)


def _unit_at(depth_m: float) -> int:
    """Unit whose depth range holds depth_m; a boundary depth belongs to the deeper unit (a convention of this
    tool: the table prints 5--15 and 15--30, so the book does not decide)."""
    depth_m = _r(depth_m)
    for u, row in _UNITS.items():
        top, base = row[6], row[7]
        if depth_m >= top and (base is None or depth_m < base):
            return u
    raise ToolError(f"depth {depth_m:g} m is not in the sequence")       # pragma: no cover - depth >= 0


def _depth_notes(depth_m: float) -> list[str]:
    if depth_m > _SEQUENCE_DEPTH_M:
        return [f"{depth_m:g} m is below the shallow sequence the table describes (Unit 1 'below 30 m', plotted "
                f"to {_SEQUENCE_DEPTH_M:g} m): Unit 1 is not characterised at this depth"]
    return []


def _pick_unit(unit, depth_m) -> tuple[int, list[str]]:
    notes = []
    if unit is None and depth_m is None:
        raise ToolError("give the unit number (1 to 4) or a depth below ground (m)")
    if depth_m is not None:
        u = _unit_at(depth_m)
        if unit is not None and unit != u:
            top, base = _UNITS[unit][6], _UNITS[unit][7]
            rng = f"{top:g} to {base:g} m" if base is not None else f"below {top:g} m"
            raise ToolError(f"unit {unit} lies {rng}, not at {depth_m:g} m (unit {u} is there): the request "
                            "is self-contradictory")
        if _r(depth_m) in _BOUNDARIES:
            notes.append(f"{depth_m:g} m is a unit boundary; the deeper unit is taken (tool convention)")
        return u, notes + _depth_notes(depth_m)
    return int(unit), notes


UNIT_PARAMS = {
    "unit": {"type": "integer", "minimum": 1, "maximum": 4, "default": None,
             "description": "unit number of tab:shallow-metro-units, 1 (fresh, deepest) to 4 (extremely weathered, "
                            "top 5 m); give this or depth_m"},
    "depth_m": {"type": "number", "minimum": 0, "default": None,
                "description": "depth below the ground surface (m), not an elevation; give this or unit"},
}


@tool("sampling_core_fraction", chapters="1", book_ref="fig:chal-sampling-fraction",
      summary="Fraction of the tunnel volume recovered as core by vertical boreholes: f = d^2/(D s)",
      params={"core_diameter_mm": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "core DIAMETER d (mm), not metres; 100 mm in the book's case"},
              "tunnel_diameter_m": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "excavated tunnel DIAMETER D (m), not the radius"},
              "spacing_m": {"type": "number", "exclusiveMinimum": 0,
                            "description": "spacing s of the boreholes along the alignment (m)"}},
      returns={"fraction": "volume fraction sampled f (-)", "one_part_in": "1/f (-)",
               "core_volume_per_hole_m3": "core recovered within the tunnel per hole (m3)",
               "tunnel_volume_per_spacing_m3": "tunnel volume per borehole spacing (m3)"})
def sampling_core_fraction(core_diameter_mm, tunnel_diameter_m, spacing_m):
    """Share of the ground to be excavated that is recovered as core (Chapter 1, fig:chal-sampling-fraction and
    sec:uncertainty-challenge): one vertical hole of core diameter d per spacing s, drilled through the full height
    of a circular tunnel of diameter D, recovers (pi d^2/4) D of a volume (pi D^2/4) s, so f = d^2/(D s). Units: d
    in mm, D and s in m. A 10 m tunnel cored with 100 mm holes every 100 m samples one part in 10^5. Holes must pass
    through the tunnel and must not overlap."""
    d = core_diameter_mm / 1000.0
    if d >= tunnel_diameter_m:
        raise ToolError(f"core diameter {d:g} m is not smaller than the tunnel diameter {tunnel_diameter_m:g} m: "
                        "check the units (core in mm, tunnel in m)")
    if spacing_m < d:
        raise ToolError(f"spacing {spacing_m:g} m is less than the core diameter {d:g} m: the holes would overlap")
    f = d ** 2 / (tunnel_diameter_m * spacing_m)
    notes = ["vertical holes through the full tunnel height assumed; holes stopped above the crown sample none "
             "of the tunnel volume"]
    return {"fraction": f, "one_part_in": 1.0 / f,
            "core_volume_per_hole_m3": 3.141592653589793 * d ** 2 / 4 * tunnel_diameter_m,
            "tunnel_volume_per_spacing_m3": 3.141592653589793 * tunnel_diameter_m ** 2 / 4 * spacing_m,
            "notes": notes}


@tool("challenge_metro_unit", chapters="1", book_ref="tab:shallow-metro-units",
      summary="Properties of a unit of the Chapter 1 shallow metro sequence, by unit number or depth",
      params=UNIT_PARAMS,
      returns={"unit": "unit number (-)", "sigma_ci_mpa": "intact UCS (MPa)", "mi": "Hoek-Brown m_i (-), null for Unit 4",
               "ei_gpa": "intact Young's modulus (GPa)", "nu": "Poisson's ratio (-)", "weathering": "weathering grade",
               "gsi": "GSI (-), null for Unit 4", "top_m": "top of the unit below ground (m)",
               "base_m": "base of the unit (m), null for Unit 1 (continues below 30 m)",
               "hoek_brown_applies": "false for the soil-like Unit 4"})
def challenge_metro_unit(unit=None, depth_m=None):
    """Row of tab:shallow-metro-units (Chapter 1): the weathered siltstone and sandstone sequence beneath a shallow
    urban alignment, Units 1 (fresh, below 30 m) to 4 (extremely weathered, 0 to 5 m). Give a unit number or a depth
    below ground. A depth on a boundary is given to the deeper unit (tool convention). Parameters are assigned by
    unit, not by weathering grade: Unit 2 is more weathered than Unit 1 but has the higher intact strength (61
    against 19 MPa). The table describes a shallow sequence; Unit 1 is not characterised far below 30 m."""
    u, notes = _pick_unit(unit, depth_m)
    sci, mi, ei, nu, w, gsi, top, base = _UNITS[u]
    if gsi is None:
        notes.append("soil-like unit: the Hoek-Brown criterion does not apply")
    return {"unit": u, "sigma_ci_mpa": sci, "mi": mi, "ei_gpa": ei, "nu": nu, "weathering": w, "gsi": gsi,
            "top_m": top, "base_m": base, "hoek_brown_applies": gsi is not None, "notes": notes}


@tool("challenge_metro_rock_mass", chapters="1", book_ref="fig:chal-metro-units",
      summary="Hoek-Brown rock mass strength sigma_ci s^a and Hoek-Diederichs modulus of a Chapter 1 metro unit",
      params={**UNIT_PARAMS,
              "disturbance": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.0,
                              "description": "disturbance factor D (-); the book's figure uses D = 0"}},
      returns={"unit": "unit number (-)", "sigma_cm_mpa": "rock mass uniaxial strength sigma_ci s^a (MPa)",
               "em_gpa": "rock mass modulus, Hoek and Diederichs (2006) generalised (GPa)",
               "mb": "m_b (-)", "s": "s (-)", "a": "a (-)", "sigma_ci_mpa": "intact UCS (MPa)",
               "ei_gpa": "intact modulus (GPa)", "gsi": "GSI of the unit (-)"})
def challenge_metro_rock_mass(unit=None, depth_m=None, disturbance=0.0):
    """Rock mass uniaxial strength sigma_cm = sigma_ci s^a and modulus E_m = E_i (0.02 + (1 - D/2)/(1 +
    exp((60 + 15 D - GSI)/11))) of a unit of tab:shallow-metro-units (Chapter 1, fig:chal-metro-units; constants
    of Chapter 12). Give a unit number or a depth below ground. Unit 4 (top 5 m) is soil-like and the Hoek-Brown
    criterion does not apply to it, so it is refused. Units: MPa, GPa."""
    u, notes = _pick_unit(unit, depth_m)
    sci, mi, ei, nu, w, gsi, top, base = _UNITS[u]
    if gsi is None:
        raise ToolError(f"Unit {u} ({w}, {top:g} to {base:g} m) is soil-like: the Hoek-Brown criterion does not "
                        "apply, so no rock mass strength or GSI-based modulus can be given; characterise it as soil")
    hb = rock.hb_constants(gsi, mi, disturbance)
    return {"unit": u, "sigma_cm_mpa": rock.rock_mass_ucs(sci, hb),
            "em_gpa": rock.modulus_hd_generalised(ei, gsi, disturbance), "mb": hb.mb, "s": hb.s, "a": hb.a,
            "sigma_ci_mpa": sci, "ei_gpa": ei, "gsi": gsi, "notes": notes}


@tool("challenge_metro_face_units", chapters="1", book_ref="sec:case-shallow",
      summary="Units of the Chapter 1 metro sequence met between crown and invert of a circular tunnel",
      params={"axis_depth_m": {"type": "number", "exclusiveMinimum": 0,
                               "description": "depth of the tunnel AXIS below ground (m), not the cover above "
                                              "the crown"},
              "diameter_m": {"type": "number", "exclusiveMinimum": 0,
                             "description": "excavated DIAMETER (m), not the radius"}},
      returns={"crown_depth_m": "depth of the crown = cover (m)", "invert_depth_m": "depth of the invert (m)",
               "crown_unit": "unit at the crown (-)", "invert_unit": "unit at the invert (-)",
               "units": "units met, crown to invert", "multiple_units": "true if more than one unit is met",
               "mixed_face": "true if the face has the soil-like Unit 4 against rock (Ch 1 definition)",
               "soil_like_in_face": "true if the soil-like Unit 4 is met",
               "cover_over_diameter": "C/D (-)"})
def challenge_metro_face_units(axis_depth_m, diameter_m):
    """Which units of tab:shallow-metro-units a circular tunnel meets between crown (axis depth - D/2) and invert
    (axis depth + D/2) (Chapter 1, sec:case-shallow). mixed_face follows the chapter's definition, a tunnel crossing
    from rock into soil-like material (Unit 4 against a rock unit); two rock units in the face are reported as
    multiple_units, a weathering front that Chapter 13 (sec:ground-loss) also counts as a strength contrast. A
    boundary depth belongs to the deeper unit (tool convention). Units: m."""
    crown = _r(axis_depth_m - diameter_m / 2)
    invert = _r(axis_depth_m + diameter_m / 2)
    if crown < 0:
        raise ToolError(f"crown at {crown:g} m: the tunnel would break the ground surface (axis {axis_depth_m:g} m "
                        f"< D/2 = {diameter_m / 2:g} m); check axis depth against cover and diameter against radius")
    top_u = _unit_at(crown)
    bot_u = _unit_at(invert) if invert not in _BOUNDARIES else _unit_at(invert - 1e-6)
    units = list(range(top_u, bot_u - 1, -1))
    soil = 4 in units
    mixed = soil and len(units) > 1
    notes = []
    if crown == 0:
        notes.append("zero cover")
    if soil:
        notes.append("the face meets the soil-like Unit 4, to which Hoek-Brown does not apply")
    if mixed:
        notes.append("mixed face: the tunnel crosses from rock into soil-like material (Ch 1, sec:case-shallow)")
    elif len(units) > 1:
        notes.append(f"two rock units (Units {', '.join(str(u) for u in units)}) share the face: a weathering front "
                     "and strength contrast crosses it (Ch 13, sec:ground-loss), not rock against soil")
    notes += _depth_notes(invert)
    return {"crown_depth_m": crown, "invert_depth_m": invert, "crown_unit": top_u, "invert_unit": bot_u,
            "units": units, "multiple_units": len(units) > 1, "mixed_face": mixed, "soil_like_in_face": soil,
            "cover_over_diameter": crown / diameter_m, "notes": notes}


@tool("challenge_shallow_trough", chapters="1", book_ref="fig:chal-shallow-setting",
      summary="Gaussian surface trough of the Chapter 1 shallow urban setting: i = K z0 and S_max from volume loss",
      params={"axis_depth_m": {"type": "number", "exclusiveMinimum": 0,
                               "description": "depth z0 of the tunnel AXIS below ground (m), not the cover above "
                                              "the crown"},
              "diameter_m": {"type": "number", "exclusiveMinimum": 0,
                             "description": "excavated DIAMETER D (m), not the radius"},
              "k": {"type": "number", "exclusiveMinimum": 0, "maximum": 1.5,
                    "description": "trough width parameter K (-), i = K z0"},
              "vl_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 20,
                         "description": "volume loss V_L in PER CENT of the excavated area (1 for 1 per cent, "
                                        "not 0.01)"}},
      returns={"i_m": "trough width, centreline to inflection point (m)", "s_max_mm": "settlement over the axis (mm)",
               "vs_m2": "trough volume per metre (m2/m)", "cover_m": "cover above the crown (m)"})
def challenge_shallow_trough(axis_depth_m, diameter_m, k, vl_pct):
    """The greenfield trough drawn over the shallow urban tunnel of Chapter 1 (fig:chal-shallow-setting,
    fig:r3d-shallow-block): i = K z0, V_s = (V_L/100) pi D^2/4, S_max = V_s/(sqrt(2 pi) i), with geo_platform's
    settlement module. The chapter only cites the method; Chapter 26 (trough_gaussian_greenfield) teaches it with
    horizontal movement and strain. Units: m in, mm out. Refused where the tunnel is not buried."""
    cover = axis_depth_m - diameter_m / 2
    if cover <= 0:
        raise ToolError(f"axis depth {axis_depth_m:g} m is not more than D/2 = {diameter_m / 2:g} m: the tunnel is "
                        "not buried; check axis depth against cover and diameter against radius")
    b = settlement.Bore(0.0, axis_depth_m, diameter_m, vl_pct, k)
    notes = []
    if axis_depth_m < 1.5 * diameter_m:
        notes.append("cover below one diameter: the Gaussian trough is indicative only")
    if vl_pct < 0.1:
        notes.append(f"V_L = {vl_pct:g} per cent is very small; a fraction (0.01 for 1 per cent) gives a "
                     "settlement 100 times too small")
    return {"i_m": b.i, "s_max_mm": b.smax_mm, "vs_m2": b.vs, "cover_m": cover, "notes": notes}


@tool("challenge_setting_profile", chapters="1", book_ref="tab:shallow-deep",
      summary="Shallow urban against deep setting: governing concern, stress, ground control, groundwater",
      params={"setting": {"type": "string", "enum": list(_SETTINGS),
                          "description": "shallow_urban (metro, road, station boxes under occupied ground), "
                                         "deep_civil (hydropower, pumped storage, deep transfer tunnels) or "
                                         "deep_mining (the deep column plus the subsidence remark of "
                                         "sec:deep-setting)"}},
      returns={"governing_concern": "label: ground_movement_serviceability or stability_support_capacity",
               "governing_concern_text": "as printed in tab:shallow-deep", "depth": "typical depth",
               "weathering": "weathering", "stress_regime": "stress regime", "ground_control": "ground control",
               "groundwater": "groundwater", "construction": "construction methods",
               "linked_quantities": "quantities that dominate design",
               "investigation_emphasis": "where investigation effort has leverage"})
def challenge_setting_profile(setting):
    """Row of tab:shallow-deep (Chapter 1) for a design setting. Shallow urban works are governed by ground
    movement and serviceability of the assets above (volume loss, drawdown and the tolerance of what is above),
    and only rarely by collapse; deep works by stability, support capacity and constructability (squeezing,
    spalling, high-pressure inflow, limited access). The table has one deep column: deep_mining returns it with the
    subsidence remark of sec:deep-setting. The engineer decides which setting a project is in; the book gives no
    depth threshold."""
    row = _SETTINGS[setting]
    return dict(row, linked_quantities=list(row["linked_quantities"]), notes=list(row["notes"]))
