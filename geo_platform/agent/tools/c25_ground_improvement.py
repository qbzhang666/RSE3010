"""Chapter 25: ground improvement and pre-support.

The chapter teaches mostly selection and judgement; its calculations are the groutability ratio of permeation
grouting (fig:groutability), the closure of a ring of frozen columns (fig:freeze-wall, fig:r3d-freeze-wall), the
staging of an umbrella arch (fig:presupport, fig:r3d-umbrella-arch) and the ground loss a compensation-grouting
array has to replace (sec:displacement-compensation, with V_s of Chapter 17). The figure script f9.py draws these
from the same numbers; the methods are reimplemented here. Table tab:technique-selection is encoded as a screen.
"""

from __future__ import annotations

import math

from ..core import ToolError, tool

N_RELIABLE, N_IMPOSSIBLE = 24.0, 11.0       # fig:groutability: reliable above 24, not achievable below 11
CLAY_SIZE_MM = 0.002                         # clay-size D15: a screening proxy for "clay"; the book gives no size
SEEPAGE_LIMIT_M_D = 1.0                      # sec:freezing-mixing: above roughly 1 m/day freezing is difficult


# ---------------------------------------------------------------------------
# Permeation grouting
# ---------------------------------------------------------------------------

@tool("grout_groutability", chapters="25", book_ref="fig:groutability",
      summary="Groutability ratio N = D15 soil / D85 grout of permeation grouting, and whether permeation is reliable",
      params={"d15_soil_mm": {"type": "number", "exclusiveMinimum": 0,
                              "description": "soil particle size D15 (mm): 15 per cent of the soil is finer"},
              "d85_grout_mm": {"type": "number", "exclusiveMinimum": 0,
                               "description": "grout particle size D85 (mm), NOT micrometres: 10 um = 0.010 mm"}},
      returns={"n_ratio": "groutability ratio D15 soil / D85 grout (-)",
               "outcome": "reliable (N > 24), uncertain (11 to 24) or not_achievable (N < 11)",
               "d85_max_reliable_mm": "largest grout D85 for reliable permeation, D15/24 (mm)",
               "d85_max_possible_mm": "largest grout D85 at which permeation is still possible, D15/11 (mm)"})
def grout_groutability(d15_soil_mm, d85_grout_mm):
    """Groutability of a particulate grout (cement, microfine cement) in a granular soil (Chapter 25,
    sec:grouting-methods): N = D15 of the soil / D85 of the grout. Permeation is reliable above about 24 and not
    achievable below about 11 (Kirsch and Bell). Both sizes in mm. The book says clays cannot be permeated; the
    tool refuses a D15 below 0.002 mm (clay size), a screening proxy of its own, not a limit the book prints.
    Chemical solutions have no particle size, so the ratio does not apply to them."""
    if d15_soil_mm < CLAY_SIZE_MM:
        raise ToolError(f"D15 = {d15_soil_mm:g} mm is below the clay size of 0.002 mm (a screening proxy, not a "
                        "limit printed in the book): the soil behaves as a clay for permeation, and clays cannot be "
                        "permeated (tab:technique-selection); consider jet grouting, soil mixing or freezing")
    n = d15_soil_mm / d85_grout_mm
    outcome = "reliable" if n > N_RELIABLE else ("not_achievable" if n < N_IMPOSSIBLE else "uncertain")
    notes = []
    if outcome == "uncertain":
        notes.append("between 11 and 24 permeation is uncertain: a finer grout or a trial is indicated")
    if d85_grout_mm > 0.5:
        notes.append(f"grout D85 = {d85_grout_mm:g} mm is far coarser than any cement; was it given in micrometres?")
    return {"n_ratio": n, "outcome": outcome, "d85_max_reliable_mm": d15_soil_mm / N_RELIABLE,
            "d85_max_possible_mm": d15_soil_mm / N_IMPOSSIBLE, "notes": notes}


# ---------------------------------------------------------------------------
# Overlapping columns: frozen columns on a ring, jet grout columns in a row
# ---------------------------------------------------------------------------

def _junction(r1: float, r2: float, d: float):
    """Two circles of radii r1, r2 at centre distance d: (closed, thickness of the junction across the line of
    centres). The thickness is the length of the common chord, 2h."""
    if r1 + r2 < d:
        return False, 0.0
    if abs(r1 - r2) >= d:              # the smaller column lies inside the larger: the larger one's diameter governs
        return True, 2 * max(r1, r2)
    a = (d * d + r1 * r1 - r2 * r2) / (2 * d)
    return True, 2 * math.sqrt(max(r1 * r1 - a * a, 0.0))


@tool("freeze_wall_closure", chapters="25", book_ref="sec:freezing-mixing",
      summary="Closure of a ring of frozen columns: pipe spacing, gaps, overlap and the thinnest section of the wall",
      params={"n_pipes": {"type": "integer", "minimum": 3, "maximum": 60, "description": "number of freeze pipes on the ring"},
              "ring_radius_m": {"type": "number", "exclusiveMinimum": 0,
                                "description": "RADIUS of the ring of freeze pipes (m), not its diameter"},
              "column_radius_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                  "description": "frozen column RADIUS around each pipe (m), the same for all pipes"},
              "column_radii_m": {"type": "array", "items": {"type": "number", "minimum": 0}, "default": None,
                                 "description": "one column radius per pipe in ring order (m), e.g. from temperature monitoring"},
              "seepage_m_d": {"type": "number", "minimum": 0, "default": None,
                              "description": "groundwater seepage velocity through the ring (m/day), if any"}},
      returns={"pipe_spacing_m": "centre spacing of adjacent pipes, the chord 2 R sin(pi/n) (m)",
               "closure_radius_m": "column radius at which equal columns touch, half the spacing (m)",
               "closed": "true if every pair of adjacent columns overlaps",
               "n_open_gaps": "number of gaps between adjacent columns (-)",
               "open_gaps_after_pipe": "1-based index of the pipe before each gap",
               "overlap_m": "2r - spacing for equal columns (m)",
               "min_thickness_m": "thinnest section of the closed wall, at a junction of columns (m); 0 if open",
               "wall_inner_radius_m": "inner radius of the continuous wall for equal columns (m)",
               "wall_outer_radius_m": "outer radius of the continuous wall for equal columns (m)"})
def freeze_wall_closure(n_pipes, ring_radius_m, column_radius_m=None, column_radii_m=None, seepage_m_d=None):
    """Ground freezing (Chapter 25): frozen columns grow around each pipe of a ring of radius R until adjacent
    columns merge into a closed wall. Pipes are spaced at the chord 2 R sin(pi/n); two columns join when
    r_i + r_(i+1) >= spacing, and the junction is thinnest across the line of centres (2 sqrt(r^2 - s^2/4) for
    equal columns; plain circle geometry, the book prints no thickness). Give one radius for all columns, or one
    per pipe. Seepage above roughly 1 m/day makes freezing difficult and holds the upstream columns small, so a
    uniform design radius is then outside the validity of the check: only radii measured after freezing can show
    closure (fig:freeze-wall)."""
    if (column_radius_m is None) == (column_radii_m is None):
        raise ToolError("give either column_radius_m (all columns alike) or column_radii_m (one per pipe), not both")
    notes = []
    if column_radii_m is None:
        if seepage_m_d is not None and seepage_m_d > SEEPAGE_LIMIT_M_D:
            raise ToolError(f"seepage of {seepage_m_d:g} m/day is above the roughly {SEEPAGE_LIMIT_M_D:g} m/day at "
                            "which freezing becomes difficult: flowing groundwater holds the upstream columns small "
                            "and can prevent closure, so the closure check with one uniform design radius is "
                            "outside its validity at this seepage. Closure can be shown only from radii measured "
                            "after freezing (temperature sensors, column_radii_m) or after the flow is reduced "
                            "below the limit; a design radius alone cannot show it (sec:freezing-mixing)")
        radii = [float(column_radius_m)] * n_pipes
    else:
        if len(column_radii_m) != n_pipes:
            raise ToolError(f"column_radii_m has {len(column_radii_m)} values for {n_pipes} pipes")
        radii = [float(r) for r in column_radii_m]
        if seepage_m_d is not None and seepage_m_d > SEEPAGE_LIMIT_M_D:
            notes.append("seepage above roughly 1 m/day: the radii must come from temperature monitoring")
    if seepage_m_d and seepage_m_d <= SEEPAGE_LIMIT_M_D:
        notes.append("seepage present: upstream columns grow more slowly and the 1 m/day limit is only rough; "
                     "confirm closure by temperature sensors")
    s = 2 * ring_radius_m * math.sin(math.pi / n_pipes)
    gaps, thick = [], []
    for i in range(n_pipes):
        ok, t = _junction(radii[i], radii[(i + 1) % n_pipes], s)
        if ok:
            thick.append(t)
        else:
            gaps.append(i + 1)
    closed = not gaps
    out = {"pipe_spacing_m": s, "closure_radius_m": s / 2, "closed": closed, "n_open_gaps": len(gaps),
           "open_gaps_after_pipe": gaps, "min_thickness_m": min(thick) if closed else 0.0, "notes": notes}
    if column_radii_m is None:
        r = radii[0]
        out["overlap_m"] = 2 * r - s
        if closed:
            mid = ring_radius_m * math.cos(math.pi / n_pipes)
            h = math.sqrt(max(r * r - s * s / 4, 0.0))
            out["wall_inner_radius_m"] = max(mid - h, 0.0)
            out["wall_outer_radius_m"] = mid + h
            if r >= ring_radius_m:
                notes.append("columns reach the ring centre: the frozen body is a solid plug, not a ring wall")
    return out


@tool("jet_grout_column_row", chapters="25", book_ref="sec:grouting-methods",
      summary="Overlap and effective thickness of a row of jet grout columns, and the spacing for a required thickness",
      params={"column_diameter_m": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "predicted column DIAMETER (m), not the radius"},
              "spacing_m": {"type": "number", "exclusiveMinimum": 0, "description": "centre-to-centre spacing (m)"},
              "required_thickness_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                       "description": "thickness the row must give at its thinnest section (m), if any"}},
      returns={"overlap_m": "diameter minus spacing (m); negative = gap", "closed": "true if adjacent columns overlap",
               "effective_thickness_m": "thickness at the junction, 2 sqrt(r^2 - s^2/4) (m); 0 if open",
               "max_spacing_m": "largest spacing giving the required thickness (m)",
               "meets_requirement": "true if the effective thickness reaches the required thickness"})
def jet_grout_column_row(column_diameter_m, spacing_m, required_thickness_m=None):
    """Single row of overlapping jet grout columns: adjacent columns of radius r = D/2 at spacing s overlap by
    D - s, and the row is thinnest at the junction, 2 sqrt(r^2 - s^2/4). This is plain circle geometry; Chapter 25
    prints no jet-grout geometry or equation, only that the diameter is predicted, not controlled, and must be
    verified by coring where the geometry matters (sec:grouting-methods). A single row cannot be thicker than one
    column."""
    r = column_diameter_m / 2
    notes = ["column diameter is predicted, not controlled: verify it by coring where the geometry matters"]
    closed, t = _junction(r, r, spacing_m)
    out = {"overlap_m": column_diameter_m - spacing_m, "closed": closed, "effective_thickness_m": t, "notes": notes}
    if required_thickness_m is not None:
        if required_thickness_m >= column_diameter_m:
            raise ToolError(f"a single row of {column_diameter_m:g} m columns cannot be {required_thickness_m:g} m "
                            "thick at its junctions: use a larger diameter or more rows")
        out["max_spacing_m"] = 2 * math.sqrt(r * r - (required_thickness_m / 2) ** 2)
        out["meets_requirement"] = t >= required_thickness_m
    return out


# ---------------------------------------------------------------------------
# Pre-support
# ---------------------------------------------------------------------------

@tool("umbrella_arch_stages", chapters="25", book_ref="sec:presupport-face",
      summary="Staging of an umbrella arch: advance per stage, outward rise at the pipe end, stages for a reach",
      params={"pipe_length_m": {"type": "number", "exclusiveMinimum": 0, "description": "length of each umbrella pipe (m)"},
              "overlap_m": {"type": "number", "minimum": 0,
                            "description": "overlap of successive stages ahead of the face (m)"},
              "incline_pct": {"type": "number", "minimum": 0, "maximum": 50,
                              "description": "outward inclination of the pipes in PER CENT (rise per run x 100), not degrees"},
              "reach_length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                 "description": "length of the reach to be pre-supported (m), if any"},
              "round_length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                 "description": "excavation round length (m), if any"}},
      returns={"pipe_run_m": "horizontal projection of a pipe (m)",
               "advance_per_stage_m": "face advance under one stage, pipe run minus overlap (m)",
               "rise_at_end_m": "outward offset of the pipe end from its start (m)",
               "n_stages": "stages needed for the reach (-)", "rounds_per_stage": "whole rounds per stage (-)"})
def umbrella_arch_stages(pipe_length_m, overlap_m, incline_pct, reach_length_m=None, round_length_m=None):
    """Umbrella arch (Chapter 25): grouted pipes installed from the crown, inclined outward, in stages that overlap
    ahead of the face. The face advances by the horizontal run of a pipe minus the overlap before the next stage is
    drilled; the pipe end sits L sin(atan(i)) outside its start. The book prints the staging only in words
    ("overlapping stages, each extending several rounds"); stages for a reach = ceil(reach/advance) and the
    rounds per stage are derived from that, not printed."""
    run = pipe_length_m / math.sqrt(1 + (incline_pct / 100) ** 2)
    adv = run - overlap_m
    if adv <= 0:
        raise ToolError(f"overlap {overlap_m:g} m is not less than the pipe run {run:.2f} m: the face cannot advance")
    out = {"pipe_run_m": run, "advance_per_stage_m": adv,
           "rise_at_end_m": pipe_length_m * (incline_pct / 100) / math.sqrt(1 + (incline_pct / 100) ** 2),
           "notes": ["each stage occupies the critical path: pre-support is designed for the reaches that need it"]}
    if reach_length_m is not None:
        out["n_stages"] = math.ceil(reach_length_m / adv - 1e-9)
    if round_length_m is not None:
        k = math.floor(adv / round_length_m + 1e-9)
        out["rounds_per_stage"] = k
        if k < 2:
            out["notes"].append("fewer than two rounds per stage: each stage should extend several rounds")
    return out


# ---------------------------------------------------------------------------
# Compensation grouting
# ---------------------------------------------------------------------------

@tool("grout_compensation_volume", chapters=["25", "17"], book_ref="sec:gaussian-trough",
      summary="Ground loss a compensation-grouting array must replace beneath a structure, and the grout volume",
      params={"tunnel_diameter_m": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "excavated (bored) DIAMETER D (m), not the radius"},
              "volume_loss_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 20,
                                  "description": "volume loss V_L in PER CENT of the excavated area (1 = 1 per cent)"},
              "length_m": {"type": "number", "exclusiveMinimum": 0,
                           "description": "length of tunnel beneath the structure to be compensated (m)"},
              "injection_efficiency": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": None,
                                       "description": "heave volume per volume of grout injected (-): a planning "
                                                      "assumption from the conditioning phase; the book prints none"},
              "crown_depth_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                "description": "depth of the tunnel crown below ground (m), if known"},
              "foundation_depth_m": {"type": "number", "minimum": 0, "default": None,
                                     "description": "depth of the underside of the structure's foundation (m), if known"}},
      returns={"vs_m3_per_m": "ground loss per metre, V_s = V_L/100 x pi D^2/4 (m3 per m)",
               "volume_to_replace_m3": "tunnel ground loss V_s x length (m3): the whole trough, an upper bound on "
                                       "what the array beneath the structure must intercept",
               "grout_volume_m3": "grout to inject, volume to replace / efficiency (m3); planning value only",
               "access_zone_m": "depth of ground between foundation and crown (m)"})
def grout_compensation_volume(tunnel_diameter_m, volume_loss_pct, length_m, injection_efficiency=None,
                              crown_depth_m=None, foundation_depth_m=None):
    """Compensation grouting (Chapter 25, sec:displacement-compensation): grout injected from sleeve pipes between
    the tunnel and the structure intercepts the ground loss before it reaches the foundation. The loss per metre
    is V_s = V_L/100 x pi D^2/4 (Chapter 17, sec:gaussian-trough); times the length beneath the structure it is the
    whole tunnel ground loss, an upper bound on what the array must intercept. Chapter 25 prints no volume and no
    injection efficiency: the grout volume (loss / efficiency) is a planning value only. The method needs ground
    between tunnel and structure, and it cannot protect against a sudden loss."""
    notes = ["compensates settlement only: it cannot reverse damage done or protect against a sudden loss"]
    access = None
    if crown_depth_m is not None and foundation_depth_m is not None:
        access = crown_depth_m - foundation_depth_m
        if access <= 0:
            raise ToolError(f"the foundation ({foundation_depth_m:g} m) is not above the tunnel crown "
                            f"({crown_depth_m:g} m): there is no ground between tunnel and structure for the sleeve-"
                            "pipe array, which compensation grouting requires (sec:displacement-compensation)")
    vs = volume_loss_pct / 100 * math.pi * tunnel_diameter_m ** 2 / 4
    out = {"vs_m3_per_m": vs, "volume_to_replace_m3": vs * length_m, "notes": notes}
    if access is not None:
        out["access_zone_m"] = access
    if injection_efficiency is not None:
        out["grout_volume_m3"] = vs * length_m / injection_efficiency
    else:
        notes.append("grout volume needs the injection efficiency from the conditioning phase")
    return out


# ---------------------------------------------------------------------------
# Technique selection (Table tab:technique-selection)
# ---------------------------------------------------------------------------

SOILS = ("gravel", "coarse_sand", "fine_sand", "silt", "clay")
GROUNDS = SOILS + ("rock",)
OBJECTIVES = ("strength", "stiffness", "permeability", "compensate_movement")

# technique -> (objectives it serves, grounds it suits, principal limit), after Table tab:technique-selection
TECHNIQUES = {
    "permeation_grouting": ({"strength", "permeability"}, {"gravel", "coarse_sand", "fine_sand", "silt"},
                            "grading: reliable at a groutability ratio above about 24; clays cannot be permeated"),
    "rock_grouting": ({"permeability"}, {"rock"},
                      "accepted on permeability in test holes, not on grout take"),
    "jet_grouting": ({"strength", "stiffness", "permeability"}, set(SOILS),
                     "column diameter predicted, not controlled; heave if the spoil return blocks"),
    "compaction_grouting": ({"stiffness", "compensate_movement"}, set(SOILS),
                            "unreliable in saturated fine-grained soils"),
    "compensation_grouting": ({"compensate_movement"}, set(SOILS),
                              "needs access and real-time monitoring; no protection against a sudden loss"),
    "ground_freezing": ({"strength", "permeability"}, set(GROUNDS),
                        "seepage above roughly 1 m/day; frost heave and thaw settlement; continuous energy supply"),
    "deep_soil_mixing": ({"strength", "stiffness", "permeability"}, {"silt", "clay"},
                         "obstructions; variable achieved strength"),
    "umbrella_arch": ({"strength"}, set(GROUNDS),
                      "occupies the critical path; forepoling spiles are the lighter version for ravelling ground, "
                      "and fibreglass face dowels reinforce the advance core (sec:presupport-face)"),
    "dewatering": ({"permeability"}, set(SOILS),
                   "drawdown that the surroundings will tolerate; controls inflow by drawdown, not by reducing "
                   "permeability"),
}
GROUT_FOR = {"gravel": "cement", "coarse_sand": "cement", "fine_sand": "microfine cement", "silt": "chemical solution"}


@tool("improvement_technique_screen", chapters="25", book_ref="tab:technique-selection",
      summary="Screen the treatment techniques of Table tab:technique-selection against objective, ground and limits",
      params={"objective": {"type": "string", "enum": list(OBJECTIVES),
                            "description": "what the treatment must achieve: strength (face or excavation stands), "
                                           "stiffness (less deformation), permeability (inflow control or a cut-off), "
                                           "compensate_movement (protect a structure above)"},
              "ground": {"type": "string", "enum": list(GROUNDS), "description": "ground to be treated"},
              "saturated": {"type": "boolean", "description": "true if the ground is below the water table"},
              "seepage_m_d": {"type": "number", "minimum": 0, "default": None,
                              "description": "groundwater seepage velocity (m/day), if known"},
              "obstructions": {"type": "boolean", "default": False,
                               "description": "true if boulders, old foundations or other obstructions are present"},
              "drawdown_acceptable": {"type": "boolean", "default": None,
                                      "description": "false if the surroundings will not tolerate drawdown"}},
      returns={"suited": "techniques that serve the objective in this ground and pass the stated limits",
               "limits": "principal limit of each suited technique",
               "excluded": "technique -> reason it is screened out",
               "grout": "grout type for permeation, by grading"})
def improvement_technique_screen(objective, ground, saturated, seepage_m_d=None, obstructions=False,
                                 drawdown_acceptable=None):
    """Technique selection of Chapter 25 (Table tab:technique-selection). Decide the objective first, then screen
    the techniques by the ground: permeation by grading (cement in gravels and coarse sands, microfine cement in
    fine sands, chemical solutions finer still, never clays); compaction grouting only where the soil drains;
    freezing in saturated ground below roughly 1 m/day seepage; soil mixing in soft soils without obstructions;
    dewatering only where drawdown is tolerable. Returns the candidates; the choice among them (cheapest that meets
    the objective) remains the engineer's."""
    if seepage_m_d and not saturated:
        raise ToolError("seepage is given but the ground is stated to be above the water table: which is it?")
    suited, excluded, limits = [], {}, {}
    for name, (objs, grounds, limit) in TECHNIQUES.items():
        if objective not in objs:
            excluded[name] = f"does not serve the objective '{objective}'"
            continue
        if ground not in grounds:
            excluded[name] = ("clays cannot be permeated" if name == "permeation_grouting" and ground == "clay"
                              else f"does not suit {ground.replace('_', ' ')}")
            continue
        if name == "compaction_grouting" and saturated and ground in ("silt", "clay"):
            excluded[name] = "unreliable in saturated fine-grained soils: injection raises pore pressure"
            continue
        if name == "ground_freezing" and not saturated:
            excluded[name] = "freezing needs pore water: the ground is not saturated"
            continue
        if name == "ground_freezing" and seepage_m_d is not None and seepage_m_d > SEEPAGE_LIMIT_M_D:
            excluded[name] = (f"seepage {seepage_m_d:g} m/day is above roughly 1 m/day: freezing is difficult and "
                              "closure cannot be assumed unless the flow is reduced")
            continue
        if name == "deep_soil_mixing" and obstructions:
            excluded[name] = "defeated by obstructions"
            continue
        if name == "dewatering" and drawdown_acceptable is False:
            excluded[name] = "the surroundings will not tolerate the drawdown"
            continue
        if name == "dewatering" and not saturated:
            excluded[name] = "no water table to lower"
            continue
        suited.append(name)
        limits[name] = limit
    out = {"suited": suited, "limits": limits, "excluded": excluded,
           "notes": ["select the cheapest technique that meets the objective; specify measurable acceptance "
                     "criteria and verification before the work begins"]}
    if "permeation_grouting" in suited:
        out["grout"] = GROUT_FOR[ground]
    if "dewatering" in suited and ground in ("silt", "clay"):
        out["notes"].append(f"dewatering in {ground}: only by ejectors, with small yields (sec:dewatering-verification)")
    if "jet_grouting" in suited and obstructions:
        out["notes"].append("obstructions shadow jet grout columns: verify by coring")
    return out
