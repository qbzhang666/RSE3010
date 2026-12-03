"""Chapter 9: discontinuities and structural analysis, with Appendix C (stereographic net constructions).

Orientation geometry (poles, intersections, apparent dip) and the slope kinematic tests come from
geo_platform.slopes, the code behind the companion application's stereonet pages and the book's figures. Block
theory (joint pyramids, removability, the mode of a removable block) and the crown wedge of a flat roof exist only
in the figure script tools/figs/f3.py (joint_pyramid, crown_wedge); they are reimplemented here in the same way.

Conventions (Appendix C): lower hemisphere; planes as dip / dip direction; lines as trend / plunge; vectors
(east, north, up). Joint pyramid codes follow fig:joint-pyramid: one digit per plane in the order given, 0 = the
block lies above the plane, 1 = below it.
"""

from __future__ import annotations

import math

import numpy as np

from ... import slopes
from ..core import ToolError, tool

_TOL = 1e-9

DIP = {"type": "number", "minimum": 0, "maximum": 90, "description": "dip of the plane (deg), 0 to 90"}
DD = {"type": "number", "minimum": 0, "maximum": 360,
      "description": "dip DIRECTION of the plane (deg clockwise from north), not the strike"}
TREND = {"type": "number", "minimum": 0, "maximum": 360, "description": "trend of the line (deg clockwise from north)"}
PLUNGE = {"type": "number", "minimum": 0, "maximum": 90, "description": "plunge of the line below horizontal (deg)"}
PHI = {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 90,
       "description": "friction angle of the discontinuities (deg)"}


def _opt(schema: dict, desc: str) -> dict:
    return {**schema, "description": desc, "default": None}


def _plane(prefix: str, label: str) -> dict:
    return {f"{prefix}dip_deg": {**DIP, "description": f"dip of {label} (deg)"},
            f"{prefix}dip_direction_deg": {**DD, "description": f"dip DIRECTION of {label} (deg), not the strike"}}


THREE = {**_plane("plane1_", "plane 1"), **_plane("plane2_", "plane 2"), **_plane("plane3_", "plane 3")}
FACE = {"face_dip_deg": {"type": "number", "minimum": 0, "maximum": 90,
                         "description": "dip of the free face (portal face or cut slope; 90 = vertical), deg"},
        "face_dip_direction_deg": {**DD, "description": "dip direction of the free face, i.e. the azimuth it faces (deg)"}}
SURFACE_KIN = {"surface": {"type": "string", "enum": ["portal_face", "cut_slope", "sidewall", "roof"],
                           "default": "portal_face",
                           "description": "the free surface tested; the slope tests apply to a portal face or cut "
                                          "slope only and are refused for an underground roof or sidewall (use "
                                          "wedge_removability there)"}}


def _vec_line(trend, plunge):
    return slopes.line_vector(trend, plunge)


def _angle(u, v) -> float:
    c = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _tp(v):
    """trend, plunge of a vector, lower hemisphere, and whether it was flipped from the upper hemisphere."""
    v = np.asarray(v, dtype=float)
    flipped = bool(v[2] > 1e-12)
    t, p = slopes.trend_plunge(v)
    return t, p, flipped


def _refuse_roof(surface: str) -> None:
    if surface in ("roof", "sidewall"):
        raise ToolError(f"the planar and wedge sliding tests are written for a slope face and apply to a portal face "
                        f"or a cut slope, not to the {surface} of an underground opening (Appendix A, "
                        "sec:structural-scripts; Chapter 9, sec:structural-software); for a block in the roof or "
                        "walls use wedge_removability, which finds the removable block and its mode")


# ---------------------------------------------------------------------------
# Plotting and orientation constructions (Appendix C)
# ---------------------------------------------------------------------------


@tool("stereo_pole", chapters=["9", "C"], book_ref="sec:construct-pole",
      summary="Pole (normal) of a plane as trend/plunge, and where it plots on the equal-angle or equal-area net",
      params={"dip_deg": DIP, "dip_direction_deg": DD,
              "net": {"type": "string", "enum": ["equal_angle", "equal_area"], "default": "equal_angle",
                      "description": "net for the plotting position: equal_angle (Wulff) or equal_area (Schmidt)"}},
      returns={"pole_trend_deg": "trend of the pole (deg)", "pole_plunge_deg": "plunge of the pole (deg)",
               "net_x": "east coordinate on a net of unit radius (-)", "net_y": "north coordinate (-)",
               "net_radius": "distance from the centre, net radius = 1 (-)"})
def stereo_pole(dip_deg, dip_direction_deg, net="equal_angle"):
    """Pole to a plane (Appendix C, sec:construct-pole): a line of plunge 90 - dip and trend dip direction + 180,
    lower hemisphere. Input is dip / dip DIRECTION; convert strike data first (stereo_strike_to_dip_direction).
    Also gives the plotting position on a net of unit radius. A horizontal plane's pole is the centre of the net,
    a vertical plane's lies on the primitive."""
    tr, pl = slopes.pole(dip_deg, dip_direction_deg % 360.0)
    x, y = slopes.project(tr, pl, slopes.EQUAL_AREA if net == "equal_area" else slopes.EQUAL_ANGLE)
    return {"pole_trend_deg": tr, "pole_plunge_deg": pl, "net_x": float(x), "net_y": float(y),
            "net_radius": float(math.hypot(x, y)), "notes": []}


@tool("stereo_line", chapters=["9", "C"], book_ref="sec:construct-line",
      summary="Where a line (trend/plunge) plots on the equal-angle or equal-area net of unit radius",
      params={"trend_deg": TREND, "plunge_deg": PLUNGE,
              "net": {"type": "string", "enum": ["equal_angle", "equal_area"], "default": "equal_angle",
                      "description": "net: equal_angle (Wulff) or equal_area (Schmidt)"}},
      returns={"net_x": "east coordinate on a net of unit radius (-)", "net_y": "north coordinate (-)",
               "net_radius": "distance from the centre, net radius = 1 (-)"})
def stereo_line(trend_deg, plunge_deg, net="equal_angle"):
    """Plotting position of a line (Appendix C, sec:construct-line): a lineation, a borehole axis or a line of
    intersection, lower hemisphere. A vertical line plots at the centre, a horizontal one on the primitive. The
    radial distance (tan(45 - plunge/2) equal-angle, sqrt2 sin(45 - plunge/2) equal-area) is standard projection
    geometry, not printed in the book. For a plane's pole use stereo_pole."""
    x, y = slopes.project(trend_deg % 360.0, plunge_deg, slopes.EQUAL_AREA if net == "equal_area" else slopes.EQUAL_ANGLE)
    return {"net_x": float(x), "net_y": float(y), "net_radius": float(math.hypot(x, y)), "notes": []}


@tool("stereo_strike_to_dip_direction", chapters=["9", "C"], book_ref="sec:net-setup",
      summary="Convert a strike/dip record (right-hand rule or quadrant) to dip/dip direction",
      params={"strike_deg": {"type": "number", "minimum": 0, "maximum": 360,
                             "description": "strike azimuth (deg clockwise from north)"},
              "dip_deg": DIP,
              "rule": {"type": "string", "enum": ["right_hand", "quadrant"], "default": "right_hand",
                       "description": "right_hand: the plane dips to the right looking along strike; quadrant: "
                                      "the dip quadrant is stated separately (dip_quadrant)"},
              "dip_quadrant": {"type": "string", "enum": ["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
                               "default": None, "description": "quadrant the plane dips towards (quadrant rule only)"}},
      returns={"dip_deg": "dip (deg)", "dip_direction_deg": "dip direction (deg)"})
def stereo_strike_to_dip_direction(strike_deg, dip_deg, rule="right_hand", dip_quadrant=None):
    """Convention conversion of Appendix C (sec:net-setup): under the right-hand rule the dip direction is the
    strike plus 90 deg. Under the quadrant convention the strike is ambiguous by 180 deg and the stated dip quadrant
    picks the dip direction (strike + 90 or strike - 90); a quadrant at right angles to both is refused as
    self-contradictory. Mixing the conventions turns planes by a quarter turn or makes them dip the wrong way."""
    if rule == "right_hand":
        if dip_quadrant is not None:
            raise ToolError("dip_quadrant is used only with rule = quadrant; under the right-hand rule the dip "
                            "direction is strike + 90")
        return {"dip_deg": dip_deg, "dip_direction_deg": (strike_deg + 90.0) % 360.0, "notes": []}
    if dip_quadrant is None:
        raise ToolError("the quadrant convention needs the dip quadrant (e.g. SE) to fix the dip direction")
    q = {"N": 0, "NE": 45, "E": 90, "SE": 135, "S": 180, "SW": 225, "W": 270, "NW": 315}[dip_quadrant]
    cands = [(strike_deg + 90.0) % 360.0, (strike_deg - 90.0) % 360.0]
    offs = [slopes.angular_difference(c, q) for c in cands]
    k = int(np.argmin(offs))
    if offs[k] >= 90.0 - 1e-9:
        raise ToolError(f"dip quadrant {dip_quadrant} is parallel to the strike {strike_deg:g}: the record is "
                        "self-contradictory")
    notes = [] if offs[k] <= 45.0 + 1e-9 else [f"dip quadrant {dip_quadrant} is {offs[k]:.0f} deg from the dip direction"]
    return {"dip_deg": dip_deg, "dip_direction_deg": cands[k], "notes": notes}


@tool("stereo_intersection", chapters=["9", "C"], book_ref="sec:construct-intersection",
      summary="Trend and plunge of the line of intersection of two planes (the wedge sliding direction)",
      params={**_plane("plane1_", "plane 1"), **_plane("plane2_", "plane 2")},
      returns={"trend_deg": "trend of the line of intersection (deg)", "plunge_deg": "plunge (deg)",
               "angle_between_planes_deg": "acute angle between the planes (deg)"})
def stereo_intersection(plane1_dip_deg, plane1_dip_direction_deg, plane2_dip_deg, plane2_dip_direction_deg):
    """Line of intersection of two planes (Chapter 9, sec:sets-and-intersections; Appendix C,
    sec:construct-intersection): the point where the two great circles cross, read as plunge and trend, lower
    hemisphere. It is the direction a wedge formed by the two planes slides along. Its plunge cannot exceed the
    flatter dip. Parallel planes have no line of intersection and are refused."""
    n1 = slopes.plane_normal(plane1_dip_deg, plane1_dip_direction_deg)
    n2 = slopes.plane_normal(plane2_dip_deg, plane2_dip_direction_deg)
    ang = _angle(n1, n2)
    acute = min(ang, 180.0 - ang)
    if acute < 1e-6:
        raise ToolError("the two planes are parallel: they have no line of intersection and form no wedge")
    tr, pl = slopes.intersection_line(plane1_dip_deg, plane1_dip_direction_deg, plane2_dip_deg,
                                      plane2_dip_direction_deg)
    notes = []
    if acute < 10.0:
        notes.append(f"planes only {acute:.1f} deg apart: the intersection is poorly defined by scattered data")
    return {"trend_deg": tr, "plunge_deg": pl, "angle_between_planes_deg": acute, "notes": notes}


@tool("stereo_apparent_dip", chapters=["9", "C"], book_ref="sec:mode-and-orientation",
      summary="Apparent dip of a plane in a vertical section of given azimuth (the daylight test of a face)",
      params={"dip_deg": DIP, "dip_direction_deg": DD,
              "section_azimuth_deg": {"type": "number", "minimum": 0, "maximum": 360,
                                      "description": "azimuth of the vertical section (deg)"}},
      returns={"apparent_dip_deg": "apparent dip in the section, negative where the plane rises (deg)"})
def stereo_apparent_dip(dip_deg, dip_direction_deg, section_azimuth_deg):
    """Apparent dip of a plane seen in a vertical section: tan(apparent) = tan(dip) cos(azimuth - dip direction),
    standard projection geometry (the book does not print the formula; checked against its printed I 41/150).
    A line lying in the plane with that trend plunges at the apparent dip, which is why a line of intersection
    plunges at the apparent dip of both its planes, and why a line daylights in a face when it plunges less than
    the face's apparent dip in its trend (Chapter 9, sec:mode-and-orientation)."""
    return {"apparent_dip_deg": slopes.apparent_dip(dip_deg, dip_direction_deg, section_azimuth_deg), "notes": []}


@tool("stereo_angle_between", chapters=["9", "C"], book_ref="sec:construct-angles",
      summary="True angle between two lines, two planes (via their poles) or a line and a plane",
      params={"line1_trend_deg": _opt(TREND, "trend of line 1 (deg)"),
              "line1_plunge_deg": _opt(PLUNGE, "plunge of line 1 (deg)"),
              "line2_trend_deg": _opt(TREND, "trend of line 2 (deg)"),
              "line2_plunge_deg": _opt(PLUNGE, "plunge of line 2 (deg)"),
              "plane1_dip_deg": _opt(DIP, "dip of plane 1 (deg)"),
              "plane1_dip_direction_deg": _opt(DD, "dip direction of plane 1 (deg)"),
              "plane2_dip_deg": _opt(DIP, "dip of plane 2 (deg)"),
              "plane2_dip_direction_deg": _opt(DD, "dip direction of plane 2 (deg)")},
      returns={"angle_deg": "angle between the lower-hemisphere directions (two lines) or the poles (two planes), "
                            "0 to 180 (deg)",
               "acute_angle_deg": "acute angle: between the lines, the planes (dihedral) or the line and the plane (deg)",
               "kind": "lines, planes or line_plane"})
def stereo_angle_between(line1_trend_deg=None, line1_plunge_deg=None, line2_trend_deg=None, line2_plunge_deg=None,
                         plane1_dip_deg=None, plane1_dip_direction_deg=None, plane2_dip_deg=None,
                         plane2_dip_direction_deg=None):
    """Angle construction of Appendix C (sec:construct-angles), counted along a great circle. Give two items:
    two lines (trend/plunge), two planes (dip/dip direction; the angle is measured between their poles and is one
    of two supplementary dihedral angles, the acute one also returned), or one line and one plane (the angle
    between line and plane, 90 deg minus the angle to the pole, as in the Terzaghi delta)."""
    lines = []
    for t, p, k in ((line1_trend_deg, line1_plunge_deg, 1), (line2_trend_deg, line2_plunge_deg, 2)):
        if (t is None) != (p is None):
            raise ToolError(f"line {k} needs both trend and plunge")
        if t is not None:
            lines.append(_vec_line(t, p))
    poles = []
    for d, a, k in ((plane1_dip_deg, plane1_dip_direction_deg, 1), (plane2_dip_deg, plane2_dip_direction_deg, 2)):
        if (d is None) != (a is None):
            raise ToolError(f"plane {k} needs both dip and dip direction")
        if d is not None:
            poles.append(_vec_line(*slopes.pole(d, a)))
    if len(lines) + len(poles) != 2:
        raise ToolError("give exactly two items: two lines, two planes, or one line and one plane")
    if len(lines) == 2:
        a = _angle(*lines)
        return {"kind": "lines", "angle_deg": a, "acute_angle_deg": min(a, 180 - a), "notes": []}
    if len(poles) == 2:
        a = _angle(*poles)
        return {"kind": "planes", "angle_deg": a, "acute_angle_deg": min(a, 180 - a),
                "notes": ["angle_deg is measured between the poles; acute_angle_deg is the acute dihedral angle"]}
    a = _angle(lines[0], poles[0])
    a = min(a, 180 - a)
    return {"kind": "line_plane", "angle_deg": 90.0 - a, "acute_angle_deg": 90.0 - a,
            "notes": [f"angle between the line and the pole: {a:.2f} deg"]}


@tool("stereo_rotate", chapters=["9", "C"], book_ref="sec:construct-rotation",
      summary="Rotate a line (or a plane, through its pole) about an axis; points leaving the net re-enter opposite",
      params={"angle_deg": {"type": "number", "minimum": -360, "maximum": 360,
                            "description": "rotation angle (deg); positive = CLOCKWISE looking along the axis in the "
                                           "direction of its trend (down-plunge), negative = anticlockwise. For a "
                                           "horizontal north-south axis: raising the EAST side is axis 000/00 with "
                                           "angle -40 for 40 deg (equivalently axis 180/00, +40); raising the west "
                                           "side is axis 000/00, +40"},
              "axis_trend_deg": {**TREND, "description": "trend of the rotation axis (deg)"},
              "axis_plunge_deg": {**PLUNGE, "description": "plunge of the rotation axis (deg); 0 = horizontal axis"},
              "trend_deg": _opt(TREND, "trend of the line to rotate (deg)"),
              "plunge_deg": _opt(PLUNGE, "plunge of the line to rotate (deg)"),
              "dip_deg": _opt(DIP, "dip of a plane to rotate (deg), instead of a line"),
              "dip_direction_deg": _opt(DD, "dip direction of a plane to rotate (deg)")},
      returns={"trend_deg": "trend of the rotated line or pole (deg)", "plunge_deg": "plunge after rotation (deg)",
               "re_entered": "true if the point left the primitive and re-entered opposite",
               "dip_deg": "rotated plane's dip (plane input only)",
               "dip_direction_deg": "rotated plane's dip direction (plane input only)"})
def stereo_rotate(angle_deg, axis_trend_deg, axis_plunge_deg, trend_deg=None, plunge_deg=None, dip_deg=None,
                  dip_direction_deg=None):
    """Rotation about an axis (Appendix C, sec:construct-rotation): used to remove a fold plunge, reorient data
    from an inclined borehole, or test another excavation alignment. A plane is rotated through its pole and
    returned as a plane. The result is taken in the lower hemisphere: a point carried off the primitive re-enters
    at the diametrically opposite point. Sense: positive is clockwise looking along the axis towards its trend;
    the book's example (horizontal N-S axis, east side raised) is axis 000/00 with angle -40."""
    has_line = trend_deg is not None or plunge_deg is not None
    has_plane = dip_deg is not None or dip_direction_deg is not None
    if has_line == has_plane:
        raise ToolError("give either a line (trend_deg and plunge_deg) or a plane (dip_deg and dip_direction_deg)")
    if has_line and (trend_deg is None or plunge_deg is None):
        raise ToolError("a line needs trend_deg and plunge_deg")
    if has_plane and (dip_deg is None or dip_direction_deg is None):
        raise ToolError("a plane needs dip_deg and dip_direction_deg")
    v = _vec_line(trend_deg, plunge_deg) if has_line else _vec_line(*slopes.pole(dip_deg, dip_direction_deg))
    u = _vec_line(axis_trend_deg, axis_plunge_deg)
    th = math.radians(angle_deg)
    # Rodrigues: right-hand rotation about u, i.e. clockwise looking along u
    r = v * math.cos(th) + np.cross(u, v) * math.sin(th) + u * float(np.dot(u, v)) * (1 - math.cos(th))
    t, p, flipped = _tp(r)
    out = {"trend_deg": t, "plunge_deg": p, "re_entered": flipped, "notes": []}
    if flipped:
        out["notes"].append("the point left the primitive and re-entered at the opposite side")
    if has_plane:
        out["dip_deg"] = 90.0 - p
        out["dip_direction_deg"] = (t + 180.0) % 360.0
        out["notes"].append("trend_deg/plunge_deg are the rotated pole")
    return out


@tool("stereo_net_central_share", chapters=["9", "C"], book_ref="sec:projection-fundamentals",
      summary="Share of uniformly scattered directions inside a central circle of the equal-angle and equal-area nets",
      params={"radius_fraction": {"type": "number", "exclusiveMinimum": 0, "maximum": 1,
                                  "description": "radius of a circle about the net centre as a fraction of the net "
                                                 "radius (0.5 = half the radius)"}},
      returns={"area_share_pct": "share of the plot area inside the circle (%)",
               "share_equal_angle_pct": "expected share of uniform directions inside it on the equal-angle net (%)",
               "share_equal_area_pct": "expected share on the equal-area net (%)",
               "cone_equal_angle_deg": "half-angle of the cone the circle encloses, equal-angle net (deg)",
               "cone_equal_area_deg": "half-angle of the cone, equal-area net (deg)"})
def stereo_net_central_share(radius_fraction):
    """Why contouring belongs on the equal-area net (Chapter 9, sec:projection-fundamentals): a circle of radius r
    about the centre holds the directions within a cone of half-angle 2 atan(r) on the equal-angle net and
    2 asin(r/sqrt 2) on the equal-area net, i.e. 1 - cos(cone) of a uniform scatter, while it covers r^2 of the
    plot. Only the equal-area net makes the two equal; the equal-angle net crowds points towards the centre. The cone
    formulas are standard projection geometry, not printed in the book; they reproduce its printed 40 and 25 per
    cent (fig:net-density-bias)."""
    r = radius_fraction
    c_ea = 2 * math.atan(r)
    c_eq = 2 * math.asin(r / math.sqrt(2))
    return {"area_share_pct": 100 * r * r, "share_equal_angle_pct": 100 * (1 - math.cos(c_ea)),
            "share_equal_area_pct": 100 * (1 - math.cos(c_eq)), "cone_equal_angle_deg": math.degrees(c_ea),
            "cone_equal_area_deg": math.degrees(c_eq), "notes": []}


@tool("terzaghi_weight", chapters=["9", "C"], book_ref="sec:sampling-bias",
      summary="Terzaghi sampling-bias weight w = 1/sin(delta), capped at a cut-off angle",
      params={"cutoff_deg": {"type": "number", "exclusiveMinimum": 0, "maximum": 60,
                             "description": "cut-off angle below which w is capped (deg); conventionally 15 to 20"},
              "delta_deg": _opt({"type": "number", "minimum": 0, "maximum": 90},
                                "acute angle between the discontinuity PLANE and the sampling line (deg); NOT the "
                                "angle between the pole and the line, which is 90 - delta"),
              "dip_deg": _opt(DIP, "dip of the discontinuity (deg), instead of delta_deg"),
              "dip_direction_deg": _opt(DD, "dip direction of the discontinuity (deg)"),
              "line_trend_deg": _opt(TREND, "trend of the borehole or scanline (deg)"),
              "line_plunge_deg": _opt(PLUNGE, "plunge of the borehole or scanline (deg); 90 = vertical hole")},
      returns={"delta_deg": "angle between plane and sampling line (deg)",
               "w_uncapped": "1/sin(delta) (-); null when delta = 0",
               "w": "weight after the cut-off (-)", "w_cap": "1/sin(cutoff) (-)", "capped": "true if w was capped"})
def terzaghi_weight(cutoff_deg, delta_deg=None, dip_deg=None, dip_direction_deg=None, line_trend_deg=None,
                    line_plunge_deg=None):
    """Terzaghi (1965) correction (Chapter 9, sec:sampling-bias; Appendix C): each observation is weighted by
    w = 1/sin(delta), delta the acute angle between the discontinuity and the sampling line, capped at
    1/sin(cut-off) to stop a near-parallel set being multiplied into a cluster. Give delta_deg, or the plane's
    dip/dip direction and the line's trend/plunge (delta = 90 - angle between pole and line). Sets near parallel
    to the line stay under-represented whatever the correction."""
    orient = [dip_deg, dip_direction_deg, line_trend_deg, line_plunge_deg]
    if delta_deg is not None and any(v is not None for v in orient):
        raise ToolError("give delta_deg or the orientations, not both")
    if delta_deg is None:
        if not all(v is not None for v in orient):
            raise ToolError("give delta_deg, or all of dip_deg, dip_direction_deg, line_trend_deg, line_plunge_deg")
        a = _angle(_vec_line(*slopes.pole(dip_deg, dip_direction_deg)), _vec_line(line_trend_deg, line_plunge_deg))
        delta_deg = 90.0 - min(a, 180.0 - a)
    s = math.sin(math.radians(delta_deg))
    w_cap = 1.0 / math.sin(math.radians(cutoff_deg))
    w_un = 1.0 / s if s > _TOL else math.inf
    notes = []
    if not 15.0 <= cutoff_deg <= 20.0:
        notes.append(f"cut-off {cutoff_deg:g} deg is outside the conventional 15 to 20 deg")
    if delta_deg < cutoff_deg:
        notes.append("set close to parallel with the sampling line: under-represented even after weighting; "
                     "sample in another direction")
    return {"delta_deg": delta_deg, "w_uncapped": w_un, "w": min(w_un, w_cap), "w_cap": w_cap,
            "capped": bool(w_un > w_cap), "notes": notes}


# ---------------------------------------------------------------------------
# Kinematic tests on a portal face or cut slope (not the roof or walls of an opening)
# ---------------------------------------------------------------------------


@tool("kinematic_planar_sliding", chapters=["9", "C"], book_ref="sec:mode-and-orientation",
      summary="Kinematic test for planar sliding of one plane on a portal face or cut slope",
      params={"dip_deg": DIP, "dip_direction_deg": DD, **FACE, "phi_deg": PHI,
              "lateral_limit_deg": {"type": "number", "minimum": 0, "maximum": 90, "default": 20.0,
                                    "description": "allowed difference between plane and face dip directions (deg); "
                                                   "the book's usual limit is about 20"},
              **SURFACE_KIN},
      returns={"possible": "true if planar sliding is kinematically possible",
               "steeper_than_phi": "dip > phi", "daylights": "dip below the face's apparent dip in the dip direction",
               "within_lateral_limit": "dip directions within the lateral limit",
               "face_apparent_dip_deg": "apparent dip of the face in the plane's dip direction (deg)",
               "offset_deg": "difference between plane and face dip directions (deg)",
               "pole_trend_deg": "pole trend (deg)", "pole_plunge_deg": "pole plunge (deg)"})
def kinematic_planar_sliding(dip_deg, dip_direction_deg, face_dip_deg, face_dip_direction_deg, phi_deg,
                             lateral_limit_deg=20.0, surface="portal_face"):
    """Planar sliding test (Chapter 9, sec:mode-and-orientation): one plane slides alone when it dips more steeply
    than phi, daylights in the free face (dips less than the face's apparent dip in its dip direction) and its dip
    direction lies within about 20 deg of the face's. Written for a slope face, so it applies to a portal face or a
    cut slope; it is refused for the roof or a sidewall of an underground opening (use wedge_removability)."""
    _refuse_roof(surface)
    r = slopes.planar_kinematics(dip_deg, dip_direction_deg, face_dip_deg, face_dip_direction_deg, phi_deg,
                                 lateral_limit_deg)
    tr, pl = slopes.pole(dip_deg, dip_direction_deg)
    notes = []
    if face_dip_deg == 0:
        notes.append("a horizontal face: nothing daylights")
    if abs(dip_deg - phi_deg) < 3:
        notes.append("dip within 3 deg of phi: the outcome depends on the friction angle assumed")
    return {"possible": r["Possible"], "steeper_than_phi": r["Steeper than phi"], "daylights": r["Daylights"],
            "within_lateral_limit": r["Within lateral limit"], "face_apparent_dip_deg": r["Face apparent dip (deg)"],
            "offset_deg": r["Offset from face (deg)"], "pole_trend_deg": tr, "pole_plunge_deg": pl, "notes": notes}


@tool("kinematic_wedge_sliding", chapters=["9", "C"], book_ref="sec:mode-and-orientation",
      summary="Kinematic test for wedge sliding along the line of intersection of two planes on a portal face or cut slope",
      params={**_plane("plane1_", "plane 1"), **_plane("plane2_", "plane 2"), **FACE, "phi_deg": PHI, **SURFACE_KIN},
      returns={"possible": "true if wedge sliding is kinematically possible",
               "trend_deg": "trend of the line of intersection (deg)", "plunge_deg": "plunge of the line (deg)",
               "steeper_than_phi": "plunge > phi", "daylights": "plunge below the face's apparent dip in its trend",
               "face_apparent_dip_deg": "apparent dip of the face in the line's trend (deg)",
               "sliding_on": "both_planes, plane_1, plane_2 or none: Hocking's refinement (one plane slides alone), "
                             "from geo_platform.slopes; beyond the book, which tests only plunge > phi and daylight"})
def kinematic_wedge_sliding(plane1_dip_deg, plane1_dip_direction_deg, plane2_dip_deg, plane2_dip_direction_deg,
                            face_dip_deg, face_dip_direction_deg, phi_deg, surface="portal_face"):
    """Wedge sliding test (Chapter 9, sec:mode-and-orientation): the wedge slides along the line of intersection
    when the line plunges more steeply than phi and daylights in the face (plunges less than the face's apparent
    dip in its trend), with the third surface acting as release. sliding_on adds Hocking's refinement, which the book
    does not print (from geo_platform.slopes): if one plane's dip direction lies between the line's trend and the
    face's dip direction, that plane slides alone. Applies to a portal face or cut slope; refused for the roof or a
    sidewall of an underground opening (use wedge_removability) and for parallel planes."""
    _refuse_roof(surface)
    stereo_intersection(plane1_dip_deg, plane1_dip_direction_deg, plane2_dip_deg, plane2_dip_direction_deg)
    r = slopes.wedge_kinematics((plane1_dip_deg, plane1_dip_direction_deg), (plane2_dip_deg, plane2_dip_direction_deg),
                                face_dip_deg, face_dip_direction_deg, phi_deg)
    on = {"both planes": "both_planes", "plane 1 alone": "plane_1", "plane 2 alone": "plane_2"}.get(r["Sliding on"], "none")
    notes = []
    if abs(r["Plunge (deg)"] - phi_deg) < 3:
        notes.append("plunge within 3 deg of phi: the outcome depends on the friction angle assumed")
    return {"possible": r["Possible"], "trend_deg": r["Trend (deg)"], "plunge_deg": r["Plunge (deg)"],
            "steeper_than_phi": r["Steeper than phi"], "daylights": r["Daylights"],
            "face_apparent_dip_deg": r["Face apparent dip (deg)"], "sliding_on": on, "notes": notes}


# ---------------------------------------------------------------------------
# Block theory: joint pyramids, removability and mode (Goodman and Shi 1985)
# ---------------------------------------------------------------------------


def _normals(a: dict) -> np.ndarray:
    n = np.array([slopes.plane_normal(a[f"plane{i}_dip_deg"], a[f"plane{i}_dip_direction_deg"]) for i in (1, 2, 3)])
    if abs(np.linalg.det(n)) < 1e-6:
        raise ToolError("the three planes do not form a tetrahedral block: two are parallel or all three share one "
                        "line of intersection, so the faces never close")
    return n


def _jp_rays(n: np.ndarray, code: str) -> tuple[np.ndarray, np.ndarray]:
    """Outward normals m_i (JP = {d: m_i.d <= 0}) and the three edge rays of the joint pyramid of ``code``."""
    m = np.array([n[i] if c == "1" else -n[i] for i, c in enumerate(code)])
    rays = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        e = np.cross(m[i], m[j])
        e /= np.linalg.norm(e)
        if np.dot(m[k], e) > 0:
            e = -e
        rays.append(e)
    return m, np.array(rays)


def _opening(surface, wall_facing_deg, opening_trend_deg, opening_plunge_deg) -> np.ndarray:
    if surface == "roof":
        return np.array([0.0, 0.0, -1.0])
    if surface == "floor":
        return np.array([0.0, 0.0, 1.0])
    if surface == "sidewall":
        if wall_facing_deg is None:
            raise ToolError("a sidewall needs wall_facing_deg, the azimuth from the rock into the opening")
        a = math.radians(wall_facing_deg)
        return np.array([math.sin(a), math.cos(a), 0.0])
    if opening_trend_deg is None or opening_plunge_deg is None:
        raise ToolError("a general free surface needs opening_trend_deg and opening_plunge_deg (its normal pointing "
                        "from the rock into the opening)")
    t, p = math.radians(opening_trend_deg), math.radians(opening_plunge_deg)
    return np.array([math.cos(p) * math.sin(t), math.cos(p) * math.cos(t), -math.sin(p)])


def _removable_codes(n: np.ndarray, f: np.ndarray) -> list[str]:
    out = []
    for code in [f"{a}{b}{c}" for a in "01" for b in "01" for c in "01"]:
        _, rays = _jp_rays(n, code)
        if np.all(rays @ f > 1e-9):
            out.append(code)
    return out


def _mode(n: np.ndarray, code: str) -> dict:
    """Mode of a removable block under gravity (Goodman and Shi): free fall, sliding on one face, or on two."""
    g = np.array([0.0, 0.0, -1.0])
    m, _ = _jp_rays(n, code)
    mg = m @ g
    if np.all(mg <= 1e-12):
        return {"mode": "free_fall", "sliding_planes": [], "sliding_trend_deg": None, "sliding_plunge_deg": 90.0}
    for i in range(3):
        if mg[i] <= 1e-12:
            continue
        s = g - np.dot(g, n[i]) * n[i]
        if np.linalg.norm(s) < 1e-9:
            continue
        s /= np.linalg.norm(s)
        if all(np.dot(m[j], s) < -1e-12 for j in range(3) if j != i):
            t, p = slopes.trend_plunge(s)
            return {"mode": "single_plane_sliding", "sliding_planes": [i + 1], "sliding_trend_deg": t,
                    "sliding_plunge_deg": p}
    for i, j, k in ((0, 1, 2), (1, 2, 0), (0, 2, 1)):
        line = np.cross(n[i], n[j])
        line /= np.linalg.norm(line)
        if np.dot(line, g) < 0:
            line = -line
        coef = np.linalg.solve(np.c_[line, m[i], m[j]], g)
        if coef[0] > 0 and coef[1] > 1e-12 and coef[2] > 1e-12 and np.dot(m[k], line) < -1e-12:
            t, p = slopes.trend_plunge(line)
            return {"mode": "two_plane_sliding", "sliding_planes": sorted([i + 1, j + 1]), "sliding_trend_deg": t,
                    "sliding_plunge_deg": p}
    return {"mode": "no_mode_held_by_gravity", "sliding_planes": [], "sliding_trend_deg": None,
            "sliding_plunge_deg": None}


@tool("wedge_removability", chapters=["9", "C"], book_ref="sec:removability-projection",
      summary="Block theory for three sets: which joint pyramid is removable at a free surface, and its mode",
      params={**THREE,
              "surface": {"type": "string", "enum": ["roof", "sidewall", "floor", "general"],
                          "description": "planar free surface (tangent plane): roof (opening below), sidewall "
                                         "(vertical, give wall_facing_deg), floor, or general"},
              "wall_facing_deg": {"type": "number", "minimum": 0, "maximum": 360, "default": None,
                                  "description": "sidewall only: azimuth from the rock INTO the opening (deg); a wall "
                                                 "striking north-south that opens to the east faces 90"},
              "opening_trend_deg": _opt(TREND, "general surface: trend of its normal pointing into the opening (deg)"),
              "opening_plunge_deg": _opt({"type": "number", "minimum": -90, "maximum": 90},
                                         "general surface: plunge of that normal (deg), positive downward, negative "
                                         "upward (a roof is +90)"),
              "phi_deg": {**PHI, "default": None,
                          "description": "optional friction angle (deg): a sliding mode is kinematically possible "
                                         "only if the sliding direction plunges more steeply"}},
      returns={"removable_jp": "codes of the removable joint pyramids (digit i: 0 above plane i, 1 below)",
               "mode": "free_fall, single_plane_sliding, two_plane_sliding or no_mode_held_by_gravity",
               "sliding_planes": "planes the block slides on (1-based)",
               "sliding_trend_deg": "trend of the sliding direction (deg)",
               "sliding_plunge_deg": "plunge of the sliding direction (deg)",
               "moves_under_gravity": "true if the mode can develop (free fall; or sliding with plunge > phi_deg), "
                                      "false if not, null for a sliding mode when phi_deg is not given"})
def wedge_removability(plane1_dip_deg, plane1_dip_direction_deg, plane2_dip_deg, plane2_dip_direction_deg,
                       plane3_dip_deg, plane3_dip_direction_deg, surface, wall_facing_deg=None,
                       opening_trend_deg=None, opening_plunge_deg=None, phi_deg=None):
    """Removability test of block theory (Chapter 9, sec:removability-projection; Appendix C,
    sec:block-and-wedge-construction). Each sign combination of the three planes is a joint pyramid (JP); a JP is
    removable when it shares no direction with the excavation pyramid, i.e. all its edges point into the opening.
    Orientation only: no strength or size. For a curved profile apply it to the tangent plane at each place. The
    mode of the removable block under gravity follows Goodman and Shi: free fall if gravity lies in the JP, else
    sliding on one face or along the intersection of two."""
    a = locals()
    n = _normals(a)
    f = _opening(surface, wall_facing_deg, opening_trend_deg, opening_plunge_deg)
    codes = _removable_codes(n, f)
    notes = []
    if not codes:
        notes.append("no joint pyramid is strictly removable (an edge lies in the free surface)")
        return {"removable_jp": [], "mode": None, "sliding_planes": [], "sliding_trend_deg": None,
                "sliding_plunge_deg": None, "moves_under_gravity": False, "notes": notes}
    md = _mode(n, codes[0])
    if md["mode"] == "free_fall":
        moves = True
    elif md["mode"] == "no_mode_held_by_gravity":
        moves = False
        notes.append("the removable block is held in place by gravity (e.g. a floor block)")
    elif phi_deg is None:
        moves = None
        notes.append("sliding mode: undetermined without the friction angle; the block moves only if the sliding "
                     "direction plunges more steeply than phi (sec:mode-and-orientation); give phi_deg")
    else:
        moves = bool(md["sliding_plunge_deg"] > phi_deg)
    return {"removable_jp": codes, **md, "moves_under_gravity": moves, "notes": notes}


# ---------------------------------------------------------------------------
# Crown wedge in a flat roof (fig:crown-wedge-orientation; f3.crown_wedge)
# ---------------------------------------------------------------------------


def _crown_unit(n: np.ndarray):
    """Unit roof wedge of the removable JP: base vertices on z = 0, apex, base area, for unit plane offsets."""
    codes = _removable_codes(n, np.array([0.0, 0.0, -1.0]))
    if len(codes) != 1:
        raise ToolError("no single removable roof wedge: a line of intersection lies in the roof plane")
    m, _ = _jp_rays(n, codes[0])
    h = m[:, :2]
    if np.any(np.linalg.norm(h, axis=1) < 1e-6):
        raise ToolError("a plane parallel to the roof does not cut it: no tetrahedral crown wedge")
    verts = np.array([np.linalg.solve(h[[i, j]], np.ones(2)) for i, j in ((0, 1), (1, 2), (2, 0))])
    apex = np.linalg.solve(m, np.ones(3))
    if apex[2] <= 0:
        raise ToolError("the planes do not close above the roof: no finite crown wedge")
    e1, e2 = verts[1] - verts[0], verts[2] - verts[0]
    area = 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0])
    return codes[0], verts, apex, area


def _crown_at(verts, apex, area, span, trend):
    a = math.radians(trend)
    w = np.array([math.cos(a), -math.sin(a)])       # horizontal, across the axis
    u = np.array([math.sin(a), math.cos(a)])        # along the axis
    p = verts @ w
    s = span / (p.max() - p.min())
    q = verts @ u
    return area * apex[2] / 3 * s ** 3, apex[2] * s, area * s * s, (q.max() - q.min()) * s


@tool("wedge_crown_geometry", chapters=["9", "C", "F"], book_ref="sec:tunnel-wedges",
      summary="Largest crown wedge of three sets in a flat roof: apex height, volume, weight, mode and bolt demand",
      params={**THREE,
              "span_m": {"type": "number", "exclusiveMinimum": 0,
                         "description": "roof SPAN, the full width of the opening across the axis (m), not a radius"},
              "axis_trend_deg": {"type": "number", "minimum": 0, "maximum": 360,
                                 "description": "trend of the tunnel or cavern axis (deg)"},
              "unit_weight_kn_m3": {"type": "number", "exclusiveMinimum": 0, "maximum": 40,
                                    "description": "unit weight of the rock (kN/m3), NOT the density in kg/m3"},
              "fs_target": {"type": "number", "minimum": 1, "default": None,
                            "description": "target factor of safety for the bolt force (free fall only)"},
              "bolt_capacity_kn": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                   "description": "working capacity of one bolt (kN), for the number of bolts"}},
      returns={"volume_m3": "wedge volume (m3)", "apex_height_m": "apex height above the roof (m)",
               "weight_kn": "wedge weight (kN)", "base_area_m2": "area of the base triangle (m2)",
               "base_length_along_axis_m": "length of the base along the axis (m)",
               "removable_jp": "code of the removable roof joint pyramid", "mode": "mode of the wedge under gravity",
               "bolt_force_kn": "required total bolt force FS x W (kN), free fall",
               "n_bolts": "number of bolts, rounded up"})
def wedge_crown_geometry(plane1_dip_deg, plane1_dip_direction_deg, plane2_dip_deg, plane2_dip_direction_deg,
                         plane3_dip_deg, plane3_dip_direction_deg, span_m, axis_trend_deg, unit_weight_kn_m3,
                         fs_target=None, bolt_capacity_kn=None):
    """Largest tetrahedral wedge three sets can release from a flat roof of a given span (Chapter 9,
    sec:tunnel-wedges, fig:crown-wedge-orientation; Appendix C): the base triangle is scaled until its width across
    the axis equals the span; volume = base area x apex height / 3, weight = volume x unit weight. Weight scales
    with the cube of the span. With fs_target, the free-fall bolt force is T = FS x W (no clamping in a relaxed
    roof, Appendix F sec:seq-wedge); a sliding wedge needs the limit-equilibrium analysis instead and is refused.
    Flat crown only: for the sidewalls and the face use wedge_removability (removable block and mode); their wedge
    size needs a separate geometry this tool does not compute."""
    a = locals()
    n = _normals(a)
    code, verts, apex, area = _crown_unit(n)
    vol, h, base, length = _crown_at(verts, apex, area, span_m, axis_trend_deg)
    md = _mode(n, code)
    out = {"volume_m3": vol, "apex_height_m": h, "weight_kn": vol * unit_weight_kn_m3, "base_area_m2": base,
           "base_length_along_axis_m": length, "removable_jp": code, "mode": md["mode"],
           "sliding_planes": md["sliding_planes"], "sliding_plunge_deg": md["sliding_plunge_deg"], "notes": []}
    if unit_weight_kn_m3 < 15:
        out["notes"].append(f"unit weight {unit_weight_kn_m3:g} kN/m3 is low for rock")
    if bolt_capacity_kn is not None and fs_target is None:
        raise ToolError("the number of bolts needs fs_target as well as bolt_capacity_kn")
    if fs_target is not None:
        if md["mode"] != "free_fall":
            raise ToolError(f"the wedge does not fall freely; its mode is {md['mode'].replace('_', ' ')} on "
                            f"plane(s) {md['sliding_planes']}: the bolt force needs the limit-equilibrium sliding "
                            "analysis with the shear strength of those planes (sec:blocky-rock, Appendix F "
                            "sec:seq-wedge), not T = FS x W")
        t = fs_target * out["weight_kn"]
        out["bolt_force_kn"] = t
        out["notes"].append("bolts must cross the faces and anchor beyond the apex; cohesion across the faces and "
                            "clamping neglected (conservative); bolts taken as vertical (App F asks for the optimum "
                            "orientation)")
        if bolt_capacity_kn is not None:
            out["n_bolts"] = int(math.ceil(t / bolt_capacity_kn - 1e-9))
    return out


@tool("wedge_crown_orientation_sweep", chapters=["9", "C"], book_ref="sec:mode-and-orientation",
      summary="Crown wedge volume against tunnel axis trend: worst and best alignment for three sets",
      params={**THREE,
              "span_m": {"type": "number", "exclusiveMinimum": 0,
                         "description": "roof SPAN across the axis (m), not a radius"},
              "step_deg": {"type": "number", "exclusiveMinimum": 0, "maximum": 15, "default": 1.0,
                           "description": "step of the axis trend sweep (deg)"},
              "unit_weight_kn_m3": {"type": "number", "exclusiveMinimum": 0, "maximum": 40, "default": None,
                                    "description": "unit weight (kN/m3) for weights, optional"}},
      returns={"worst_trend_deg": "axis trend giving the largest wedge (deg)", "worst_volume_m3": "largest volume (m3)",
               "worst_apex_height_m": "its apex height (m)", "best_trend_deg": "axis trend giving the smallest wedge",
               "best_volume_m3": "smallest volume (m3)", "best_apex_height_m": "its apex height (m)",
               "volume_ratio": "worst / best (-)", "profile": "volume every 10 deg of trend, 0 to 170"})
def wedge_crown_orientation_sweep(plane1_dip_deg, plane1_dip_direction_deg, plane2_dip_deg, plane2_dip_direction_deg,
                                  plane3_dip_deg, plane3_dip_direction_deg, span_m, step_deg=1.0,
                                  unit_weight_kn_m3=None):
    """Excavation orientation as the design variable (Chapter 9, sec:mode-and-orientation,
    fig:crown-wedge-orientation): the largest crown wedge in a flat roof of the given span is computed for axis
    trends from 0 to 180 deg, and the worst and best alignments are returned. Rotation alone can shrink the wedge
    several-fold; the alignment that minimises the wedge must still be traded against boundary stress (Chapter 8)."""
    a = locals()
    n = _normals(a)
    _, verts, apex, area = _crown_unit(n)
    trends = np.arange(0.0, 180.0 + 1e-9, step_deg)
    res = [_crown_at(verts, apex, area, span_m, t) for t in trends]
    vol = np.array([r[0] for r in res])
    hh = np.array([r[1] for r in res])
    i, j = int(vol.argmax()), int(vol.argmin())
    out = {"worst_trend_deg": float(trends[i]) % 180.0, "worst_volume_m3": vol[i], "worst_apex_height_m": hh[i],
           "best_trend_deg": float(trends[j]) % 180.0, "best_volume_m3": vol[j], "best_apex_height_m": hh[j],
           "volume_ratio": vol[i] / vol[j],
           "profile": [{"axis_trend_deg": t, "volume_m3": _crown_at(verts, apex, area, span_m, t)[0]}
                       for t in range(0, 180, 10)],
           "notes": ["trend and trend + 180 give the same wedge"]}
    if unit_weight_kn_m3 is not None:
        out["worst_weight_kn"] = vol[i] * unit_weight_kn_m3
        out["best_weight_kn"] = vol[j] * unit_weight_kn_m3
    return out
