"""Chapter 24: shafts, caverns and multiple openings.

Boundary stress of an elliptical opening against W/H and k (Appendix D, sec:elliptical, the expressions plotted in
fig:elliptical-stress), the stress a cavern cross-section carries for a given plan orientation of its long axis, the
wall stress of a circular shaft in the two horizontal stresses (fig:shaft-stress), the two base checks of a
soft-ground shaft (base heave by the stability ratio, hydraulic uplift of the plug; fig:shaft-base-stability), the
zone of influence of a circular opening (fig:zone-of-influence), and the tributary-area pillar stress and pillar
factor of safety (fig:pillar-stress, Appendix F sec:seq-pillar). The book computes these only in its figure scripts
(tools/figs/f9.py: shaft_stress, zone_of_influence, pillar_stress; tools/classic_figures.py: elliptical), so they
are reimplemented here. The Kirsch solution for a circular opening at any point is kirsch_stresses (Chapter 16
module), which also serves this chapter and is not duplicated.
"""

from __future__ import annotations

import math

from ..core import ToolError, tool

GAMMA_W = 9.81          # Appendix E: a head of 1 m of water = 9.81 kPa
ZONE_PCT = 5.0          # sec:zone-influence-shadows: disturbance below about 5 per cent of the field stress
WH_VIOLENT = 1.5        # Appendix F sec:seq-pillar, step 7: W/H below about 1.5, failure potentially violent
N_CRIT = 6.0            # Chapter 13 sec:face-stability-analysis: instability above a ratio of about six
K_HYDRO_TOL = 0.05      # tool's own tolerance on k = 1 for the hydrostatic zone-of-influence bound (not in the book)
UCS_NOT_WELL_BELOW = 0.5    # tool's reading of "well below sigma_ci" (App F sec:seq-pillar step 4): note above it
UCS_APPROACHING = 0.8       # tool's reading of "approaching the intact value" (step 4): refused at or above it

_PROFILES = ("elliptical", "circular", "horseshoe", "mushroom", "rectangular", "square")


def _ellipse(p: float, k: float, q: float) -> tuple[float, float]:
    """Appendix D sec:elliptical: wall p(2W/H + 1 - k), crown p(k(2H/W + 1) - 1)."""
    return p * (2.0 * q + 1.0 - k), p * (k * (2.0 / q + 1.0) - 1.0)


def _tension_notes(wall: float, crown: float) -> list[str]:
    notes = []
    if crown < 0:
        notes.append("tension at the crown: the crown is destressed and blocks are unclamped")
    if wall < 0:
        notes.append("tension at the walls: the walls are destressed and blocks are unclamped")
    return notes


# ---------------------------------------------------------------------------
# Elliptical openings and cavern orientation
# ---------------------------------------------------------------------------

@tool("ellipse_boundary_stress", chapters=["24", "D"], book_ref="sec:elliptical",
      summary="Wall and crown boundary stress of an elliptical opening against W/H and k; harmonic shape W/H = k",
      params={"sigma_v_mpa": {"type": "number", "exclusiveMinimum": 0,
                              "description": "vertical far-field stress p0 (MPa)"},
              "k": {"type": "number", "minimum": 0,
                    "description": "HORIZONTAL over VERTICAL far-field stress in the plane of the section, "
                                   "sigma_h/sigma_v (-); not its inverse"},
              "width_m": {"type": "number", "exclusiveMinimum": 0,
                          "description": "width W of the opening (horizontal axis) (m)"},
              "height_m": {"type": "number", "exclusiveMinimum": 0,
                           "description": "height H of the opening (vertical axis) (m)"},
              "profile": {"type": "string", "enum": list(_PROFILES), "default": "elliptical",
                          "description": "shape of the opening; the closed form applies to elliptical and "
                                         "circular profiles only"}},
      returns={"w_over_h": "W/H (-)", "sigma_wall_mpa": "tangential stress at the ends of the horizontal axis, "
                                                          "the walls (MPa)",
               "sigma_crown_mpa": "tangential stress at the ends of the vertical axis, crown and invert (MPa)",
               "wall_factor": "sigma_wall/p0 (-)", "crown_factor": "sigma_crown/p0 (-)",
               "peak_mpa": "larger of the two (MPa)", "peak_location": "wall or crown",
               "harmonic_w_over_h": "W/H at which wall and crown stresses are equal, = k (-); omitted for k = 0, "
                                    "where no harmonic ellipse exists",
               "harmonic_stress_mpa": "the uniform boundary stress of the harmonic shape, p0(1 + k) (MPa)"})
def ellipse_boundary_stress(sigma_v_mpa, k, width_m, height_m, profile="elliptical"):
    """Boundary stress of an elliptical opening, width W and height H, in a field of vertical stress p0 and
    horizontal k p0 (Appendix D, Chapter 24): sigma_wall = p0(2W/H + 1 - k), sigma_crown = p0(k(2H/W + 1) - 1).
    The two are equal at W/H = k (the harmonic shape), which minimises the peak; a tall opening in high horizontal
    stress concentrates stress in its crown. W = H recovers Kirsch (3 - k, 3k - 1). Elastic, plane strain, elliptical
    or circular profiles only: corner values govern angular profiles and need a numerical model."""
    if profile not in ("elliptical", "circular"):
        raise ToolError(f"the closed-form expressions give crown and wall stress of an ellipse; a {profile} profile "
                        "is governed by its corner or haunch concentration, which they do not give: obtain it "
                        "numerically (Chapter 17)")
    q = width_m / height_m
    if profile == "circular" and abs(q - 1.0) > 0.02:
        raise ToolError(f"a circular profile has W = H, but W/H = {q:.2f} was given")
    wall, crown = _ellipse(sigma_v_mpa, k, q)
    notes = _tension_notes(wall, crown)
    if q > 4 or q < 0.5:
        notes.append(f"W/H = {q:.2f} is outside the range 0.5 to 4 plotted in fig:elliptical-stress")
    out = {"w_over_h": q, "sigma_wall_mpa": wall, "sigma_crown_mpa": crown,
           "wall_factor": wall / sigma_v_mpa, "crown_factor": crown / sigma_v_mpa,
           "peak_mpa": max(wall, crown), "peak_location": "wall" if wall >= crown else "crown",
           "harmonic_stress_mpa": sigma_v_mpa * (1.0 + k), "notes": notes}
    if k > 0:
        out["harmonic_w_over_h"] = k
    else:
        notes.append("k = 0 (uniaxial vertical stress): no harmonic ellipse exists")
    return out


@tool("cavern_section_stress", chapters=["24", "D"], book_ref="sec:cavern-applications-orientation",
      summary="Stress across a cavern section for a plan orientation of its long axis, and crown and wall stress",
      params={"sigma_v_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "vertical stress (MPa)"},
              "sigma_hmax_mpa": {"type": "number", "minimum": 0,
                                 "description": "major horizontal stress sigma_H (MPa)"},
              "sigma_hmin_mpa": {"type": "number", "minimum": 0,
                                 "description": "minor horizontal stress sigma_h (MPa)"},
              "axis_to_sigma_hmax_deg": {"type": "number", "minimum": 0, "maximum": 90,
                                         "description": "plan angle between the cavern LONG AXIS and the direction "
                                                        "of sigma_H (deg); 0 = axis parallel to sigma_H"},
              "width_m": {"type": "number", "exclusiveMinimum": 0, "description": "span W of the cavern (m)"},
              "height_m": {"type": "number", "exclusiveMinimum": 0,
                           "description": "total height H of the cavern, invert to crown (m)"}},
      returns={"sigma_across_mpa": "horizontal stress acting in the plane of the cross-section (MPa)",
               "sigma_along_mpa": "horizontal stress along the cavern axis (MPa)",
               "k_section": "sigma_across/sigma_v (-)", "w_over_h": "W/H of the section (-)",
               "sigma_crown_mpa": "crown stress at this orientation, ellipse approximation (MPa)",
               "sigma_wall_mpa": "wall stress at this orientation, ellipse approximation (MPa)",
               "crown_axis_parallel_mpa": "crown stress with the axis parallel to sigma_H (MPa)",
               "crown_axis_perpendicular_mpa": "crown stress with the axis perpendicular to sigma_H (MPa)",
               "wall_axis_parallel_mpa": "wall stress, axis parallel to sigma_H (MPa)",
               "wall_axis_perpendicular_mpa": "wall stress, axis perpendicular to sigma_H (MPa)"})
def cavern_section_stress(sigma_v_mpa, sigma_hmax_mpa, sigma_hmin_mpa, axis_to_sigma_hmax_deg, width_m, height_m):
    """Orientation of a cavern (Chapter 24): the cross-section is loaded by the horizontal stress normal to the long
    axis, sigma_across = sigma_H sin^2(beta) + sigma_h cos^2(beta), beta the plan angle between axis and sigma_H
    (standard stress transformation; the book teaches only the parallel and perpendicular cases). The crown and
    wall stresses then follow from the elliptical-opening expressions of Appendix D with k = sigma_across/sigma_v,
    the tool's approximation for a real cavern profile. An axis parallel to sigma_H loads the section
    with sigma_h and minimises the crown peak, at the cost of less destressed walls. Stress only: the structural
    (joint-set) control on orientation is a separate check (Chapter 9)."""
    if sigma_hmin_mpa > sigma_hmax_mpa:
        raise ToolError(f"sigma_hmin = {sigma_hmin_mpa:g} MPa exceeds sigma_hmax = {sigma_hmax_mpa:g} MPa: the major "
                        "and minor horizontal stresses are swapped or inconsistent")
    b = math.radians(axis_to_sigma_hmax_deg)
    across = sigma_hmax_mpa * math.sin(b) ** 2 + sigma_hmin_mpa * math.cos(b) ** 2
    along = sigma_hmax_mpa * math.cos(b) ** 2 + sigma_hmin_mpa * math.sin(b) ** 2
    q = width_m / height_m
    wall, crown = _ellipse(sigma_v_mpa, across / sigma_v_mpa, q)
    wall_par, crown_par = _ellipse(sigma_v_mpa, sigma_hmin_mpa / sigma_v_mpa, q)
    wall_per, crown_per = _ellipse(sigma_v_mpa, sigma_hmax_mpa / sigma_v_mpa, q)
    notes = ["cavern profile approximated by an ellipse of the same W/H; arch and corner details need a numerical "
             "model"] + _tension_notes(wall, crown)
    return {"sigma_across_mpa": across, "sigma_along_mpa": along, "k_section": across / sigma_v_mpa,
            "w_over_h": q, "sigma_crown_mpa": crown, "sigma_wall_mpa": wall,
            "crown_axis_parallel_mpa": crown_par, "crown_axis_perpendicular_mpa": crown_per,
            "wall_axis_parallel_mpa": wall_par, "wall_axis_perpendicular_mpa": wall_per, "notes": notes}


# ---------------------------------------------------------------------------
# Shafts
# ---------------------------------------------------------------------------

@tool("shaft_wall_stress", chapters="24", book_ref="sec:shaft-stress-lining",
      summary="Tangential stress on the wall of a circular shaft from the two horizontal stresses; spalling azimuth",
      params={"sigma_hmax_mpa": {"type": "number", "exclusiveMinimum": 0,
                                 "description": "major horizontal stress sigma_H (MPa); not the vertical stress"},
              "sigma_hmin_mpa": {"type": "number", "minimum": 0,
                                 "description": "minor horizontal stress sigma_h (MPa)"},
              "sigma_hmax_azimuth_deg": {"type": "number", "minimum": 0, "maximum": 360, "default": None,
                                         "description": "azimuth of sigma_H (deg clockwise from north), optional"},
              "ucs_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "intact uniaxial compressive strength sigma_ci (MPa), optional"}},
      returns={"sigma_theta_max_mpa": "peak wall stress 3 sigma_H - sigma_h, perpendicular to sigma_H (MPa)",
               "sigma_theta_min_mpa": "least wall stress 3 sigma_h - sigma_H, in line with sigma_H (MPa)",
               "k_horizontal": "sigma_h/sigma_H (-)",
               "spalling_azimuth_deg": "azimuth of the peak, where spalling forms (deg, 0-180), if the sigma_H "
                                       "azimuth is given",
               "sigma_max_over_ucs": "sigma_theta_max/sigma_ci (-), if sigma_ci is given",
               "wall_tension": "true if the wall in line with sigma_H is in tension"})
def shaft_wall_stress(sigma_hmax_mpa, sigma_hmin_mpa, sigma_hmax_azimuth_deg=None, ucs_mpa=None):
    """A vertical circular shaft cuts the horizontal stress field, so its wall stress is governed by sigma_H and
    sigma_h, not by the vertical stress (Chapter 24): the peak 3 sigma_H - sigma_h acts perpendicular to sigma_H,
    where spalling forms, and the least, 3 sigma_h - sigma_H, in line with it (fig:shaft-stress). The spalling
    position therefore locates the stress directions. Elastic, circular shaft; compare sigma_max/sigma_ci with the
    spalling screens of Chapters 14 and 15."""
    if sigma_hmin_mpa > sigma_hmax_mpa:
        raise ToolError(f"sigma_hmin = {sigma_hmin_mpa:g} MPa exceeds sigma_hmax = {sigma_hmax_mpa:g} MPa: the major "
                        "and minor horizontal stresses are swapped or inconsistent")
    smax = 3.0 * sigma_hmax_mpa - sigma_hmin_mpa
    smin = 3.0 * sigma_hmin_mpa - sigma_hmax_mpa
    out = {"sigma_theta_max_mpa": smax, "sigma_theta_min_mpa": smin,
           "k_horizontal": sigma_hmin_mpa / sigma_hmax_mpa, "wall_tension": smin < 0,
           "notes": ["elastic, circular shaft; a non-circular shaft loses the compression ring"]}
    if smin < 0:
        out["notes"].append("sigma_h < sigma_H/3: tension on the wall in line with sigma_H")
    if sigma_hmax_azimuth_deg is not None:
        out["spalling_azimuth_deg"] = (sigma_hmax_azimuth_deg + 90.0) % 180.0
    if ucs_mpa is not None:
        out["sigma_max_over_ucs"] = smax / ucs_mpa
    return out


@tool("shaft_base_heave", chapters="24", book_ref="sec:soft-ground-shafts",
      summary="Base heave of a soft-ground shaft in clay: stability ratio N = (sigma_s + gamma H - sigma_T)/s_u",
      params={"depth_m": {"type": "number", "exclusiveMinimum": 0,
                          "description": "excavated depth H of the shaft base below the surface (m)"},
              "gamma_kn_m3": {"type": "number", "exclusiveMinimum": 0, "maximum": 30,
                              "description": "bulk unit weight of the soil (kN/m3), not the density"},
              "su_kpa": {"type": "number", "exclusiveMinimum": 0,
                         "description": "undrained shear strength at the base (kPa), not MPa"},
              "surcharge_kpa": {"type": "number", "minimum": 0, "default": 0.0,
                                "description": "surface surcharge beside the shaft (kPa)"},
              "base_pressure_kpa": {"type": "number", "minimum": 0, "default": 0.0,
                                    "description": "pressure acting on the base inside the shaft (kPa), e.g. water "
                                                   "left in it; 0 = dry base"},
              "soil": {"type": "string", "enum": ["cohesive", "granular"], "default": "cohesive",
                       "description": "soil at the shaft base"},
              "n_critical": {"type": "number", "exclusiveMinimum": 0, "default": N_CRIT,
                             "description": "critical stability ratio; about 6 (Broms and Bennermark 1967)"}},
      returns={"stability_ratio": "N (-)", "heave_likely": "true if N > n_critical",
               "fos": "n_critical/N (-); the tool's own margin, not a factor the book prints",
               "overburden_kpa": "sigma_s + gamma H (kPa)",
               "su_required_kpa": "s_u giving N = n_critical (kPa)"})
def shaft_base_heave(depth_m, gamma_kn_m3, su_kpa, surcharge_kpa=0.0, base_pressure_kpa=0.0, soil="cohesive",
                     n_critical=N_CRIT):
    """Base heave of a shaft in clay (Chapter 24, after Broms and Bennermark 1967): the soil outside, loaded by its
    overburden, fails beneath the wall toe into the base. Screened, by analogy, with the stability ratio of
    Chapter 13 (printed there for a tunnel face; Chapter 24 prints no shaft-base formula),
    N = (sigma_s + gamma H - sigma_T)/s_u, instability above about 6; fos = 6/N is the tool's own margin.
    Total stress, undrained, cohesive ground only; at a granular base the checks are boiling and hydraulic uplift (shaft_base_uplift). Units kPa, m."""
    if soil != "cohesive":
        raise ToolError("the stability ratio is a total-stress check on undrained cohesive ground; at a granular "
                        "base the governing checks are boiling and hydraulic uplift, not base heave by N")
    ob = surcharge_kpa + gamma_kn_m3 * depth_m
    if base_pressure_kpa >= ob:
        raise ToolError(f"base pressure {base_pressure_kpa:g} kPa is at or above the overburden {ob:g} kPa: there is "
                        "no heave load to check")
    n = (ob - base_pressure_kpa) / su_kpa
    notes = ["total-stress screen; undrained, short term"]
    if abs(n / n_critical - 1) < 0.1:
        notes.append("N close to the critical value: refine with Davis et al. (1980) or a numerical model")
    if su_kpa < 1:
        notes.append(f"s_u = {su_kpa:g} kPa is implausibly low: was it given in MPa?")
    return {"stability_ratio": n, "heave_likely": n > n_critical, "fos": n_critical / n, "overburden_kpa": ob,
            "su_required_kpa": (ob - base_pressure_kpa) / n_critical, "notes": notes}


@tool("shaft_base_uplift", chapters="24", book_ref="sec:soft-ground-shafts",
      summary="Hydraulic uplift of the low-permeability plug beneath a shaft: plug weight against aquifer pressure",
      params={"plug_thickness_m": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "thickness t of the low-permeability plug REMAINING below the "
                                                  "excavated base, to the top of the aquifer (m)"},
              "plug_gamma_kn_m3": {"type": "number", "exclusiveMinimum": 0, "maximum": 30,
                                   "description": "bulk unit weight of the plug (kN/m3)"},
              "head_above_plug_base_m": {"type": "number", "minimum": 0,
                                         "description": "head h_w in the aquifer measured upward FROM THE BASE OF THE "
                                                        "PLUG to the piezometric level (m); not the depth to water"},
              "water_in_shaft_m": {"type": "number", "minimum": 0, "default": 0.0,
                                   "description": "depth of water standing in the shaft above its base (m)"},
              "gamma_w_kn_m3": {"type": "number", "exclusiveMinimum": 0, "default": GAMMA_W,
                                "description": "unit weight of water (kN/m3); 9.81 in Appendix E"}},
      returns={"uplift_kpa": "water pressure beneath the plug gamma_w h_w (kPa)",
               "resistance_kpa": "plug weight per area plus water in the shaft (kPa)",
               "fos": "resistance/uplift (-)", "uplift_likely": "true if fos < 1",
               "t_balance_m": "plug thickness at which weight balances uplift (m)"})
def shaft_base_uplift(plug_thickness_m, plug_gamma_kn_m3, head_above_plug_base_m, water_in_shaft_m=0.0,
                      gamma_w_kn_m3=GAMMA_W):
    """Hydraulic uplift (Chapter 24, fig:shaft-base-stability): the head h_w in a confined aquifer acts beneath the
    plug of thickness t remaining between the shaft base and the aquifer, and the plug weight W resists it.
    FoS = (gamma t + gamma_w h_in)/(gamma_w h_w), per unit area, h_in the water left in the shaft. Pumping the shaft
    dry removes weight; reducing the head beneath the plug, taking the cut-off into the aquitard, or thickening the
    plug (jet grouting, freezing) are the remedies."""
    u = gamma_w_kn_m3 * head_above_plug_base_m
    w = plug_gamma_kn_m3 * plug_thickness_m + gamma_w_kn_m3 * water_in_shaft_m
    if u == 0:
        raise ToolError("no head beneath the plug: there is no uplift to check")
    t_bal = max(u - gamma_w_kn_m3 * water_in_shaft_m, 0.0) / plug_gamma_kn_m3
    notes = ["per unit area; plug shear on the walls neglected"]
    return {"uplift_kpa": u, "resistance_kpa": w, "fos": w / u, "uplift_likely": w < u, "t_balance_m": t_bal,
            "notes": notes}


# ---------------------------------------------------------------------------
# Interaction between openings
# ---------------------------------------------------------------------------

@tool("opening_zone_of_influence", chapters="24", book_ref="sec:zone-influence-shadows",
      summary="Zone of influence of a circular opening in a hydrostatic field, and whether two openings interact",
      params={"diameter_m": {"type": "number", "exclusiveMinimum": 0,
                             "description": "DIAMETER D of the opening (m), not the radius"},
              "threshold_pct": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 100,
                                "default": ZONE_PCT,
                                "description": "disturbance bounding the zone, per cent of the field stress "
                                               "(default 5); a percentage, not a fraction"},
              "clear_distance_m": {"type": "number", "minimum": 0, "default": None,
                                   "description": "clear distance between the boundaries of two openings, i.e. the "
                                                  "pillar width (m), not the centre-to-centre spacing; optional"},
              "diameter_2_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "diameter of the second opening (m); default = the same as the first"},
              "k": {"type": "number", "exclusiveMinimum": 0, "default": 1.0,
                    "description": "horizontal/vertical stress ratio; the bound holds for k = 1 only"}},
      returns={"zone_clear_distance_m": "clear distance from the boundary at which the disturbance falls to the "
                                        "threshold (m)",
               "zone_clear_over_diameter": "the same over D (-); 1.74 at 5 per cent",
               "zone_radius_m": "radius of the zone from the centre of the opening (m)",
               "disturbance_pct": "disturbance p0(a/r)^2 at the clear distance given, per cent of p0",
               "zone_clear_distance_2_m": "zone extent from the boundary of the second opening (m), if a clear "
                                          "distance is given",
               "interact": "true if the clear distance is inside the zone of the larger opening"})
def opening_zone_of_influence(diameter_m, threshold_pct=ZONE_PCT, clear_distance_m=None, diameter_2_m=None, k=1.0):
    """Zone of influence (Chapter 24, fig:zone-of-influence): about a circular opening of radius a in a hydrostatic
    field p0, both stress components depart from p0 by p0(a/r)^2, which falls to 5 per cent at a clear distance of
    1.74 D from the boundary. Openings closer than that interact and must be analysed together; superposing
    single-opening solutions is acceptable only while the zones stay clear. Circular opening, hydrostatic, elastic."""
    if abs(k - 1.0) > K_HYDRO_TOL:
        raise ToolError(f"the bound p0(a/r)^2 and d = 1.74 D are for a hydrostatic field (k = 1); with k = {k:g} the "
                        "disturbance depends on direction and has a larger coefficient: use the Kirsch solution "
                        "(kirsch_stresses) or a numerical model")
    rr = math.sqrt(100.0 / threshold_pct)               # r/a at the threshold
    a = diameter_m / 2.0
    zone = (rr - 1.0) * a
    out = {"zone_clear_distance_m": zone, "zone_clear_over_diameter": zone / diameter_m, "zone_radius_m": rr * a,
           "notes": [] if k == 1.0 else [f"k = {k:g} taken as hydrostatic within the tool's own tolerance of "
                                         f"{K_HYDRO_TOL:g} (the book gives the bound for k = 1 only)"]}
    if threshold_pct < 1:
        out["notes"].append(f"threshold {threshold_pct:g} per cent: check it was not given as a fraction")
    if clear_distance_m is not None:
        d2 = diameter_m if diameter_2_m is None else diameter_2_m
        zone2 = (rr - 1.0) * d2 / 2.0
        out["disturbance_pct"] = 100.0 * (a / (a + clear_distance_m)) ** 2
        out["zone_clear_distance_2_m"] = zone2
        out["interact"] = clear_distance_m < max(zone, zone2)
        if out["interact"]:
            out["notes"].append("the openings interact: analyse them together; once yield zones overlap, "
                                "superposition no longer applies")
    return out


@tool("pillar_tributary_stress", chapters=["24", "F"], book_ref="sec:pillar-stress-strength",
      summary="Pillar stress by the tributary area method, sigma_p = gamma z/(1 - e), from the layout or e",
      params={"depth_m": {"type": "number", "exclusiveMinimum": 0,
                          "description": "depth z from the surface to the pillar (m)"},
              "unit_weight_kn_m3": {"type": "number", "exclusiveMinimum": 0, "maximum": 35,
                                    "description": "unit weight of the overburden (kN/m3), not the density in kg/m3"},
              "layout": {"type": "string", "enum": ["square", "strip", "rectangular"], "default": "square",
                         "description": "square pillars (w x w), strip pillars (long walls between parallel "
                                        "openings), or rectangular pillars (w x l); rooms of width b"},
              "pillar_width_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                 "description": "pillar width w (m)"},
              "room_width_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "width b of the opening (room) between pillars (m), not the "
                                              "centre-to-centre spacing"},
              "pillar_length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                  "description": "pillar length l (m), rectangular layout only"},
              "extraction_ratio": {"type": "number", "minimum": 0, "exclusiveMaximum": 1, "default": None,
                                   "description": "extraction ratio e, a fraction of the plan area (-), instead of "
                                                  "the dimensions; not a percentage"}},
      returns={"extraction_ratio": "e (-)", "overburden_mpa": "gamma z (MPa)",
               "pillar_stress_mpa": "sigma_p = gamma z/(1 - e) (MPa)", "stress_ratio": "sigma_p/(gamma z) (-)"})
def pillar_tributary_stress(depth_m, unit_weight_kn_m3, layout="square", pillar_width_m=None, room_width_m=None,
                            pillar_length_m=None, extraction_ratio=None):
    """Tributary area method (Chapter 24, Appendix F sec:seq-pillar): each pillar carries the full overburden over the
    plan area attributed to it, sigma_p = gamma z/(1 - e), e the extraction ratio; twice the overburden at e = 0.5 and
    five times at 0.8. For square pillars e = 1 - (w/(w + b))^2, strip pillars e = b/(w + b), rectangular
    e = 1 - w l/((w + b)(l + b)). Assumes uniform extraction over a wide area and rigid abutments; it overestimates
    the stress in a small group of openings. Units: m, kN/m3 -> MPa."""
    dims = pillar_width_m is not None or room_width_m is not None
    e_dims = None
    if dims:
        if pillar_width_m is None or room_width_m is None:
            raise ToolError("the layout needs both pillar_width_m and room_width_m")
        w, b = pillar_width_m, room_width_m
        if layout == "square":
            e_dims = 1.0 - (w / (w + b)) ** 2
        elif layout == "strip":
            e_dims = b / (w + b)
        else:
            if pillar_length_m is None:
                raise ToolError("a rectangular layout needs pillar_length_m")
            e_dims = 1.0 - w * pillar_length_m / ((w + b) * (pillar_length_m + b))
    if e_dims is None and extraction_ratio is None:
        raise ToolError("give the pillar and room widths or the extraction ratio")
    if e_dims is not None and extraction_ratio is not None and abs(e_dims - extraction_ratio) > 0.01:
        raise ToolError(f"the dimensions give e = {e_dims:.3f} but extraction_ratio = {extraction_ratio:g} was given")
    e = e_dims if e_dims is not None else extraction_ratio
    ob = unit_weight_kn_m3 * depth_m / 1000.0
    notes = ["uniform extraction over a wide area, rigid abutments: overestimates stress in a small group of "
             "openings; obtain stress numerically for an irregular layout"]
    if e > 0.75:
        notes.append(f"e = {e:.2f}: pillar stress rises very steeply at high extraction")
    return {"extraction_ratio": e, "overburden_mpa": ob, "pillar_stress_mpa": ob / (1.0 - e),
            "stress_ratio": 1.0 / (1.0 - e), "notes": notes}


@tool("pillar_factor_of_safety", chapters=["24", "F"], book_ref="sec:seq-pillar",
      summary="Pillar factor of safety strength/stress, width-to-height ratio and post-peak screen",
      params={"pillar_stress_mpa": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "average pillar stress (MPa), e.g. from pillar_tributary_stress"},
              "pillar_strength_mpa": {"type": "number", "exclusiveMinimum": 0,
                                      "description": "pillar strength from an empirical formula for the rock type "
                                                     "(MPa)"},
              "width_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "pillar width W (m), optional"},
              "height_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                           "description": "pillar height H (m), optional"},
              "ucs_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "intact uniaxial compressive strength sigma_ci (MPa), optional check"},
              "target_fos": {"type": "number", "exclusiveMinimum": 0, "default": None,
                             "description": "target FoS for the pillar's duty and design life, optional"}},
      returns={"fos": "strength/stress (-)", "w_over_h": "W/H (-)",
               "post_peak": "potentially_violent (W/H below about 1.5) or load_carrying_after_yield",
               "stiffness_check_needed": "true if the stiffness criterion of Chapter 14 must be checked",
               "meets_target": "true if fos >= target_fos"})
def pillar_factor_of_safety(pillar_stress_mpa, pillar_strength_mpa, width_m=None, height_m=None, ucs_mpa=None,
                            target_fos=None):
    """Pillar design sequence (Appendix F sec:seq-pillar, Chapter 24): FoS = pillar strength/pillar stress, compared
    with a target set by duty and design life. Pillar strength must lie well below sigma_ci; a strength approaching
    it indicates a misapplied formula (refused here at 0.8 sigma_ci or more, the tool's reading of "approaching";
    noted above 0.5 sigma_ci). A slender pillar (W/H below about 1.5) fails suddenly and is treated as potentially
    violent (check the stiffness criterion, burst_stiffness_check); a squat pillar keeps a confined core and carries
    load after yield. Roof and floor bearing must be checked separately."""
    if ucs_mpa is not None and pillar_strength_mpa >= UCS_APPROACHING * ucs_mpa:
        raise ToolError(f"pillar strength {pillar_strength_mpa:g} MPa approaches or exceeds the intact strength "
                        f"{ucs_mpa:g} MPa (at or above {UCS_APPROACHING:g} sigma_ci, the tool's reading of "
                        "'approaching'): App F sec:seq-pillar step 4 treats this as a misapplied empirical formula; "
                        "recompute the strength before any FoS is given")
    if (width_m is None) != (height_m is None):
        raise ToolError("the width-to-height ratio needs both width_m and height_m")
    fos = pillar_strength_mpa / pillar_stress_mpa
    out = {"fos": fos, "notes": ["check roof and floor bearing: a strong pillar on a weak floor can punch"]}
    if ucs_mpa is not None and pillar_strength_mpa > UCS_NOT_WELL_BELOW * ucs_mpa:
        out["notes"].append(f"pillar strength is more than {UCS_NOT_WELL_BELOW:g} sigma_ci (the tool's own threshold): "
                            "the book requires it to be well below sigma_ci; check the formula and its case base")
    if width_m is not None:
        wh = width_m / height_m
        violent = wh < WH_VIOLENT
        out.update(w_over_h=wh, post_peak="potentially_violent" if violent else "load_carrying_after_yield",
                   stiffness_check_needed=violent)
    if target_fos is not None:
        out["meets_target"] = fos >= target_fos
    return out
