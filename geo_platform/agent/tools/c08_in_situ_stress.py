"""Chapter 8: in-situ stress.

The vertical stress gamma z (wrapping geo_platform.rock.insitu_stresses), the stress ratio k from the confined
elastic value, the Hoek and Brown (1980) depth envelope and Sheorey's (1994) thermo-elastic relation, erosional
unloading, the interpretation of a hydraulic fracturing record, the Kirsch breakout relations at a borehole wall,
and the Kirsch bracket of crown and sidewall stress across the envelope. The figure script f3.py (k_depth, erosion,
hydrofrac, breakout, stress_bracket) computes the same relations for the chapter's figures; they are reimplemented
here, not imported. Stresses in MPa, compression positive; depths in metres; angles in degrees.
"""

from __future__ import annotations

import math

from ... import rock
from ..core import ToolError, tool

DEPTH = {"type": "number", "exclusiveMinimum": 0,
         "description": "depth below the present ground surface z (m), not km"}
GAMMA = {"type": "number", "exclusiveMinimum": 0, "maximum": 40,
         "description": "unit weight of the overburden gamma (kN/m3), not the density in kg/m3 or t/m3"}
GAMMA_OPT = {**GAMMA, "default": None,
             "description": "unit weight of the overburden gamma (kN/m3), not the density; optional, gives stresses"}

_SETTINGS = ("level", "steep_slope", "valley_floor", "overhang", "stiff_over_soft")


def _k_envelope(z: float) -> tuple[float, float]:
    """Hoek and Brown (1980): 100/z + 0.3 < k < 1500/z + 0.5, z in metres."""
    return 100.0 / z + 0.3, 1500.0 / z + 0.5


def _k_sheorey(z: float, eh: float) -> float:
    """Sheorey (1994): k = 0.25 + 7 E_h (0.001 + 1/z), E_h in GPa, z in metres."""
    return 0.25 + 7.0 * eh * (0.001 + 1.0 / z)


def _k_confined(nu: float) -> float:
    return nu / (1.0 - nu)


@tool("stress_vertical_overburden", chapters="8", book_ref="sec:k-ratio",
      summary="Vertical stress sigma_v = gamma z from the overburden, and sigma_h = k sigma_v for a given k",
      params={"depth_m": DEPTH, "gamma_kn_m3": GAMMA,
              "k": {"type": "number", "minimum": 0, "default": None,
                    "description": "horizontal/vertical stress ratio (-), optional; gives sigma_h = k sigma_v"},
              "setting": {"type": "string", "enum": list(_SETTINGS), "default": "level",
                          "description": "topographic setting of the site: level ground, beneath a steep slope, "
                                         "beneath a valley floor, beneath an overhang, or a stiff unit bridging "
                                         "over a soft one"}},
      returns={"sigma_v_mpa": "vertical stress (MPa)", "sigma_h_mpa": "horizontal stress k sigma_v (MPa), if k given",
               "sigma_1_mpa": "larger of the two (MPa)", "sigma_3_mpa": "smaller of the two (MPa)"})
def stress_vertical_overburden(depth_m, gamma_kn_m3, k=None, setting="level"):
    """Vertical stress from the weight of the overburden, sigma_v = gamma z (Chapter 8), with gamma in kN/m3 and z
    in m giving MPa as gamma z / 1000. Optionally sigma_h = k sigma_v for a stated k. The book's caveat: the
    approximation fails where topography is steep, beneath a valley or an overhang, and where a stiff unit bridges
    over a soft one; the tool refuses those settings (use a model of the topography instead)."""
    if setting != "level":
        raise ToolError(f"sigma_v = gamma z does not apply in the setting '{setting}': the approximation fails where "
                        "topography is steep, beneath a valley or an overhang, and where a stiff unit bridges over a "
                        "soft one (Chapter 8); the vertical stress needs a model of the topography")
    s = rock.insitu_stresses(depth_m, 0.0 if k is None else k, gamma_kn_m3)
    out = {"sigma_v_mpa": s.sigma_v, "notes": []}
    if k is not None:
        out.update(sigma_h_mpa=s.sigma_h, sigma_1_mpa=s.sigma_1, sigma_3_mpa=s.sigma_3)
    if gamma_kn_m3 < 15:
        out["notes"].append(f"gamma = {gamma_kn_m3:g} kN/m3 is low for rock; check it is a unit weight, not a "
                            "density in t/m3")
    return out


@tool("stress_k_confined_elastic", chapters="8", book_ref="sec:stress-components",
      summary="Horizontal/vertical stress ratio of a laterally confined elastic half-space, k = nu/(1 - nu)",
      params={"nu": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5,
                     "description": "Poisson's ratio (-)"}},
      returns={"k": "stress ratio nu/(1 - nu) (-)"})
def stress_k_confined_elastic(nu):
    """Gravitational loading alone, with full lateral restraint and no tectonic stress: k = nu/(1 - nu) (Chapter 8).
    nu from 0.2 to 0.3 gives k from 0.25 to 0.43. Measured ratios near surface routinely exceed 1, so the book treats
    this value as a lower bound, not as an estimate."""
    return {"k": _k_confined(nu), "notes": ["a lower bound on k, not an estimate (Chapter 8)"]}


@tool("stress_k_envelope_hoek_brown", chapters="8", book_ref="sec:k-ratio",
      summary="Hoek and Brown (1980) depth envelope of the stress ratio k: 100/z + 0.3 < k < 1500/z + 0.5",
      params={"depth_m": DEPTH, "gamma_kn_m3": GAMMA_OPT},
      returns={"k_lower": "lower bound of k (-)", "k_upper": "upper bound of k (-)",
               "sigma_v_mpa": "gamma z (MPa), if gamma given",
               "sigma_h_lower_mpa": "k_lower sigma_v: AVERAGE horizontal stress at the lower bound (MPa), not the "
                                    "minimum horizontal stress sigma_h of hydrofrac_interpret or breakout_*",
               "sigma_h_upper_mpa": "k_upper sigma_v: AVERAGE horizontal stress at the upper bound (MPa), not the "
                                    "maximum horizontal stress sigma_H"})
def stress_k_envelope_hoek_brown(depth_m, gamma_kn_m3=None):
    """Envelope of measured stress ratios k = sigma_h/sigma_v (average horizontal stress) against depth, after Hoek
    and Brown (1980): 100/z + 0.3 < k < 1500/z + 0.5 with z in metres (Chapter 8). At 100 m it admits 1.3 to 15.5,
    at 1000 m 0.4 to 2.0. It establishes a plausible range, not an estimate; give gamma (kN/m3) for the stresses."""
    lo, hi = _k_envelope(depth_m)
    out = {"k_lower": lo, "k_upper": hi, "notes": ["a plausible range, not an estimate"]}
    if gamma_kn_m3 is not None:
        sv = rock.insitu_stresses(depth_m, 1.0, gamma_kn_m3).sigma_v
        out.update(sigma_v_mpa=sv, sigma_h_lower_mpa=lo * sv, sigma_h_upper_mpa=hi * sv)
    if depth_m < 20:
        out["notes"].append("very shallow: the upper bound grows without limit as z falls")
    return out


@tool("sheorey_k_ratio", chapters="8", book_ref="sec:k-ratio",
      summary="Sheorey (1994) thermo-elastic stress ratio k = 0.25 + 7 E_h (0.001 + 1/z) from the rock mass modulus",
      params={"depth_m": DEPTH,
              "eh_gpa": {"type": "number", "exclusiveMinimum": 0,
                         "description": "horizontal deformation modulus of the ROCK MASS E_h (GPa); not the "
                                        "modulus of an intact specimen, and not in MPa"},
              "gamma_kn_m3": GAMMA_OPT},
      returns={"k": "stress ratio (-)", "sigma_v_mpa": "gamma z (MPa), if gamma given",
               "sigma_h_mpa": "k sigma_v, the AVERAGE horizontal stress (MPa), if gamma given; not the minimum "
                              "horizontal stress sigma_h of hydrofrac_interpret or breakout_*",
               "k_envelope_lower": "Hoek-Brown lower bound at this depth (-)",
               "k_envelope_upper": "Hoek-Brown upper bound at this depth (-)",
               "within_envelope": "true if k lies inside the Hoek-Brown envelope"})
def sheorey_k_ratio(depth_m, eh_gpa, gamma_kn_m3=None):
    """Thermo-elastic estimate of the average horizontal/vertical stress ratio (Sheorey 1994, Chapter 8):
    k = 0.25 + 7 E_h (0.001 + 1/z). The expression is dimensionally inhomogeneous: E_h must be in GPa and z in metres.
    E_h is the modulus of the rock mass, not of an intact specimen. A first estimate; the Hoek-Brown envelope at the
    same depth is returned for comparison."""
    k = _k_sheorey(depth_m, eh_gpa)
    lo, hi = _k_envelope(depth_m)
    out = {"k": k, "k_envelope_lower": lo, "k_envelope_upper": hi, "within_envelope": lo <= k <= hi,
           "notes": ["a first estimate; direct determination is warranted where stress governs the design"]}
    if gamma_kn_m3 is not None:
        sv = rock.insitu_stresses(depth_m, k, gamma_kn_m3)
        out.update(sigma_v_mpa=sv.sigma_v, sigma_h_mpa=sv.sigma_h)
    if eh_gpa > 100:
        out["notes"].append(f"E_h = {eh_gpa:g} GPa is stiffer than a rock mass usually is: check it is not an "
                            "intact-specimen modulus or a value in MPa")
    return out


@tool("stress_erosion_unloading", chapters="8", book_ref="fig:erosion-unloading",
      summary="Stress ratio after erosion of overburden from laterally restrained elastic ground",
      params={"depth_m": {"type": "number", "exclusiveMinimum": 0,
                          "description": "PRESENT depth z below the eroded surface (m), not the depth before erosion"},
              "eroded_m": {"type": "number", "minimum": 0, "description": "thickness of overburden removed (m)"},
              "nu": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5,
                     "description": "Poisson's ratio (-)"},
              "k0": {"type": "number", "minimum": 0, "default": 1.0,
                     "description": "stress ratio before erosion (-); the book prints only k0 = 1 (isotropic)"},
              "gamma_kn_m3": GAMMA_OPT},
      returns={"k": "stress ratio after erosion (-)", "k_confined": "nu/(1 - nu) (-)",
               "sigma_v_mpa": "gamma z after erosion (MPa), if gamma given",
               "sigma_h_mpa": "k sigma_v, the AVERAGE horizontal stress after erosion (MPa), if gamma given"})
def stress_erosion_unloading(depth_m, eroded_m, nu, k0=1.0, gamma_kn_m3=None):
    """Erosional unloading (Chapter 8, Figure fig:erosion-unloading). Removing a thickness dz lowers sigma_v by
    gamma dz and sigma_h by only nu/(1 - nu) of that; the book prints k = 1 + (1 - nu/(1 - nu)) dz/z for k0 = 1, z the
    PRESENT depth. For another k0 the tool uses k0 + (k0 - nu/(1 - nu)) dz/z, derived from the same statement (not
    printed). Near the surface k reaches several times unity. Laterally restrained, linear elastic unloading."""
    kc = _k_confined(nu)
    k = k0 + (k0 - kc) * eroded_m / depth_m
    if k < 0:
        raise ToolError(f"k = {k:.2f} < 0: the unloading would put the ground in horizontal tension, outside the "
                        "elastic unloading model (the ground would fracture)")
    out = {"k": k, "k_confined": kc, "notes": []}
    if k0 != 1.0:
        out["notes"].append(f"k0 = {k0:g}: the general form is derived from the caption's statement; the book prints "
                            "only the k0 = 1 case")
    if gamma_kn_m3 is not None:
        sv = rock.insitu_stresses(depth_m, k, gamma_kn_m3)
        out.update(sigma_v_mpa=sv.sigma_v, sigma_h_mpa=sv.sigma_h)
    if k > 3:
        out["notes"].append("k well above unity: the ground behaves as though considerably deeper; spalling possible")
    return out


@tool("hydrofrac_interpret", chapters="8", book_ref="fig:hydrofrac-record",
      summary="Hydraulic fracturing test: sigma_h from shut-in, sigma_H from reopening or from breakdown",
      params={"ps_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "shut-in pressure P_s (MPa)"},
              "pore_pressure_mpa": {"type": "number", "minimum": 0, "description": "pore pressure p_0 (MPa)"},
              "pr_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "reopening pressure P_r on a later cycle (MPa)"},
              "pb_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "breakdown pressure P_b on the first cycle (MPa)"},
              "tensile_strength_mpa": {"type": "number", "minimum": 0, "default": None,
                                       "description": "tensile strength T of the rock (MPa); needed with P_b"},
              "principal_stress_vertical": {"type": "boolean", "default": True,
                                            "description": "true if one principal stress is vertical (the hole is "
                                                           "vertical and parallel to it)"}},
      returns={"shmin_mpa": "minimum horizontal stress sigma_h = P_s (MPa)",
               "shmax_mpa": "maximum horizontal stress sigma_H (MPa), from reopening where given",
               "shmax_reopening_mpa": "sigma_H = 3 P_s - P_r - p_0 (MPa)",
               "shmax_breakdown_mpa": "sigma_H = 3 P_s - P_b + T - p_0 (MPa)",
               "basis": "which pressure sigma_H was taken from"})
def hydrofrac_interpret(ps_mpa, pore_pressure_mpa, pr_mpa=None, pb_mpa=None, tensile_strength_mpa=None,
                        principal_stress_vertical=True):
    """Interpretation of a hydraulic fracturing record (Chapter 8, Figure fig:hydrofrac-record). The shut-in
    pressure equals the stress normal to the vertical fracture, sigma_h = P_s (the most reliable result). sigma_H from
    the breakdown pressure, P_b = 3 sigma_h - sigma_H + T - p_0 (needs the tensile strength T and pore pressure p_0),
    or from the reopening pressure, P_r = P_b - T = 3 sigma_h - sigma_H - p_0 (no T). Pressures in MPa. The method
    assumes one principal stress is vertical; the tool refuses otherwise."""
    if not principal_stress_vertical:
        raise ToolError("the hydraulic fracturing interpretation assumes one principal stress is vertical (a vertical "
                        "fracture whose normal stress is sigma_h); with inclined principal stresses the shut-in "
                        "pressure is not sigma_h. Use overcoring or hydraulic tests on pre-existing fractures")
    if pr_mpa is None and pb_mpa is None:
        raise ToolError("sigma_H needs the reopening pressure P_r, or the breakdown pressure P_b with the tensile "
                        "strength T")
    if pr_mpa is None and tensile_strength_mpa is None:
        raise ToolError("sigma_H from the breakdown pressure needs the tensile strength T of the rock, which is not "
                        "given; give T, or the reopening pressure P_r")
    if pr_mpa is not None and pb_mpa is not None and pr_mpa > pb_mpa:
        raise ToolError(f"reopening pressure {pr_mpa:g} MPa exceeds the breakdown pressure {pb_mpa:g} MPa: the "
                        "picks are inconsistent")
    shmin = ps_mpa
    out = {"shmin_mpa": shmin, "notes": []}
    if pr_mpa is not None:
        out["shmax_reopening_mpa"] = 3 * ps_mpa - pr_mpa - pore_pressure_mpa
    if pb_mpa is not None and tensile_strength_mpa is not None:
        out["shmax_breakdown_mpa"] = 3 * ps_mpa - pb_mpa + tensile_strength_mpa - pore_pressure_mpa
    if "shmax_reopening_mpa" in out:
        out.update(shmax_mpa=out["shmax_reopening_mpa"], basis="reopening")
    else:
        out.update(shmax_mpa=out["shmax_breakdown_mpa"], basis="breakdown")
    if out["shmax_mpa"] < shmin:
        raise ToolError(f"inferred sigma_H = {out['shmax_mpa']:.2f} MPa is below sigma_h = {shmin:g} MPa: the "
                        "pressures are inconsistent with a vertical fracture opened against sigma_h")
    if "shmax_reopening_mpa" in out and "shmax_breakdown_mpa" in out:
        d = out["shmax_breakdown_mpa"] - out["shmax_reopening_mpa"]
        out["notes"].append(f"breakdown and reopening estimates differ by {d:.2f} MPa (T implied by P_b - P_r = "
                            f"{pb_mpa - pr_mpa:.2f} MPa)")
    if ps_mpa <= pore_pressure_mpa:
        out["notes"].append("shut-in pressure at or below the pore pressure: check the record")
    out["notes"].append("sigma_H is sensitive to the reopening pick and to T; sigma_h is the reliable quantity")
    return out


def _check_horizontal(shmax, shmin):
    if shmax < shmin:
        raise ToolError(f"sigma_H = {shmax:g} MPa is less than sigma_h = {shmin:g} MPa: the maximum and minimum "
                        "horizontal stresses are swapped")


FLUID = {"type": "number", "minimum": 0, "default": 0,
         "description": "fluid (mud) pressure in the hole (MPa); the book's relation is for an empty hole, so only 0 "
                        "is accepted"}
VERTICAL = {"type": "boolean", "default": True,
            "description": "true if the hole is vertical and one principal stress is vertical"}


def _check_breakout_setting(fluid_pressure_mpa, principal_stress_vertical):
    if fluid_pressure_mpa > 0:
        raise ToolError(f"fluid pressure {fluid_pressure_mpa:g} MPa in the hole: the book's Kirsch breakout relation "
                        "(fig:borehole-breakout) is for no fluid pressure, and it prints no form with mud pressure")
    if not principal_stress_vertical:
        raise ToolError("the breakout relation assumes a vertical hole parallel to a vertical principal stress; an "
                        "inclined hole or inclined principal stresses need the full three-dimensional wall stress")


@tool("breakout_width", chapters="8", book_ref="fig:borehole-breakout",
      summary="Borehole breakout width from the Kirsch wall stress and a wall strength C0 (vertical hole, no fluid "
              "pressure)",
      params={"shmax_mpa": {"type": "number", "exclusiveMinimum": 0,
                            "description": "maximum horizontal stress sigma_H (MPa)"},
              "shmin_mpa": {"type": "number", "exclusiveMinimum": 0,
                            "description": "minimum horizontal stress sigma_h (MPa), not the average k sigma_v"},
              "c0_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "wall strength C_0 (MPa)"},
              "fluid_pressure_mpa": FLUID, "principal_stress_vertical": VERTICAL},
      returns={"width_deg": "breakout width centred on the sigma_h azimuth (deg); 0 if none",
               "breakout": "true if the wall stress exceeds C_0 somewhere",
               "sigma_theta_max_mpa": "wall stress at the sigma_h azimuth, 3 sigma_H - sigma_h (MPa)",
               "sigma_theta_min_mpa": "wall stress at the sigma_H azimuth, 3 sigma_h - sigma_H (MPa)"})
def breakout_width(shmax_mpa, shmin_mpa, c0_mpa, fluid_pressure_mpa=0, principal_stress_vertical=True):
    """Kirsch stress at the wall of a vertical borehole with no fluid pressure (Chapter 8, Figure
    fig:borehole-breakout): sigma_theta = sigma_H + sigma_h - 2 (sigma_H - sigma_h) cos 2 theta, theta from the sigma_H
    azimuth. The wall spalls where sigma_theta > C_0, centred on the sigma_h azimuth; the width is
    180 - acos((sigma_H + sigma_h - C_0)/(2 (sigma_H - sigma_h))) degrees. Elastic; refuses if the wall fails all round,
    if the hole holds fluid pressure, or if the hole is not parallel to a vertical principal stress."""
    _check_breakout_setting(fluid_pressure_mpa, principal_stress_vertical)
    _check_horizontal(shmax_mpa, shmin_mpa)
    smax = 3 * shmax_mpa - shmin_mpa
    smin = 3 * shmin_mpa - shmax_mpa
    out = {"sigma_theta_max_mpa": smax, "sigma_theta_min_mpa": smin, "notes": ["no fluid pressure in the hole"]}
    if smin >= c0_mpa:
        raise ToolError(f"the wall stress exceeds C_0 = {c0_mpa:g} MPa all round the hole (minimum {smin:.1f} MPa): "
                        "the Kirsch breakout width is undefined")
    if smax <= c0_mpa:
        out.update(width_deg=0.0, breakout=False)
        out["notes"].append("wall stress below C_0 everywhere: no breakout")
    else:
        x = (shmax_mpa + shmin_mpa - c0_mpa) / (2 * (shmax_mpa - shmin_mpa))
        out.update(width_deg=180.0 - math.degrees(math.acos(x)), breakout=True)
    if smin < 0:
        out["notes"].append("tensile wall stress at the sigma_H azimuth: drilling-induced tensile fractures expected")
    return out


@tool("breakout_shmax_from_width", chapters="8", book_ref="sec:indirect-evidence",
      summary="Maximum horizontal stress sigma_H back-calculated from a breakout width, sigma_h and C0 (Kirsch; "
              "vertical hole, no fluid pressure)",
      params={"width_deg": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 180,
                            "description": "full breakout width (deg), not the half-width"},
              "shmin_mpa": {"type": "number", "exclusiveMinimum": 0,
                            "description": "minimum horizontal stress sigma_h (MPa), not the average k sigma_v"},
              "c0_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "wall strength C_0 (MPa)"},
              "fluid_pressure_mpa": FLUID, "principal_stress_vertical": VERTICAL},
      returns={"shmax_mpa": "maximum horizontal stress sigma_H (MPa)",
               "stress_difference_mpa": "sigma_H - sigma_h (MPa)"})
def breakout_shmax_from_width(width_deg, shmin_mpa, c0_mpa, fluid_pressure_mpa=0, principal_stress_vertical=True):
    """Inverse of the breakout relation (Chapter 8): at the breakout edge the Kirsch wall stress equals C_0, so
    sigma_H = (C_0 - sigma_h (1 - 2 cos w))/(1 + 2 cos w), w the full width. For a given strength a wider breakout means
    a larger sigma_H - sigma_h. Vertical hole, no fluid pressure, an assumed strength; widths of 120 deg or more have
    no Kirsch solution, and C_0 at or below 2 sigma_h admits no breakout."""
    _check_breakout_setting(fluid_pressure_mpa, principal_stress_vertical)
    c = math.cos(math.radians(width_deg))
    if 1 + 2 * c <= 1e-9:
        raise ToolError(f"a breakout {width_deg:g} deg wide has no Kirsch solution (needs a width below 120 deg)")
    shmax = (c0_mpa - shmin_mpa * (1 - 2 * c)) / (1 + 2 * c)
    if shmax <= shmin_mpa * (1 + 1e-9):
        raise ToolError(f"C_0 = {c0_mpa:g} MPa is at or below 2 sigma_h = {2 * shmin_mpa:g} MPa: the inferred sigma_H "
                        "does not exceed sigma_h, so the wall stress would be uniform or the strength and stress are "
                        "inconsistent with a breakout of this width")
    return {"shmax_mpa": shmax, "stress_difference_mpa": shmax - shmin_mpa,
            "notes": ["depends directly on the assumed strength C_0; no fluid pressure in the hole"]}


@tool("breakout_stress_azimuths", chapters="8", book_ref="sec:indirect-evidence",
      summary="Horizontal stress directions from the azimuth of borehole breakouts",
      params={"breakout_azimuth_deg": {"type": "number", "minimum": 0, "maximum": 360,
                                       "description": "azimuth of the breakout centre (deg clockwise from north)"}},
      returns={"shmin_azimuth_deg": "azimuth of sigma_h (deg, 0-180)",
               "shmax_azimuth_deg": "azimuth of sigma_H (deg, 0-180)",
               "tensile_fracture_azimuth_deg": "azimuth of drilling-induced tensile fractures (deg, 0-180)"})
def breakout_stress_azimuths(breakout_azimuth_deg):
    """Breakouts form in the direction of the minimum horizontal stress sigma_h, elongating the hole perpendicular to
    sigma_H; drilling-induced tensile fractures form at the sigma_H azimuth (Chapter 8). Vertical borehole parallel to
    a principal stress."""
    a = breakout_azimuth_deg % 180.0
    b = (a + 90.0) % 180.0
    return {"shmin_azimuth_deg": a, "shmax_azimuth_deg": b, "tensile_fracture_azimuth_deg": b,
            "notes": ["axial directions, given in 0-180 deg"]}


@tool("stress_kirsch_bracket", chapters=["8", "D"], book_ref="fig:stress-bracket-kirsch",
      summary="Kirsch crown and sidewall stress of a circular opening at both bounds of the stress ratio k",
      params={"depth_m": DEPTH, "gamma_kn_m3": GAMMA,
              "k_lower": {"type": "number", "minimum": 0, "default": None,
                          "description": "lower bound of k (-), k = horizontal stress normal to the tunnel axis / "
                                         "sigma_v; default: the Hoek-Brown envelope at this depth (average horizontal "
                                         "stress)"},
              "k_upper": {"type": "number", "minimum": 0, "default": None,
                          "description": "upper bound of k (-), k = horizontal stress normal to the tunnel axis / "
                                         "sigma_v; default: the Hoek-Brown envelope at this depth (average horizontal "
                                         "stress)"}},
      returns={"k_lower": "lower bound of k (-)", "k_upper": "upper bound of k (-)", "sigma_v_mpa": "gamma z (MPa)",
               "crown_lower_mpa": "(3 k_lower - 1) sigma_v (MPa)", "crown_upper_mpa": "(3 k_upper - 1) sigma_v (MPa)",
               "sidewall_lower_mpa": "(3 - k_lower) sigma_v (MPa)", "sidewall_upper_mpa": "(3 - k_upper) sigma_v (MPa)",
               "crown_stress_ratio": "crown_upper/crown_lower (-), if the crown stays in compression",
               "crown_tension_at_lower": "true if k_lower < 1/3 (crown in tension)",
               "governing_crown_compression": "bound giving the larger crown compressive stress (upper)",
               "governing_sidewall_compression": "bound giving the larger sidewall compressive stress (lower)"})
def stress_kirsch_bracket(depth_m, gamma_kn_m3, k_lower=None, k_upper=None):
    """Design under stress uncertainty (Chapter 8, Figure fig:stress-bracket-kirsch): the Kirsch boundary stress of a
    circular opening at the crown, (3k - 1) sigma_v, and the sidewall, (3 - k) sigma_v, at both bounds of k. k is the
    horizontal stress normal to the tunnel axis over sigma_v; the default bounds, the Hoek-Brown envelope, bound the
    average horizontal stress, so in an anisotropic field choose k for the tunnel orientation. The upper bound governs
    crown compression, spalling and crown support demand; the lower bound governs crown tension (k < 1/3) and the
    sidewall compressive stress. Elastic, circular opening, sigma_v = gamma z."""
    if (k_lower is None) != (k_upper is None):
        raise ToolError("give both k_lower and k_upper, or neither (then the Hoek-Brown envelope is used)")
    if k_lower is None:
        k_lower, k_upper = _k_envelope(depth_m)
        basis = "Hoek-Brown envelope"
    else:
        basis = "given"
    if k_lower > k_upper:
        raise ToolError(f"k_lower = {k_lower:g} exceeds k_upper = {k_upper:g}")
    sv = rock.insitu_stresses(depth_m, 1.0, gamma_kn_m3).sigma_v
    cl, cu = (3 * k_lower - 1) * sv, (3 * k_upper - 1) * sv
    wl, wu = (3 - k_lower) * sv, (3 - k_upper) * sv
    out = {"k_lower": k_lower, "k_upper": k_upper, "basis": basis, "sigma_v_mpa": sv,
           "crown_lower_mpa": cl, "crown_upper_mpa": cu,
           "sidewall_lower_mpa": wl, "sidewall_upper_mpa": wu,
           "crown_stress_ratio": cu / cl if cl > 0 else None, "crown_tension_at_lower": 3 * k_lower - 1 < 0,
           "governing_crown_compression": "upper" if cu >= cl else "lower",
           "governing_sidewall_compression": "lower" if wl >= wu else "upper",
           "notes": ["upper bound governs crown compression, spalling and crown support demand; lower bound governs "
                     "crown tension and the sidewall compressive stress (3 - k) sigma_v",
                     "k is the horizontal stress normal to the tunnel axis; the envelope bounds the average "
                     "horizontal stress"]}
    if cl <= 0:
        out["notes"].append("crown in tension at the lower bound (k < 1/3)")
    if k_upper > 3:
        out["notes"].append("sidewall in tension at the upper bound (k > 3)")
    return out
