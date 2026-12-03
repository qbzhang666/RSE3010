"""Chapter 17: numerical modelling.

The Gaussian greenfield trough wraps geo_platform.settlement (the companion application's code), so the tool, the
application and the book's teaching example (tab:teaching_example) share one implementation. The model set-up checks
(initial stress, domain extent, the Lame cavity verification, mesh convergence) and the quadratic surrogate are
reimplemented here from the chapter's equations and from the figure script f6.py (extent_mesh, surrogate). The
method, constitutive and groundwater screens encode the choices the chapter teaches and return the rule applied.
"""

from __future__ import annotations

import math

import numpy as np

from ... import settlement
from ..core import ToolError, tool

GAMMA_W = 9.81  # kN/m3

# Table tab:k_values (after Peck 1969 and Mair et al. 1996)
K_RANGES = {"soft_clay": (0.5, 0.7), "stiff_clay": (0.4, 0.5), "granular": (0.25, 0.45), "weak_rock": (0.25, 0.4)}
# Table tab:vl_values
VL_RANGES = {"closed_face_tbm_clay_or_sand": (0.5, 1.5), "open_face_tbm_rock": (0.5, 2.0),
             "sprayed_concrete_soft_ground": (1.0, 3.0)}

TROUGH = {
    "diameter_m": {"type": "number", "exclusiveMinimum": 0,
                   "description": "EXCAVATED (bored) diameter D (m): for a shield the bored diameter, not the internal "
                                  "diameter of the lining, and not the radius"},
    "z0_m": {"type": "number", "exclusiveMinimum": 0,
             "description": "depth from the ground surface to the tunnel AXIS z0 (m), not the cover above the crown"},
}
K_PARAM = {"type": "number", "exclusiveMinimum": 0, "maximum": 1.5,
           "description": "trough width parameter K (-), i = K z0 (Table tab:k_values: soft clay 0.5-0.7, stiff clay "
                          "0.4-0.5, granular 0.25-0.45, weak rock 0.25-0.4)"}
VL_PARAM = {"type": "number", "exclusiveMinimum": 0, "maximum": 20,
            "description": "volume loss V_L in PER CENT of the excavated area (1 for 1 per cent, not 0.01)"}


def _check_cover(diameter_m: float, z0_m: float) -> float:
    cover = z0_m - diameter_m / 2
    if cover <= 0:
        raise ToolError(f"axis depth z0 = {z0_m:g} m is not below the crown of a {diameter_m:g} m tunnel (cover "
                        f"{cover:g} m): the tunnel is not buried and the Gaussian trough does not apply")
    return cover


def _shallow_notes(diameter_m: float, z0_m: float) -> list[str]:
    if z0_m < 1.5 * diameter_m:
        return [f"z0 = {z0_m:g} m < 1.5D = {1.5 * diameter_m:g} m (cover below one diameter): the Gaussian is "
                "indicative only; the real trough is narrower and the peak is underestimated. State the limitation"]
    return []


@tool("trough_gaussian_greenfield", chapters=["17", "26"], book_ref="sec:gaussian-trough",
      summary="Gaussian greenfield surface trough: i = K z0, S_max from volume loss, settlement and horizontal strain",
      params={**TROUGH, "k": K_PARAM, "vl_pct": VL_PARAM,
              "y_m": {"type": "number", "default": None,
                      "description": "optional transverse offset from the centreline (m) at which to report S, S_h "
                                     "and the strain"}},
      returns={"i_m": "trough width, centreline to inflection point (m)", "vs_m2": "trough volume per metre (m2/m)",
               "s_max_mm": "settlement over the axis (mm)", "cover_m": "cover above the crown (m)",
               "eps_h_centre_microstrain": "horizontal strain over the axis, tension + (microstrain)",
               "eps_h_max_tension_microstrain": "largest tensile horizontal strain (microstrain)",
               "y_max_tension_m": "offset of the largest tensile strain, sqrt(3) i (m)",
               "s_y_mm": "settlement at y (mm)", "sh_y_mm": "horizontal displacement at y, towards the axis (mm)",
               "eps_h_y_microstrain": "horizontal strain at y, tension + (microstrain)"})
def trough_gaussian_greenfield(diameter_m, z0_m, k, vl_pct, y_m=None):
    """Transverse greenfield surface trough above a single tunnel (Chapter 17, Peck 1969): S_y = S_max exp(-y^2/2i^2),
    i = K z0, V_s = (V_L/100) pi D^2/4, S_max = V_s/(i sqrt(2 pi)). The percentage enters only V_s. Horizontal
    movement with vectors towards the axis (Chapter 26, sec:movement-field): S_h = (y/z0) S_y, strain
    eps_h = (S_y/z0)(y^2/i^2 - 1), tension positive. Units: m in, mm and microstrain out. Empirical from tunnels with cover of at least one diameter:
    indicative only where z0 < 1.5D; refused where the tunnel is not buried."""
    cover = _check_cover(diameter_m, z0_m)
    b = settlement.Bore(0.0, z0_m, diameter_m, vl_pct, k)
    smax = b.smax_mm
    notes = _shallow_notes(diameter_m, z0_m)
    if vl_pct < 0.1:
        notes.append(f"V_L = {vl_pct:g} per cent is very small; a volume loss entered as a fraction (0.01 for 1 per "
                     "cent) gives a settlement 100 times too small")
    if not 0.25 <= k <= 0.7:
        notes.append(f"K = {k:g} lies outside the customary range 0.25-0.7 of Table tab:k_values")
    out = {"i_m": b.i, "vs_m2": b.vs, "s_max_mm": smax, "cover_m": cover,
           "eps_h_centre_microstrain": -smax / z0_m * 1000.0,
           "eps_h_max_tension_microstrain": 2 * math.exp(-1.5) * smax / z0_m * 1000.0,
           "y_max_tension_m": math.sqrt(3) * b.i, "notes": notes}
    if y_m is not None:
        s_y = float(settlement.transverse([b], [y_m])[0])
        _, eps = settlement.horizontal([b], [y_m])
        out.update(s_y_mm=s_y, sh_y_mm=abs(y_m) * s_y / z0_m, eps_h_y_microstrain=float(eps[0]))
    return out


@tool("trough_parameter_ranges", chapters="17", book_ref="tab:k_values",
      summary="Customary ranges of the trough width parameter K by ground and of volume loss by excavation method",
      params={"ground": {"type": "string", "enum": list(K_RANGES), "default": None,
                         "description": "ground type of Table tab:k_values"},
              "excavation_method": {"type": "string", "enum": list(VL_RANGES), "default": None,
                                    "description": "excavation method of Table tab:vl_values"}},
      returns={"k_min": "lower K (-)", "k_max": "upper K (-)", "vl_min_pct": "lower V_L (%)",
               "vl_max_pct": "upper V_L (%)"})
def trough_parameter_ranges(ground=None, excavation_method=None):
    """Look up Table tab:k_values (K by ground: soft clay 0.5-0.7, stiff clay 0.4-0.5, granular soil 0.25-0.45,
    weak rock 0.25-0.4) and Table tab:vl_values (V_L by method: closed-face TBM in clay or sand 0.5-1.5 per cent,
    open-face TBM in rock 0.5-2.0, sprayed concrete lining in soft ground 1.0-3.0). Where the ground is intermediate
    both bounds should be carried forward (use trough_greenfield_bounds)."""
    if ground is None and excavation_method is None:
        raise ToolError("give a ground type, an excavation method, or both")
    out = {"notes": []}
    if ground is not None:
        out.update(k_min=K_RANGES[ground][0], k_max=K_RANGES[ground][1])
    if excavation_method is not None:
        out.update(vl_min_pct=VL_RANGES[excavation_method][0], vl_max_pct=VL_RANGES[excavation_method][1])
        if excavation_method != "sprayed_concrete_soft_ground":
            out["notes"].append("in shielded tunnelling a volume loss target covers all five sources (face, over-cut, "
                                "tail void, lining deflection, consolidation)")
    return out


@tool("trough_greenfield_bounds", chapters="17", book_ref="tab:teaching_example",
      summary="Bounding Gaussian troughs for a range of K and of volume loss: narrowest-deepest and widest-shallowest",
      params={**TROUGH,
              "k_min": {**K_PARAM, "description": "lower bound of K (-)"},
              "k_max": {**K_PARAM, "description": "upper bound of K (-)"},
              "vl_min_pct": {**VL_PARAM, "description": "lower bound of V_L in PER CENT"},
              "vl_max_pct": {**VL_PARAM, "description": "upper bound of V_L in PER CENT"}},
      returns={"i_min_m": "trough width at k_min (m)", "i_max_m": "trough width at k_max (m)",
               "s_max_low_mm": "smallest S_max: k_max with vl_min (mm)",
               "s_max_high_mm": "largest S_max: k_min with vl_max (mm)"})
def trough_greenfield_bounds(diameter_m, z0_m, k_min, k_max, vl_min_pct, vl_max_pct):
    """Carry both ground bounds forward (Chapter 17, tab:teaching_example): S_max is inversely proportional to K
    and proportional to V_L, so the largest peak comes from the smallest K with the largest V_L, and the widest,
    shallowest trough from the largest K with the smallest V_L. Same equations and validity as
    trough_gaussian_greenfield."""
    if k_min > k_max or vl_min_pct > vl_max_pct:
        raise ToolError("a lower bound exceeds its upper bound")
    _check_cover(diameter_m, z0_m)
    lo = settlement.Bore(0.0, z0_m, diameter_m, vl_min_pct, k_max)
    hi = settlement.Bore(0.0, z0_m, diameter_m, vl_max_pct, k_min)
    return {"i_min_m": hi.i, "i_max_m": lo.i, "s_max_low_mm": lo.smax_mm, "s_max_high_mm": hi.smax_mm,
            "ratio_high_to_low": hi.smax_mm / lo.smax_mm, "notes": _shallow_notes(diameter_m, z0_m)}


@tool("numerical_initial_stress", chapters="17", book_ref="sec:worked-examples",
      summary="Hand check of the initial stress of a layered model: sigma_v and in-plane and out-of-plane sigma_h",
      params={"layer_thickness_m": {"type": "array", "minItems": 1, "maxItems": 20,
                                    "items": {"type": "number", "exclusiveMinimum": 0},
                                    "description": "thickness of each layer from the surface down (m); the last "
                                                   "layer extends below the point"},
              "layer_gamma_kn_m3": {"type": "array", "minItems": 1, "maxItems": 20,
                                    "items": {"type": "number", "exclusiveMinimum": 0, "maximum": 35},
                                    "description": "UNIT WEIGHT of each layer (kN/m3), not the density in kg/m3"},
              "z_m": {"type": "number", "exclusiveMinimum": 0, "description": "depth of the point (m), e.g. the axis"},
              "k_in_plane": {"type": "number", "exclusiveMinimum": 0,
                             "description": "horizontal/vertical stress ratio in the plane of the section (-)"},
              "k_out_of_plane": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                 "description": "ratio along the tunnel axis (-); default = k_in_plane"},
              "water_table_m": {"type": "number", "minimum": 0, "default": None,
                                "description": "depth of the water table (m); omit for a dry profile"}},
      returns={"sigma_v_kpa": "total vertical stress (kPa)", "pore_pressure_kpa": "pore pressure (kPa)",
               "sigma_v_eff_kpa": "effective vertical stress (kPa)",
               "sigma_h_in_plane_kpa": "total horizontal stress in the section plane (kPa)",
               "sigma_h_out_of_plane_kpa": "total horizontal stress along the axis (kPa)"})
def numerical_initial_stress(layer_thickness_m, layer_gamma_kn_m3, z_m, k_in_plane, k_out_of_plane=None,
                             water_table_m=None):
    """Initial stress at a point of a layered plane-strain model (Chapter 17 worked example): sigma_v = sum of
    gamma_j t_j down to z. Dry profile: sigma_h = K sigma_v. With a water table the ratio applies to the effective
    stress and the pore pressure (gamma_w = 9.81 kN/m3, hydrostatic) is added afterwards. A plane-strain model needs
    both the in-plane and the out-of-plane ratio. Units: m, kN/m3, kPa."""
    if len(layer_thickness_m) != len(layer_gamma_kn_m3):
        raise ToolError("layer_thickness_m and layer_gamma_kn_m3 must have the same number of layers")
    sv, top, parts = 0.0, 0.0, []
    for j, (t, g) in enumerate(zip(layer_thickness_m, layer_gamma_kn_m3)):
        last = j == len(layer_thickness_m) - 1
        bottom = math.inf if last else top + t
        dz = max(0.0, min(z_m, bottom) - top)
        parts.append(g * dz)
        sv += g * dz
        top = bottom
        if z_m <= top:
            break
    u = GAMMA_W * max(0.0, z_m - water_table_m) if water_table_m is not None else 0.0
    sve = sv - u
    if sve < 0:
        raise ToolError("pore pressure exceeds the total vertical stress: check the unit weights and water table")
    kout = k_in_plane if k_out_of_plane is None else k_out_of_plane
    notes = [] if water_table_m is not None else ["dry profile: total and effective stresses coincide"]
    if k_out_of_plane is None:
        notes.append("single isotropic ratio adopted: state it, and check its effect with a separate run")
    return {"sigma_v_kpa": sv, "layer_contributions_kpa": parts, "pore_pressure_kpa": u, "sigma_v_eff_kpa": sve,
            "sigma_h_in_plane_kpa": k_in_plane * sve + u, "sigma_h_out_of_plane_kpa": kout * sve + u,
            "notes": notes}


@tool("model_extent_domain_check", chapters="17", book_ref="sec:model-extent-mesh",
      summary="Minimum extent of a continuum tunnel model (5D sides and base, 3D in 3-D) and the recommended mesh sizes",
      params={**TROUGH,
              "analysis": {"type": "string", "enum": ["2d", "3d"], "default": "2d",
                           "description": "2d plane strain (sides and base at least 5D) or 3d (3D to 5D)"},
              "lateral_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                            "description": "distance from the tunnel CENTRELINE to each side boundary (m), not the "
                                           "full model width"},
              "base_below_invert_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                      "description": "distance of the base BELOW THE INVERT (m), not the model depth "
                                                     "from the surface"},
              "k": {**K_PARAM, "default": None,
                    "description": "optional trough width parameter K (-), i = K z0: with lateral_m, warns when the "
                                   "side boundary lies within 3i of the centreline and so inside the trough"}},
      returns={"min_lateral_m": "minimum distance centreline to side (m)",
               "min_base_below_invert_m": "minimum base distance below the invert (m)",
               "min_model_depth_m": "minimum model depth below the surface (m)",
               "lateral_ok": "side boundary far enough", "base_ok": "base far enough",
               "adequate": "both boundaries far enough (null if neither given)",
               "near_zone_radius_m": "radius from the axis of the fine-mesh zone, within 2D of the excavation (m)"})
def model_extent_domain_check(diameter_m, z0_m, analysis="2d", lateral_m=None, base_below_invert_m=None, k=None):
    """Domain extent of a continuum tunnel model (Chapter 17): side boundaries at least 5D from the centreline and
    the base at least 5D below the invert in plane strain; 3D to 5D in three dimensions, where moving the boundary
    outward and repeating is obligatory. Mesh: 0.3-0.5 m elements within 2D of the excavation, 1-2 m in the
    intermediate zone, 3-5 m in the far field. Lengths in m. Returns the check and its margin, not a verdict on the
    model as a whole: a shallow tunnel needs a wider domain than the rule, since a side boundary inside the
    settlement trough truncates it (give K to check the side against 3i; the 3i limit is derived, not printed)."""
    cover = _check_cover(diameter_m, z0_m)
    n = 5.0 if analysis == "2d" else 3.0
    out = {"min_lateral_m": n * diameter_m, "min_base_below_invert_m": n * diameter_m,
           "min_model_depth_m": z0_m + diameter_m / 2 + n * diameter_m,
           "near_zone_radius_m": diameter_m / 2 + 2 * diameter_m,
           "element_size_near_m": [0.3, 0.5], "element_size_intermediate_m": [1.0, 2.0],
           "element_size_far_m": [3.0, 5.0], "lateral_ok": None, "base_ok": None, "adequate": None,
           "notes": ["test the extent by moving the boundary outward and repeating: a material change shows it was "
                     "too close", "show mesh adequacy by two densities differing by less than about 5 per cent"]}
    if lateral_m is not None:
        out.update(lateral_ok=lateral_m >= n * diameter_m - 1e-9, lateral_over_d=lateral_m / diameter_m)
    if base_below_invert_m is not None:
        out.update(base_ok=base_below_invert_m >= n * diameter_m - 1e-9,
                   base_over_d=base_below_invert_m / diameter_m)
    checks = [v for v in (out["lateral_ok"], out["base_ok"]) if v is not None]
    if checks:
        out["adequate"] = all(checks)
    if analysis == "3d":
        out["notes"].append("3-D extent of 3D relaxes the 2-D 5D minimum for cost: the boundary test is obligatory")
    if cover < diameter_m:
        out["notes"].append(f"cover {cover:g} m < D: the hardest case; the plastic zone may reach the surface and the "
                            "solution may not converge; the settlement trough is wide relative to the depth, so "
                            "widen the domain beyond the rule")
    if k is not None and lateral_m is not None and lateral_m < 3 * k * z0_m:
        out["notes"].append(f"side boundary {lateral_m:g} m from the centreline lies within 3i = {3 * k * z0_m:g} m: "
                            "it falls inside the settlement trough and truncates it; widen the domain (the 3i limit "
                            "is a derived guide, the book sets no number)")
    return out


def _lame_ratio(r_over_a: float, nu: float) -> float:
    """u(a) with u(R) = 0 over u(a) in an infinite medium, plane strain (from f6._lame in closed form)."""
    x = 1.0 / r_over_a ** 2
    return (1 - x) / (1 + x / (1 - 2 * nu))


@tool("model_extent_lame_check", chapters="17", book_ref="fig:extent-mesh",
      summary="Closed-form check of a model boundary: wall displacement lost to a fixed boundary at radius R (Lame)",
      params={"a_m": {"type": "number", "exclusiveMinimum": 0, "description": "opening RADIUS a (m), not the diameter"},
              "boundary_r_m": {"type": "number", "exclusiveMinimum": 0,
                               "description": "radius R of the fixed outer boundary from the opening centre (m)"},
              "nu": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "description": "Poisson's ratio (-)"},
              "p_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                        "description": "hydrostatic stress released at the wall (MPa), for absolute displacements"},
              "e_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                        "description": "Young's modulus (MPa), for absolute displacements"},
              "fe_u_wall_mm": {"type": "number", "default": None,
                               "description": "wall displacement a finite element model returned for the same case "
                                              "(mm), to compare with the closed form"},
              "target_error_pct": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 100, "default": 5.0,
                                   "description": "acceptable displacement error (%) for the required boundary"}},
      returns={"r_over_d": "boundary radius over the diameter R/D (-)",
               "boundary_error_pct": "wall displacement lost to the boundary, 1 - u_R/u_inf (%)",
               "r_over_d_for_target": "R/D at which the error equals target_error_pct (-)",
               "u_wall_bounded_mm": "closed-form wall displacement with the boundary (mm)",
               "u_wall_infinite_mm": "closed-form wall displacement in an infinite medium, p a (1+nu)/E (mm)",
               "fe_discrepancy_pct": "(FE - closed form with the same boundary)/closed form (%)"})
def model_extent_lame_check(a_m, boundary_r_m, nu, p_mpa=None, e_mpa=None, fe_u_wall_mm=None, target_error_pct=5.0):
    """Verification of model extent against the closed form (Chapter 17, fig:extent-mesh): a circular opening
    unloaded in a hydrostatic field, plane strain, with the outer boundary fixed at radius R (Lame). The wall
    displacement relative to the infinite medium, u_R/u_inf = (1 - (a/R)^2)/(1 + (a/R)^2/(1 - 2 nu)), is derived
    from the Lame thick-ring solution (not printed; it reproduces the caption's 3 and 10 per cent at R = 5D); the
    error grows as nu approaches 0.5. u_inf = p a (1 + nu)/E is the closed form of the appendix of closed-form
    solutions. Give p and E for absolute values, and an FE wall displacement to check a model."""
    if boundary_r_m <= a_m:
        raise ToolError(f"the boundary radius {boundary_r_m:g} m must lie outside the opening radius {a_m:g} m")
    ratio = _lame_ratio(boundary_r_m / a_m, nu)
    e = target_error_pct / 100
    x = e / (1 + (1 - e) / (1 - 2 * nu))
    out = {"r_over_d": boundary_r_m / (2 * a_m), "u_ratio": ratio, "boundary_error_pct": (1 - ratio) * 100,
           "r_over_d_for_target": 1 / math.sqrt(x) / 2, "notes": []}
    if (p_mpa is None) != (e_mpa is None):
        raise ToolError("absolute displacements need both p_mpa and e_mpa")
    if p_mpa is not None:
        u_inf = p_mpa * a_m * (1 + nu) / e_mpa * 1000.0
        out.update(u_wall_infinite_mm=u_inf, u_wall_bounded_mm=u_inf * ratio)
        if fe_u_wall_mm is not None:
            out["fe_discrepancy_pct"] = (fe_u_wall_mm - u_inf * ratio) / (u_inf * ratio) * 100
    elif fe_u_wall_mm is not None:
        raise ToolError("comparing an FE result needs p_mpa and e_mpa")
    if out["boundary_error_pct"] > target_error_pct:
        out["notes"].append(f"boundary too close: {out['boundary_error_pct']:.1f} per cent of the wall displacement "
                            "is suppressed; the result looks more favourable than it is")
    return out


@tool("numerical_mesh_convergence_check", chapters="17", book_ref="sec:model-extent-mesh",
      summary="Mesh adequacy: change of the quantity of interest between two mesh densities against the 5 per cent rule",
      params={"q_coarse": {"type": "number", "description": "quantity of interest from the coarser mesh (any unit)"},
              "q_fine": {"type": "number", "description": "same quantity from the finer mesh (same unit)"},
              "limit_pct": {"type": "number", "exclusiveMinimum": 0, "default": 5.0,
                            "description": "acceptable change (%); the book's rule is about 5"}},
      returns={"change_pct": "|q_fine - q_coarse| / |q_fine| (%)", "adequate": "change below the limit"})
def numerical_mesh_convergence_check(q_coarse, q_fine, limit_pct=5.0):
    """Mesh adequacy (Chapter 17): run the model at two densities and confirm that the quantity of interest changes
    by less than about five per cent. Without this, mesh dependence cannot be told from ground behaviour. Stresses
    read in the first element converge more slowly than displacements (fig:extent-mesh)."""
    if q_fine == 0:
        raise ToolError("the fine-mesh value is zero; the relative change is undefined: compare another quantity")
    ch = abs(q_fine - q_coarse) / abs(q_fine) * 100
    return {"change_pct": ch, "adequate": ch < limit_pct,
            "notes": [] if ch < limit_pct else ["refine further and repeat; the result is mesh dependent"]}


@tool("numerical_surrogate_quadratic", chapters="17", book_ref="sec:constructing-surrogate",
      summary="Quadratic response surface of one input fitted to parent-model runs, with held-out error; no extrapolation",
      params={"x_train": {"type": "array", "minItems": 3, "maxItems": 60, "items": {"type": "number"},
                          "description": "input values of the parent runs used for the fit"},
              "y_train": {"type": "array", "minItems": 3, "maxItems": 60, "items": {"type": "number"},
                          "description": "parent-model outputs at x_train"},
              "x_query": {"type": "number", "description": "input at which to evaluate the surrogate"},
              "x_holdout": {"type": "array", "maxItems": 60, "items": {"type": "number"}, "default": None,
                            "description": "inputs of runs held back from the fit"},
              "y_holdout": {"type": "array", "maxItems": 60, "items": {"type": "number"}, "default": None,
                            "description": "parent outputs at x_holdout"}},
      returns={"y_pred": "surrogate prediction at x_query (unit of y)",
               "coefficients": "c2, c1, c0 of y = c2 x^2 + c1 x + c0", "train_rmse": "fit residual (unit of y)",
               "holdout_max_error_pct": "largest held-out error (%)"})
def numerical_surrogate_quadratic(x_train, y_train, x_query, x_holdout=None, y_holdout=None):
    """Quadratic response surface (Chapter 17): a cheap fit to a designed set of parent runs, adequate where the
    response is smooth and monotonic. Valid only inside the sampled range: evaluation outside it is refused, since a
    polynomial extrapolates silently (fig:surrogate); refit instead. Report held-out error, not the fit on the
    training runs; the surrogate still carries the parent model's own error against the ground in full."""
    if len(x_train) != len(y_train):
        raise ToolError("x_train and y_train differ in length")
    if len(set(x_train)) < 3:
        raise ToolError("a quadratic needs at least three distinct inputs")
    lo, hi = min(x_train), max(x_train)
    tol = 1e-9 * max(1.0, abs(hi - lo))
    if not lo - tol <= x_query <= hi + tol:
        raise ToolError(f"x_query = {x_query:g} lies outside the sampled range [{lo:g}, {hi:g}]: a surrogate is "
                        "valid only where it was sampled; extend the parent runs and refit rather than extrapolate")
    c = np.polyfit(np.asarray(x_train, float), np.asarray(y_train, float), 2)
    res = np.polyval(c, x_train) - np.asarray(y_train, float)
    out = {"y_pred": float(np.polyval(c, x_query)), "coefficients": [float(v) for v in c],
           "train_rmse": float(np.sqrt(np.mean(res ** 2))), "n_runs": len(x_train),
           "x_range": [lo, hi], "notes": ["the surrogate reproduces the parent model, not the ground"]}
    if (x_holdout is None) != (y_holdout is None) or (x_holdout is not None and len(x_holdout) != len(y_holdout)):
        raise ToolError("x_holdout and y_holdout must be given together and match in length")
    if x_holdout:
        if any(not lo - tol <= v <= hi + tol for v in x_holdout):
            raise ToolError("a held-out run lies outside the sampled range; hold back runs from inside it")
        pred = np.polyval(c, x_holdout)
        err = np.abs(pred - np.asarray(y_holdout, float)) / np.maximum(np.abs(y_holdout), 1e-12) * 100
        out["holdout_max_error_pct"] = float(err.max())
    else:
        out["notes"].append("no held-out runs: the fit quality on the training runs shows only that fitting worked")
    return out


_GEOMETRY_3D = ("junction", "cross_passage", "portal_sloping_cover", "cavern_stages", "close_twin_tunnels",
                "fault_crossing", "ground_change_within_one_diameter")


@tool("numerical_method_screen", chapters="17", book_ref="sec:beyond-continuum",
      summary="Screen the numerical method: continuum, boundary element, distinct element or combined FDEM; 2-D or 3-D",
      params={"geometry": {"type": "string", "enum": ["running_tunnel_uniform", *_GEOMETRY_3D],
                           "description": "geometry and sequence along the axis: running_tunnel_uniform if "
                                          "longitudinally uniform"},
              "blocks": {"type": "string", "enum": ["none", "few_governing", "hundreds"], "default": "none",
                         "description": "blocks the excavation intersects: none (massive or soil), few_governing "
                                        "(a modest number whose geometry governs), hundreds (behaves as a weak "
                                        "continuum)"},
              "yielding": {"type": "boolean", "default": True, "description": "material yielding expected"},
              "staged": {"type": "boolean", "default": True, "description": "staged construction to be represented"},
              "layered": {"type": "boolean", "default": False, "description": "layered or heterogeneous profile"},
              "fracturing": {"type": "boolean", "default": False,
                             "description": "the question is fracture of intact rock: spalling, blast damage, "
                                            "fragmentation"},
              "transient_pore_pressure": {"type": "boolean", "default": False,
                                          "description": "pore pressure and deformation interact in time"}},
      returns={"family": "continuum | boundary_element | distinct_element | combined_finite_discrete",
               "dimension": "2d | 3d", "coupling": "none | hydro_mechanical"})
def numerical_method_screen(geometry, blocks="none", yielding=True, staged=True, layered=False, fracturing=False,
                            transient_pore_pressure=False):
    """Method choice as Chapter 17 teaches it. Fracture of intact rock: combined finite-discrete (research grade).
    A few blocks whose geometry governs: distinct element, after a block-theory removability screen; hundreds of
    blocks: equivalent continuum. Elastic, homogeneous, unstaged: boundary element suffices. Otherwise continuum
    (finite element or finite difference). 3-D where there is no longitudinal uniformity (junctions, portals, staged
    caverns, close twins, fault crossings), else 2-D with a relaxation factor. Interacting pore pressure: coupled."""
    notes = []
    if fracturing:
        family = "combined_finite_discrete"
        notes.append("combined finite-discrete methods are research grade: expensive, and need fracture energies")
    elif blocks == "few_governing":
        family = "distinct_element"
        notes.append("run the block-theory removability screen (Chapter 9) first; joint stiffness is rarely "
                     "measured and governs the result")
    elif not (yielding or staged or layered):
        family = "boundary_element"
        notes.append("elastic homogeneous ground: the far field is exact without an artificial boundary")
    else:
        family = "continuum"
        if blocks == "hundreds":
            notes.append("hundreds of blocks: explicit joints only refine the answer; use an equivalent continuum")
    dimension = "2d" if geometry == "running_tunnel_uniform" else "3d"
    if dimension == "2d":
        notes.append("plane strain fails at the face: the relaxation factor comes from a longitudinal profile")
    else:
        notes.append("model only the part that needs 3-D, with 2-D elsewhere")
    coupling = "hydro_mechanical" if transient_pore_pressure else "none"
    return {"family": family, "dimension": dimension, "coupling": coupling, "notes": notes}


@tool("numerical_constitutive_choice", chapters="17", book_ref="tab:constitutive-models",
      summary="Constitutive model the chapter matches to the problem, falling back where parameters are not measured",
      params={"ground": {"type": "string",
                         "enum": ["soil", "weak_rock", "jointed_rock", "brittle_rock", "squeezing_rock"],
                         "description": "ground and behaviour class"},
              "depth_m": {"type": "number", "exclusiveMinimum": 0,
                          "description": "depth of the tunnel (m). Drives the choice for rock: jointed, brittle or "
                                        "weak rock deeper than 25 m gets Hoek-Brown; at 25 m or less an equivalent "
                                        "Mohr-Coulomb fit (the 25 m switch is derived from the book's 5-25 m "
                                        "sentence, not printed)"},
              "settlement_governs": {"type": "boolean", "default": False,
                                     "description": "urban settlement where the trough shape governs"},
              "high_stress": {"type": "boolean", "default": False, "description": "high stress relative to strength"},
              "parameters_measured": {"type": "boolean", "default": True,
                                      "description": "the advanced model's parameters have been measured"}},
      returns={"model": "mohr_coulomb | hoek_brown | hardening_soil_small_strain | cwfs | creep_viscoplastic",
               "indicated_model": "the model the problem calls for before the data check"})
def numerical_constitutive_choice(ground, depth_m, settlement_governs=False, high_stress=False,
                                  parameters_measured=True):
    """Constitutive choice (Chapter 17, tab:constitutive-models): Mohr-Coulomb for soils and weak rock at low
    confinement; Hoek-Brown for rock masses at depth (at 5-25 m an equivalent Mohr-Coulomb fit gives almost the
    same answer, so rock at 25 m or less gets Mohr-Coulomb: a derived switch); hardening soil with small-strain
    stiffness where settlement governs; cohesion-weakening friction-strengthening for brittle rock at high stress;
    creep or viscoplastic for squeezing. An advanced model whose parameters have not been measured falls back to a
    simple model with a sensitivity study."""
    notes = []
    if ground == "squeezing_rock":
        m = "creep_viscoplastic"
    elif ground == "brittle_rock" and high_stress:
        m = "cwfs"
    elif ground == "soil" and settlement_governs:
        m = "hardening_soil_small_strain"
    elif ground in ("jointed_rock", "brittle_rock", "weak_rock") and depth_m > 25:
        m = "hoek_brown"
        if ground == "weak_rock":
            notes.append("Mohr-Coulomb suits weak rock only at low confinement; at depth the curvature of the "
                         "envelope matters, and at several hundred metres a linear fit is unconservative in the "
                         "sidewall")
    else:
        m = "mohr_coulomb"
        if ground in ("jointed_rock", "brittle_rock", "weak_rock"):
            notes.append("at 5-25 m the Hoek-Brown envelope is nearly straight: equivalent Mohr-Coulomb parameters "
                         "fitted over the confining range give almost the same answer (Hoek-Brown remains "
                         "acceptable)")
    chosen = m
    if m in ("creep_viscoplastic", "cwfs", "hardening_soil_small_strain") and not parameters_measured:
        chosen = "mohr_coulomb"
        notes.append(f"{m} indicated, but its parameters are not measured: a simple model with a sensitivity study "
                     "is the better choice than an advanced model populated from correlations")
    if ground == "soil" and not settlement_governs:
        notes.append("where settlement governs, single-modulus Mohr-Coulomb gives a trough too wide and too shallow")
    return {"model": chosen, "indicated_model": m, "notes": notes}


@tool("numerical_groundwater_treatment", chapters="17", book_ref="sec:finite-element-modelling",
      summary="Groundwater in a numerical model: dry effective stress, piezometric surface, or coupled analysis",
      params={"water_table_below_invert": {"type": "boolean", "description": "water table below the invert"},
              "drainage_rapid": {"type": "boolean", "default": False, "description": "drainage is rapid"},
              "low_permeability": {"type": "boolean", "default": False,
                                   "description": "low-permeability ground (clay, mudstone)"},
              "question": {"type": "string", "default": "steady_state",
                           "enum": ["steady_state", "face_pore_pressure", "drawdown_settlement",
                                    "long_term_lining_load"],
                           "description": "what the analysis must predict: steady_state (stresses and deformation "
                                          "with a steady table), face_pore_pressure (transient pore pressure round "
                                          "an advancing face), drawdown_settlement (time-dependent settlement from "
                                          "drawdown), long_term_lining_load (long-term load transfer to a lining)"},
              "table_known_steady": {"type": "boolean", "default": True,
                                     "description": "the water table is known and steady"}},
      returns={"treatment": "dry_effective_stress | piezometric_surface | coupled_hydro_mechanical | "
                            "establish_hydrogeology_first"})
def numerical_groundwater_treatment(water_table_below_invert, drainage_rapid=False, low_permeability=False,
                                    question="steady_state", table_known_steady=True):
    """Groundwater choice (Chapter 17, sec:finite-element-modelling and sec:coupled-analysis): coupled
    hydro-mechanical analysis to predict time-dependent settlement from drawdown (whatever the permeability), and
    for the transient pore pressure round an advancing face or long-term load transfer to a lining in
    low-permeability ground; otherwise a dry analysis with effective stress parameters where the table lies below
    the invert or drainage is rapid; a piezometric surface only where the table is known and steady. Where it is
    not, no treatment can be chosen yet: establish the hydrogeology first."""
    notes = ["record the choice and its basis in the design record"]
    if question == "drawdown_settlement":
        t = "coupled_hydro_mechanical"
        notes.append("time-dependent settlement from drawdown needs coupled (consolidation) analysis to predict")
    elif water_table_below_invert or drainage_rapid:
        t = "dry_effective_stress"
    elif low_permeability and question in ("face_pore_pressure", "long_term_lining_load"):
        t = "coupled_hydro_mechanical"
        notes.append("drainage conditions on the lining govern and follow from the drained-or-tanked decision")
    elif not table_known_steady:
        t = "establish_hydrogeology_first"
        notes.append("the table is not known or not steady: a piezometric surface is appropriate only where it is; "
                     "establish it from the hydrogeology (Chapter 7) before choosing")
    else:
        t = "piezometric_surface"
        if question != "steady_state":
            notes.append("the book requires coupling for this question in low-permeability ground; in permeable "
                         "ground the pore pressure equilibrates quickly, so confirm the permeability before "
                         "ignoring time")
    return {"treatment": t, "notes": notes}
