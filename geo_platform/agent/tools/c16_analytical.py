"""Chapter 16: closed-form solutions and the convergence--confinement method.

Wraps geo_platform.ccm, the same code as the companion application, so a tool result, the application and the
book's worked example cannot drift apart. This module is the pattern the other chapter modules follow.
"""

from __future__ import annotations

import math

import numpy as np

from ... import ccm
from ..core import ToolError, tool

_GRC = {"salencon": ccm.GRC_METHODS[0], "duncan_fama": ccm.GRC_METHODS[1]}
_LDP = {"vlachopoulos_diederichs": ccm.LDP_METHODS[0], "panet": ccm.LDP_METHODS[1],
        "panet_exponential": ccm.LDP_METHODS[2]}
_BOLTS = {"rebar_20mm": "20 mm grouted rebar", "rebar_25mm": "25 mm grouted rebar",
          "rebar_34mm": "34 mm grouted rebar", "expandable_friction": "Expandable friction bolt",
          "split_set_39mm": "Split friction bolt (39 mm)"}
_SETS = {"wf150": "Wide-flange 150 mm (38 cm2)", "wf200": "Wide-flange 200 mm (59 cm2)",
         "yielding_29": "Yielding arch 29 kg/m (37 cm2)", "yielding_36": "Yielding arch 36 kg/m (46 cm2)"}

GROUND = {
    "p0_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "far-field hydrostatic stress p0 (MPa)"},
    "a_m": {"type": "number", "exclusiveMinimum": 0, "description": "tunnel RADIUS a (m), not the diameter"},
    "nu": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5, "description": "Poisson's ratio of the rock mass"},
    "em_gpa": {"type": "number", "exclusiveMinimum": 0, "description": "rock mass modulus E_m (GPa)"},
    "phi_deg": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 70, "description": "rock mass friction angle (deg)"},
    "c_mpa": {"type": "number", "minimum": 0, "description": "rock mass cohesion c (MPa)"},
}
METHOD = {"method": {"type": "string", "enum": list(_GRC), "default": "salencon",
                     "description": "plastic branch: salencon (zero dilation, the book's form) or duncan_fama (1993)"}}
K_RATIO = {"k": {"type": "number", "exclusiveMinimum": 0, "default": 1.0,
                 "description": "ratio of horizontal to vertical far-field stress; the method assumes k = 1"}}


def _ground(a: dict) -> ccm.Ground:
    k = a.get("k", 1.0)
    if abs(k - 1.0) > 0.25:
        raise ToolError(f"the convergence-confinement method assumes a hydrostatic field (k = 1); k = {k:g} is "
                        "outside its validity: use a numerical model (Chapter 17) or bound the case")
    return ccm.Ground(a["p0_mpa"], a["a_m"], a["nu"], a["em_gpa"], a["phi_deg"], a["c_mpa"])


def _notes_k(a: dict) -> list[str]:
    k = a.get("k", 1.0)
    return [f"k = {k:g} treated as hydrostatic; the result is approximate"] if k != 1.0 else []


@tool("ccm_ground_reaction", chapters="16", book_ref="sec:elastic-and-elastic-plastic-solutions",
      summary="Ground reaction of a circular tunnel in Mohr-Coulomb ground: p_cr, plastic radius and wall displacement",
      params={**GROUND, "pi_mpa": {"type": "number", "minimum": 0, "default": 0.0,
                                     "description": "internal support pressure p_i (MPa); 0 = unsupported"},
              **METHOD, **K_RATIO},
      returns={"sigma_cm_mc_mpa": "rock mass strength from c and phi (MPa)", "k_phi": "passive coefficient (-)",
               "p_cr_mpa": "critical support pressure (MPa)", "elastic": "true if p_i >= p_cr",
               "rp_m": "plastic radius (m)", "rp_over_a": "R_p/a (-)", "u_mm": "wall displacement (mm)",
               "strain_pct": "u/a (%)"})
def ccm_ground_reaction(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa, pi_mpa=0.0, method="salencon", k=1.0):
    """Elastic and elasto-plastic solution for a circular tunnel of radius a in a hydrostatic field p0 (Chapter 16).
    p_cr = (2 p0 - sigma_cm)/(1 + k_phi). Below p_cr a plastic zone of radius R_p forms. Use for the ground reaction
    curve at one support pressure; p_i = 0 gives the unsupported convergence u_max. Units: MPa, m, GPa, mm.
    Circular opening and hydrostatic stress only; the strain u/a is returned for the squeezing screen of Chapter 15."""
    a = locals()
    if pi_mpa > p0_mpa:
        raise ToolError("support pressure exceeds the far-field stress")
    g = _ground(a)
    u = ccm.grc_displacement(g, pi_mpa, _GRC[method])
    rp = ccm.plastic_radius(g, pi_mpa)
    notes = _notes_k(a)
    if not math.isfinite(u):
        notes.append("unbounded plastic zone: no equilibrium without support")
    return {"sigma_cm_mc_mpa": g.scm_mc, "k_phi": g.k_phi, "p_cr_mpa": g.p_cr, "elastic": pi_mpa >= g.p_cr,
            "rp_m": rp, "rp_over_a": rp / a_m, "u_mm": u, "strain_pct": u / (a_m * 1000) * 100, "notes": notes}


@tool("ccm_longitudinal_profile", chapters="16", book_ref="sec:scc-and-ldp",
      summary="Share of the final convergence u/u_max that has occurred at a distance from the face",
      params={"x_m": {"type": "number", "description": "distance from the face (m), positive behind it"},
              "a_m": GROUND["a_m"],
              "rp_over_a": {"type": "number", "minimum": 1, "default": 1.0,
                            "description": "R_p/a of the unsupported tunnel (only the Vlachopoulos-Diederichs profile uses it)"},
              "method": {"type": "string", "enum": list(_LDP), "default": "vlachopoulos_diederichs"},
              "alpha": {"type": "number", "default": 0.75, "description": "parameter of the exponential variant"}},
      returns={"ustar": "u/u_max at x (-)", "x_over_a": "x/a (-)"})
def ccm_longitudinal_profile(x_m, a_m, rp_over_a=1.0, method="vlachopoulos_diederichs", alpha=0.75):
    """Longitudinal deformation profile (Chapter 16): the convergence already released at a distance x behind the
    face, as a share of u_max. Vlachopoulos and Diederichs (2009) depends on R_p/a; Panet (1995) does not."""
    return {"ustar": ccm.ldp(x_m / a_m, rp_over_a, _LDP[method], alpha), "x_over_a": x_m / a_m}


@tool("ccm_support_ring", chapters=["16", "D"], book_ref="sec:scc-and-ldp",
      summary="Capacity, stiffness and maximum displacement of a closed concrete or sprayed concrete ring",
      params={"a_m": GROUND["a_m"], "t_m": {"type": "number", "exclusiveMinimum": 0, "description": "thickness (m)"},
              "fcc_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "compressive strength (MPa)"},
              "ec_gpa": {"type": "number", "exclusiveMinimum": 0, "description": "modulus (GPa)"},
              "nu_c": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "default": 0.25}},
      returns={"psm_mpa": "capacity (MPa)", "ks_mpa_per_m": "stiffness (MPa/m)", "usm_mm": "displacement at capacity (mm)"})
def ccm_support_ring(a_m, t_m, fcc_mpa, ec_gpa, nu_c=0.25):
    """Thin closed ring (Appendix D): p_sm = sigma_cc t/a, k_s = E_c t/((1 - nu_c^2) a^2)."""
    if t_m > 0.25 * a_m:
        raise ToolError(f"t/a = {t_m / a_m:.2f}: the thin-ring expressions apply only for t well below a")
    s = ccm.support_ring(a_m, t_m, fcc_mpa, ec_gpa, nu_c)
    return {"psm_mpa": s.psm, "ks_mpa_per_m": s.ks, "usm_mm": s.usm}


@tool("ccm_support_bolts", chapters=["16", "D"], book_ref="sec:scc-and-ldp",
      summary="Capacity and stiffness of pattern rock bolts as an equivalent support pressure",
      params={"a_m": GROUND["a_m"], "kind": {"type": "string", "enum": list(_BOLTS)},
              "spacing_m": {"type": "number", "exclusiveMinimum": 0, "description": "square pattern spacing (m)"}},
      returns={"psm_mpa": "capacity (MPa)", "ks_mpa_per_m": "stiffness (MPa/m)", "usm_mm": "displacement at capacity (mm)",
               "tension_kn": "bolt capacity (kN)"})
def ccm_support_bolts(a_m, kind, spacing_m):
    """Hoek's simplification: p_sm = T/s^2 and u_sm = strain at capacity x a. Grouted bolts reinforce the ground
    rather than act as a boundary pressure, so the result is a screening value (Chapter 16)."""
    s = ccm.support_bolts(a_m, _BOLTS[kind], spacing_m)
    return {"psm_mpa": s.psm, "ks_mpa_per_m": s.ks, "usm_mm": s.usm, "tension_kn": ccm.ROCKBOLTS[_BOLTS[kind]][0]}


@tool("ccm_support_steel_sets", chapters=["16", "D"], book_ref="sec:scc-and-ldp",
      summary="Capacity and stiffness of steel sets at a longitudinal spacing",
      params={"a_m": GROUND["a_m"], "kind": {"type": "string", "enum": list(_SETS)},
              "spacing_m": {"type": "number", "exclusiveMinimum": 0, "description": "longitudinal spacing (m)"}},
      returns={"psm_mpa": "capacity (MPa)", "ks_mpa_per_m": "stiffness (MPa/m)", "usm_mm": "displacement at capacity (mm)"})
def ccm_support_steel_sets(a_m, kind, spacing_m):
    """Sets at spacing s (Appendix D): k_s = E_s A_s/(s a^2), p_sm = A_s sigma_ys/(s a), with full blocking."""
    s = ccm.support_steel_sets(a_m, _SETS[kind], spacing_m)
    return {"psm_mpa": s.psm, "ks_mpa_per_m": s.ks, "usm_mm": s.usm}


@tool("ccm_analyse", chapters="16", book_ref="sec:ccm-worked-example-section",
      summary="Full convergence-confinement analysis: u_max, u_s0 at installation, equilibrium and factor of safety",
      params={**GROUND, **METHOD, **K_RATIO,
              "install_distance_m": {"type": "number", "minimum": 0,
                                     "description": "distance behind the face at which the support is installed (m)"},
              "ldp_method": {"type": "string", "enum": list(_LDP), "default": "vlachopoulos_diederichs"},
              "ring_t_m": {"type": "number", "exclusiveMinimum": 0, "description": "ring thickness (m), if a ring", "default": None},
              "ring_fcc_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None},
              "ring_ec_gpa": {"type": "number", "exclusiveMinimum": 0, "default": None},
              "ring_nu_c": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "default": None},
              "bolt_kind": {"type": "string", "enum": list(_BOLTS), "default": None},
              "bolt_spacing_m": {"type": "number", "exclusiveMinimum": 0, "default": None},
              "sets_kind": {"type": "string", "enum": list(_SETS), "default": None},
              "sets_spacing_m": {"type": "number", "exclusiveMinimum": 0, "default": None}},
      returns={"u_max_mm": "unsupported convergence (mm)", "rp0_m": "unsupported plastic radius (m)",
               "us0_mm": "convergence before the support acts (mm)", "ustar": "u_s0/u_max (-)",
               "psm_mpa": "combined support capacity (MPa)", "ks_mpa_per_m": "combined stiffness (MPa/m)",
               "p_eq_mpa": "equilibrium pressure (MPa)", "u_eq_mm": "equilibrium convergence (mm)",
               "fos": "factor of safety p_sm/p_eq (-)", "rp_eq_m": "plastic radius at equilibrium (m)",
               "support_yields": "true if the support reaches capacity first"})
def ccm_analyse(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa, install_distance_m, method="salencon", k=1.0,
                ldp_method="vlachopoulos_diederichs", ring_t_m=None, ring_fcc_mpa=None, ring_ec_gpa=None,
                ring_nu_c=None, bolt_kind=None, bolt_spacing_m=None, sets_kind=None, sets_spacing_m=None):
    """Convergence-confinement method of Chapter 16. The ground reaction curve, the longitudinal profile at the
    installation distance and the support line are intersected. Supports given together act together: stiffness
    adds and the capacity is reached when the first element reaches its own limit. A ring needs t, f_cc and E_c
    (nu_c defaults to 0.25); bolts need kind and spacing; sets need kind and spacing. With no support the tool
    returns u_max and u_s0 only."""
    a = locals()
    g = _ground(a)
    sup = []
    ring = [ring_t_m, ring_fcc_mpa, ring_ec_gpa]
    if any(v is not None for v in ring):
        if not all(v is not None for v in ring):
            raise ToolError("a ring needs ring_t_m, ring_fcc_mpa and ring_ec_gpa")
        if ring_t_m > 0.25 * a_m:
            raise ToolError(f"t/a = {ring_t_m / a_m:.2f}: the thin-ring expressions apply only for t well below a")
        sup.append(ccm.support_ring(a_m, ring_t_m, ring_fcc_mpa, ring_ec_gpa, 0.25 if ring_nu_c is None else ring_nu_c))
    if (bolt_kind is None) != (bolt_spacing_m is None):
        raise ToolError("bolts need bolt_kind and bolt_spacing_m")
    if bolt_kind is not None:
        sup.append(ccm.support_bolts(a_m, _BOLTS[bolt_kind], bolt_spacing_m))
    if (sets_kind is None) != (sets_spacing_m is None):
        raise ToolError("steel sets need sets_kind and sets_spacing_m")
    if sets_kind is not None:
        sup.append(ccm.support_steel_sets(a_m, _SETS[sets_kind], sets_spacing_m))
    r = ccm.analyse(g, sup, method=_GRC[method], ldp_method=_LDP[ldp_method], install="distance",
                    value=install_distance_m)
    out = {"u_max_mm": r.u_max, "rp0_m": r.rp0, "rp0_over_a": r.rp0 / a_m, "p_cr_mpa": g.p_cr,
           "us0_mm": r.us0, "ustar": r.ustar, "notes": _notes_k(a)}
    if r.support is not None:
        out.update(psm_mpa=r.support.psm, ks_mpa_per_m=r.support.ks, usm_mm=r.support.usm)
    if r.eq is not None:
        out.update(p_eq_mpa=r.eq.p_eq, u_eq_mm=r.eq.u_eq, fos=r.eq.fos, rp_eq_m=r.rp_eq,
                   support_yields=r.eq.yielded)
        if r.eq.note:
            out["notes"].append(r.eq.note)
    return out


@tool("kirsch_stresses", chapters=["16", "24"], book_ref="sec:kirsch-solution",
      summary="Elastic stresses around a circular opening (Kirsch): boundary and at a radius, any stress ratio k",
      params={"sigma_v_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "vertical far-field stress (MPa)"},
              "k": {"type": "number", "minimum": 0, "description": "horizontal/vertical stress ratio"},
              "r_over_a": {"type": "number", "minimum": 1, "default": 1.0, "description": "r/a; 1 = the boundary"},
              "theta_deg": {"type": "number", "default": 0.0,
                            "description": "angle from the springline (horizontal axis), deg; 90 = crown"},
              "pi_mpa": {"type": "number", "minimum": 0, "default": 0.0, "description": "internal pressure (MPa)"}},
      returns={"sigma_theta_mpa": "tangential stress (MPa)", "sigma_r_mpa": "radial stress (MPa)",
               "tau_r_theta_mpa": "shear stress (MPa)", "sigma_theta_crown_mpa": "boundary stress at the crown",
               "sigma_theta_springline_mpa": "boundary stress at the springline"})
def kirsch_stresses(sigma_v_mpa, k, r_over_a=1.0, theta_deg=0.0, pi_mpa=0.0):
    """Kirsch solution (Chapter 16), compression positive, theta from the springline. On the boundary
    sigma_theta = p[(1+k) + 2(1-k) cos 2 theta'] with theta' from the vertical axis; at the crown
    sigma_theta = (3k - 1) sigma_v and at the springline (3 - k) sigma_v. Elastic, homogeneous, isotropic:
    invalid once the boundary yields."""
    p = sigma_v_mpa
    r = 1.0 / r_over_a
    # theta measured from the horizontal axis; the horizontal stress is k p, the vertical p
    t = math.radians(theta_deg)
    sh, sv = k * p, p
    # standard Kirsch with theta from the direction of sh (horizontal)
    s_r = 0.5 * (sh + sv) * (1 - r ** 2) + 0.5 * (sh - sv) * (1 - 4 * r ** 2 + 3 * r ** 4) * math.cos(2 * t) + pi_mpa * r ** 2
    s_t = 0.5 * (sh + sv) * (1 + r ** 2) - 0.5 * (sh - sv) * (1 + 3 * r ** 4) * math.cos(2 * t) - pi_mpa * r ** 2
    tau = -0.5 * (sh - sv) * (1 + 2 * r ** 2 - 3 * r ** 4) * math.sin(2 * t)
    return {"sigma_theta_mpa": s_t, "sigma_r_mpa": s_r, "tau_r_theta_mpa": tau,
            "sigma_theta_crown_mpa": (3 * k - 1) * p - pi_mpa, "sigma_theta_springline_mpa": (3 - k) * p - pi_mpa,
            "notes": ["tension at the crown (k < 1/3)"] if 3 * k - 1 < 0 else []}
