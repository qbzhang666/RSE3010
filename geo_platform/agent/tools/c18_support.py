"""Chapter 18: support and reinforcement.

Support characteristic parameters of the individual elements from their own properties (bolt pattern, steel sets,
sprayed concrete at its as-built thickness and age), elements acting together, the bolt force for a sliding block
against the inclination of the bar, the thrust-moment check of a plain sprayed section and a sprayed shell with
yielding elements on the ground reaction curve. The ring, set and combination expressions reuse geo_platform.ccm
(the companion's code); the bolt-inclination, interaction and yielding-support calculations exist in the book only
in the figure scripts (tools/classic_figures.py bolt_inclination; tools/figs/f7.py shotcrete_interaction,
yielding_support), so they are reimplemented here. The catalogue tools ccm_support_ring, ccm_support_bolts and
ccm_support_steel_sets of Chapter 16 are not duplicated: the tools here take the element properties the chapter
prints. Three judgement tools return the classifications the chapter teaches.
"""

from __future__ import annotations

import math

from ... import ccm
from ..._lazy import lazy
from ..core import ToolError, tool

brentq = lazy("scipy.optimize", "brentq")

A_PROP = {"type": "number", "exclusiveMinimum": 0, "description": "tunnel RADIUS a (m), not the diameter"}

GROUND = {
    "p0_mpa": {"type": "number", "exclusiveMinimum": 0,
               "description": "far-field hydrostatic stress p0 (MPa); where k is not exactly 1, the mean of the "
                              "horizontal and vertical stresses"},
    "a_m": A_PROP,
    "nu": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5, "description": "Poisson's ratio of the rock mass"},
    "em_gpa": {"type": "number", "exclusiveMinimum": 0, "description": "rock mass modulus E_m (GPa)"},
    "phi_deg": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 70, "description": "rock mass friction angle (deg)"},
    "c_mpa": {"type": "number", "minimum": 0, "description": "rock mass cohesion c (MPa)"},
    "k": {"type": "number", "exclusiveMinimum": 0, "default": 1.0,
          "description": "ratio of horizontal to vertical far-field stress; the ground reaction curve assumes k = 1 "
                         "(Ch 16 sec:analytical-assumptions); within 0.75 to 1.25 the tool treats the field as "
                         "hydrostatic at the mean stress p0 (the tool's own tolerance, the same as the Chapter 16 "
                         "tools, not a band the book prints); further from 1 it refuses"},
}


def _thin(a_m: float, t_m: float) -> None:
    if t_m > 0.25 * a_m:
        raise ToolError(f"t/a = {t_m / a_m:.2f}: the thin-ring expressions apply only for a shell thickness well "
                        "below the radius (check the thickness is in metres and a is the radius)")


def _thick_ring(a_m: float, t_m: float, fcc_mpa: float, ec_gpa: float, nu_c: float) -> tuple[float, float]:
    """Thick-cylinder ring of Appendix D (sec:grc-scc-appendix): (p_sm MPa, k_s MPa/m)."""
    b2, a2 = (a_m - t_m) ** 2, a_m ** 2
    psm = fcc_mpa / 2.0 * (1.0 - b2 / a2)
    ks = ec_gpa * 1000.0 * (a2 - b2) / ((1.0 + nu_c) * ((1.0 - 2.0 * nu_c) * a2 + b2) * a_m)
    return psm, ks


def _thin_ring_notes(a_m, t_m, fcc_mpa, ec_gpa, nu_c, psm_thin, ks_thin) -> list[str]:
    """Ch 16 sec:scc-and-ldp: the thin-ring forms differ from the thick-cylinder ones by under 10 % at t/a of about
    0.1; above that, say how far they are off."""
    if t_m / a_m <= 0.1:
        return []
    psm_k, ks_k = _thick_ring(a_m, t_m, fcc_mpa, ec_gpa, nu_c)
    return [f"t/a = {t_m / a_m:.3f} exceeds about 0.1, where the thin-ring forms stay within 10 % of the "
            f"thick-cylinder expressions of Appendix D: thick-cylinder p_sm = {psm_k:.3g} MPa "
            f"({(psm_thin / psm_k - 1) * 100:+.0f} % thin-ring), k_s = {ks_k:.4g} MPa/m "
            f"({(ks_thin / ks_k - 1) * 100:+.0f} % thin-ring)"]


# ---------------------------------------------------------------------------
# Support characteristic parameters of single elements
# ---------------------------------------------------------------------------

@tool("bolt_pattern_scc", chapters=["18", "D"], book_ref="sec:design-mechanism",
      summary="Support pressure, stiffness and elastic limit of a bolt pattern from bar properties and spacing",
      params={"t_bf_kn": {"type": "number", "exclusiveMinimum": 0, "description": "bolt capacity T_bf (kN)"},
              "s_c_m": {"type": "number", "exclusiveMinimum": 0, "description": "circumferential spacing s_c (m)"},
              "s_l_m": {"type": "number", "exclusiveMinimum": 0, "description": "longitudinal spacing s_l (m)"},
              "l_b_m": {"type": "number", "exclusiveMinimum": 0,
                        "description": "free length L_b between anchor and plate (m)"},
              "d_b_mm": {"type": "number", "exclusiveMinimum": 0, "description": "bar DIAMETER d_b (mm), not in m"},
              "e_b_gpa": {"type": "number", "exclusiveMinimum": 0, "default": 200.0,
                          "description": "bar modulus E_b (GPa); 200 to 210 for steel"},
              "q_m_per_mn": {"type": "number", "minimum": 0, "default": 0.0,
                             "description": "anchor and plate load-deformation constant Q (m/MN), from a pull-out "
                                            "test; 0 gives an upper-bound stiffness"},
              "bolt_type": {"type": "string", "default": "anchored",
                            "enum": ["anchored", "grouted", "friction", "energy_absorbing"],
                            "description": "anchored = mechanically or chemically anchored tie; grouted = fully "
                                           "grouted bar; friction = split set or expandable friction bolt; "
                                           "energy_absorbing = yielding dynamic bolt"},
              "target_pressure_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                      "description": "optional boundary pressure the pattern should supply (MPa); "
                                                     "returns the capacity per bolt it would need"}},
      returns={"psm_mpa": "maximum support pressure T_bf/(s_c s_l) (MPa)", "ks_mpa_per_m": "stiffness (MPa/m)",
               "usm_mm": "displacement at capacity p_sm/k_s (mm)",
               "t_required_kn": "bolt capacity needed for target_pressure_mpa on this pattern (kN)"})
def bolt_pattern_scc(t_bf_kn, s_c_m, s_l_m, l_b_m, d_b_mm, e_b_gpa=200.0, q_m_per_mn=0.0, bolt_type="anchored",
                     target_pressure_mpa=None):
    """Bolt pattern as an equivalent boundary support (Chapter 18, Appendix D): p_sm = T_bf/(s_c s_l) and
    k_s = 1/(s_c s_l) [4 L_b/(pi d_b^2 E_b) + Q]^-1, the bar acting as an elastic tie between anchor and plate.
    Units: kN, m, mm (diameter), GPa, m/MN; returns MPa and MPa/m. The tie expression does not treat friction or
    energy-absorbing bolts (their stiffness comes from pull-out tests); for a fully grouted bar it is only the
    boundary-pressure approximation, useful to place the pattern on the same axes as other supports."""
    if bolt_type in ("friction", "energy_absorbing"):
        raise ToolError(f"the tie expression does not treat {bolt_type.replace('_', '-')} bolts: their stiffness is "
                        "taken from the load-displacement response of pull-out tests (Appendix E)")
    area = s_c_m * s_l_m
    psm = t_bf_kn / 1000.0 / area
    d = d_b_mm / 1000.0
    flex = 4 * l_b_m / (math.pi * d ** 2 * e_b_gpa * 1000.0) + q_m_per_mn      # m/MN
    ks = 1.0 / area / flex
    notes = []
    if q_m_per_mn == 0:
        notes.append("Q = 0: the stiffness is an upper bound")
    if bolt_type == "grouted":
        notes.append("fully grouted bars reinforce the rock mass; the boundary-pressure form is an approximation "
                     "that only places the pattern on the same axes as other supports")
    notes.append("bolts in squeezing or highly stressed ground work through the rock mass they confine, not as a "
                 "boundary pressure")
    out = {"psm_mpa": psm, "ks_mpa_per_m": ks, "usm_mm": psm / ks * 1000.0, "notes": notes}
    if target_pressure_mpa is not None:
        out["t_required_kn"] = target_pressure_mpa * area * 1000.0
    return out


@tool("support_steel_set_scc", chapters=["18", "D"], book_ref="sec:steel-and-substrate",
      summary="Support pressure and stiffness of steel sets from section area, yield stress and spacing",
      params={"a_m": A_PROP,
              "a_s_cm2": {"type": "number", "exclusiveMinimum": 0,
                          "description": "cross-sectional area of one set A_s (cm2); 1 cm2 = 100 mm2 = 1e-4 m2"},
              "sigma_ys_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "yield stress (MPa)"},
              "spacing_m": {"type": "number", "exclusiveMinimum": 0, "description": "longitudinal spacing s (m)"},
              "e_s_gpa": {"type": "number", "exclusiveMinimum": 0, "default": 200.0,
                          "description": "steel modulus E_s (GPa)"},
              "k_block_mpa_per_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                    "description": "optional stiffness of the blocking in series with the set "
                                                   "(MPa/m); omit for full blocking"}},
      returns={"psm_mpa": "maximum support pressure A_s sigma_ys/(s a) (MPa)",
               "ks_mpa_per_m": "stiffness, in series with the blocking if given (MPa/m)",
               "ks_set_mpa_per_m": "stiffness of the set alone E_s A_s/(s a^2) (MPa/m)",
               "usm_mm": "displacement at capacity p_sm/k_s (mm)"})
def support_steel_set_scc(a_m, a_s_cm2, sigma_ys_mpa, spacing_m, e_s_gpa=200.0, k_block_mpa_per_m=None):
    """Steel sets at longitudinal spacing s on a tunnel of radius a (Chapter 18, Appendix D): p_sm =
    A_s sigma_ys/(s a), k_s = E_s A_s/(s a^2). Blocking deforms in series, k = (1/k_set + 1/k_block)^-1, so a poorly
    blocked set delivers a fraction of these values; with no blocking stiffness given, full blocking is assumed.
    The book gives no factor for the capacity lost to poor seating, so p_sm is always the full-seating value.
    Units: cm2, MPa, m, GPa."""
    area = a_s_cm2 * 1e-4
    psm = area * sigma_ys_mpa / (spacing_m * a_m)
    k_set = e_s_gpa * 1000.0 * area / (spacing_m * a_m ** 2)
    notes = []
    if k_block_mpa_per_m is None:
        ks = k_set
        notes.append("full blocking assumed; imperfect blocking reduces both the stiffness and the capacity")
    else:
        ks = 1.0 / (1.0 / k_set + 1.0 / k_block_mpa_per_m)
        notes.append("blocking stiffness taken in series; p_sm is the full-seating value and poor seating may also "
                     "reduce it (no general factor applies: estimate it from the blocking detail, Appendix D)")
    if not 30 <= a_s_cm2 <= 80:
        notes.append("area outside the 30 to 80 cm2 of common set sections (Appendix E)")
    if not 275 <= sigma_ys_mpa <= 355:
        notes.append("yield stress outside the 275 to 355 MPa of structural set sections (Appendix E)")
    if not 0.75 <= spacing_m <= 1.5:
        notes.append("spacing outside the 0.75 to 1.5 m usual for sets (Appendix E)")
    if not 200 <= e_s_gpa <= 210:
        notes.append("steel modulus outside 200 to 210 GPa (Appendix E)")
    return {"psm_mpa": psm, "ks_mpa_per_m": ks, "ks_set_mpa_per_m": k_set, "usm_mm": psm / ks * 1000.0,
            "notes": notes}


@tool("sprayed_concrete_scc", chapters=["18", "16", "E"], book_ref="sec:shotcrete-early-age",
      summary="Sprayed concrete shell as a support: capacity and stiffness at nominal and as-built thickness and age",
      params={"a_m": A_PROP,
              "t_m": {"type": "number", "exclusiveMinimum": 0, "description": "nominal (design) thickness t_c (m)"},
              "fcc_mpa": {"type": "number", "exclusiveMinimum": 0,
                          "description": "unconfined strength at 28 days, sigma_cc (MPa)"},
              "ec_gpa": {"type": "number", "exclusiveMinimum": 0, "description": "modulus at 28 days, E_c (GPa)"},
              "nu_c": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "default": 0.25,
                       "description": "Poisson's ratio of the sprayed concrete"},
              "t_built_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                            "description": "as-built thickness (m), if different from nominal"},
              "fcc_load_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "strength at the age when the load arrives (MPa), if young"},
              "ec_load_gpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                              "description": "modulus at the age when the load arrives (GPa), e.g. about 10 at one day"}},
      returns={"psm_mpa": "nominal capacity sigma_cc t/a (MPa)", "ks_mpa_per_m": "nominal stiffness (MPa/m)",
               "usm_mm": "nominal displacement at capacity (mm)",
               "psm_actual_mpa": "capacity as built and at the loading age (MPa)",
               "ks_actual_mpa_per_m": "stiffness as built and at the loading age (MPa/m)",
               "usm_actual_mm": "displacement at capacity as built (mm)",
               "capacity_ratio": "actual/nominal capacity (-)", "stiffness_ratio": "actual/nominal stiffness (-)",
               "psm_thick_mpa": "nominal capacity from the thick-cylinder ring of Appendix D, for comparison (MPa)",
               "ks_thick_mpa_per_m": "nominal stiffness from the thick-cylinder ring of Appendix D, for comparison "
                                     "(MPa/m)"})
def sprayed_concrete_scc(a_m, t_m, fcc_mpa, ec_gpa, nu_c=0.25, t_built_m=None, fcc_load_mpa=None, ec_load_gpa=None):
    """Thin-ring support line of a sprayed concrete shell (Chapter 18): p_sm = sigma_cc t_c/a and
    k_s = E_c t_c/((1 - nu_c^2) a^2), both linear in thickness, both using the strength and modulus at the age when
    the load arrives. Returns the nominal 28-day values and the values for an as-built thickness and a loading age,
    with their ratios. These thin-ring forms (Ch 16 sec:scc-and-ldp, Ch 18 Table tab:support-element-scc) are within
    10 % of the thick-cylinder ring of Appendix D up to t/a of about 0.1; the thick values are returned for
    comparison, with a note above that ratio. Units: m, MPa, GPa. Thin shells only (refused for t > a/4)."""
    _thin(a_m, t_m)
    t_act = t_m if t_built_m is None else t_built_m
    _thin(a_m, t_act)
    f_act = fcc_mpa if fcc_load_mpa is None else fcc_load_mpa
    e_act = ec_gpa if ec_load_gpa is None else ec_load_gpa
    nom = ccm.support_ring(a_m, t_m, fcc_mpa, ec_gpa, nu_c)
    act = ccm.support_ring(a_m, t_act, f_act, e_act, nu_c)
    psm_k, ks_k = _thick_ring(a_m, t_m, fcc_mpa, ec_gpa, nu_c)
    notes = _thin_ring_notes(a_m, t_m, fcc_mpa, ec_gpa, nu_c, nom.psm, nom.ks)
    if t_act != t_m:
        notes += _thin_ring_notes(a_m, t_act, f_act, e_act, nu_c, act.psm, act.ks)
    if fcc_load_mpa is not None and fcc_load_mpa > fcc_mpa:
        notes.append("strength at loading exceeds the 28-day strength")
    if ec_load_gpa is not None:
        notes.append("creep of young sprayed concrete (coefficient of order 2 to 3) relaxes early load; load from "
                     "measured convergence is more reliable than load from an assumed stiffness")
    return {"psm_mpa": nom.psm, "ks_mpa_per_m": nom.ks, "usm_mm": nom.usm,
            "psm_actual_mpa": act.psm, "ks_actual_mpa_per_m": act.ks, "usm_actual_mm": act.usm,
            "capacity_ratio": act.psm / nom.psm, "stiffness_ratio": act.ks / nom.ks,
            "psm_thick_mpa": psm_k, "ks_thick_mpa_per_m": ks_k, "notes": notes}


# ---------------------------------------------------------------------------
# Elements acting together
# ---------------------------------------------------------------------------

@tool("support_combined", chapters=["18", "D", "F"], book_ref="sec:combined-support",
      summary="Elements installed together: stiffness adds, capacity at the first element's own limit",
      params={"elements": {"type": "array", "minItems": 1, "maxItems": 10,
                           "description": "support elements, each with its own p_sm and k_s",
                           "items": {"type": "object", "additionalProperties": False,
                                     "required": ["psm_mpa", "ks_mpa_per_m"],
                                     "properties": {
                                         "name": {"type": "string"},
                                         "psm_mpa": {"type": "number", "exclusiveMinimum": 0,
                                                     "description": "element capacity p_sm (MPa)"},
                                         "ks_mpa_per_m": {"type": "number", "exclusiveMinimum": 0,
                                                          "description": "element stiffness k_s (MPa/m)"},
                                         "u_install_mm": {"type": "number", "minimum": 0,
                                                          "description": "convergence at which the element is "
                                                                         "installed (mm); equal for all elements "
                                                                         "installed together"}}}}},
      returns={"ks_total_mpa_per_m": "sum of stiffnesses (MPa/m)", "usm_mm": "smallest element u_sm (mm)",
               "psm_total_mpa": "combined capacity k_total min u_sm (MPa)",
               "psm_sum_mpa": "sum of the individual capacities, NOT the combined capacity (MPa)",
               "governing": "name (or index) of the element that reaches its limit first"})
def support_combined(elements):
    """Support elements installed at the same time act in parallel (Chapter 18, Appendix D): k_total = sum k_i and
    p_sm,total = k_total min_i u_sm,i with u_sm,i = p_sm,i/k_s,i, less than the sum of the capacities. Valid only for
    elements installed at the same convergence; one installed later is offset separately along the convergence
    axis (Appendix F)."""
    inst = {round(float(e.get("u_install_mm", 0.0)), 6) for e in elements}
    if len(inst) > 1:
        raise ToolError("the elements are installed at different convergences: the stiffness-sum rule holds only "
                        "for elements installed together; offset each later element separately along the "
                        "convergence axis (Appendix F, rock-support interaction sequence)")
    sups = [ccm.Support(e.get("name", f"element {i}"), e["psm_mpa"], e["ks_mpa_per_m"],
                        e["psm_mpa"] / e["ks_mpa_per_m"] * 1000.0) for i, e in enumerate(elements)]
    tot = ccm.combine(sups)
    gov = min(sups, key=lambda s: s.usm)
    psum = sum(s.psm for s in sups)
    notes = []
    if len(sups) > 1 and max(s.usm for s in sups) > 2 * tot.usm:
        notes.append("the elements reach their limits at very different displacements: the stiff element fails "
                     "before the soft one mobilises much of its capacity")
    return {"ks_total_mpa_per_m": tot.ks, "usm_mm": tot.usm, "psm_total_mpa": tot.psm, "psm_sum_mpa": psum,
            "governing": gov.name, "notes": notes}


# ---------------------------------------------------------------------------
# Bolt force for a sliding block
# ---------------------------------------------------------------------------

@tool("bolt_block_force", chapters=["18", "F"], book_ref="fig:bolt-inclination",
      summary="Bolt force to hold a block sliding on one plane, against the inclination of the bar; optimum angle",
      params={"plane_dip_deg": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 90,
                                "description": "dip of the sliding plane psi (deg)"},
              "phi_deg": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 70,
                          "description": "friction angle of the sliding plane (deg)"},
              "fos_target": {"type": "number", "exclusiveMinimum": 0, "default": 1.0,
                             "description": "target factor of safety F of the bolted block"},
              "alpha_deg": {"type": "number", "minimum": 0, "maximum": 90, "default": None,
                            "description": "angle of the bar to the SLIDING PLANE (deg), pull directed up the dip; "
                                           "not the angle from the plane normal (alpha = 90 - that angle); "
                                           "omit for the optimum"},
              "weight_kn": {"type": "number", "exclusiveMinimum": 0, "default": None,
                            "description": "block weight W (kN); omit to get T/W only (then c = 0 and U = 0)"},
              "water_force_kn": {"type": "number", "minimum": 0, "default": 0.0,
                                 "description": "water force U acting normal to the sliding plane (kN), the "
                                                "pressure integrated over the plane area, not a pressure in kPa; "
                                                "needs weight_kn"},
              "cohesion_kpa": {"type": "number", "minimum": 0, "default": 0.0,
                               "description": "cohesion c of the sliding plane (kPa); needs weight_kn and "
                                              "plane_area_m2"},
              "plane_area_m2": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                "description": "area A of the sliding plane (m2), for the cohesion term"}},
      returns={"t_over_w": "required bolt force over block weight at alpha (-)",
               "t_kn": "required bolt force (kN), if the weight is given",
               "alpha_deg": "bar inclination used (deg, to the plane)",
               "alpha_opt_deg": "inclination giving the least force, tan alpha = tan phi / F (deg)",
               "t_over_w_opt": "least T/W (-)", "fos_unbolted": "factor of safety without the bolt (-)"})
def bolt_block_force(plane_dip_deg, phi_deg, fos_target=1.0, alpha_deg=None, weight_kn=None, water_force_kn=0.0,
                     cohesion_kpa=0.0, plane_area_m2=None):
    """Limit equilibrium of a block on one plane dipping at psi (Chapter 18; Appendix F wedge sequence, resisting
    force (N - U) tan phi + cA): a bar at alpha to the plane, pulling up the dip, adds T cos alpha against sliding
    and T sin alpha to N, so T = (F W sin psi - (W cos psi - U) tan phi - cA)/(F cos alpha + tan phi sin alpha);
    with c = 0 and U = 0 (the defaults) T/W = (F sin psi - cos psi tan phi)/(F cos alpha + tan phi sin alpha). The
    force is least at tan alpha = tan phi/F. Give the water force U whenever water pressure acts on the plane:
    omitting it is unconservative. Rigid block on a single plane only; a bar dowelling a shearing joint differs."""
    if (water_force_kn > 0 or cohesion_kpa > 0) and weight_kn is None:
        raise ToolError("a water force or cohesion needs the block weight weight_kn: T/W alone is defined only for "
                        "c = 0 and U = 0")
    if cohesion_kpa > 0 and plane_area_m2 is None:
        raise ToolError("cohesion given without the area of the sliding plane plane_area_m2: the cohesive force is "
                        "c A")
    psi, phi = math.radians(plane_dip_deg), math.radians(phi_deg)
    tphi = math.tan(phi)
    w = 1.0 if weight_kn is None else weight_kn
    ca = cohesion_kpa * (plane_area_m2 or 0.0)                       # kN
    n0 = w * math.cos(psi) - water_force_kn                           # normal force without the bolt (kN)
    notes = []
    if n0 < 0:
        notes.append("the water force exceeds the normal component of the weight: the plane is lifted off and "
                     "carries no friction without the bolt")
    fos0 = (max(n0, 0.0) * tphi + ca) / (w * math.sin(psi))
    num = (fos_target * w * math.sin(psi) - n0 * tphi - ca) / w       # per unit weight
    a_opt = math.atan(tphi / fos_target)

    def tw(a):
        return max(0.0, num / (fos_target * math.cos(a) + tphi * math.sin(a)))

    a_use = a_opt if alpha_deg is None else math.radians(alpha_deg)
    out = {"t_over_w": tw(a_use), "alpha_deg": math.degrees(a_use), "alpha_opt_deg": math.degrees(a_opt),
           "t_over_w_opt": tw(a_opt), "fos_unbolted": fos0, "notes": notes}
    if fos_target < 1.0:
        notes.append(f"target factor of safety {fos_target:g} is below 1: the result is the force for a block "
                     "that is still unstable by limit equilibrium")
    if num <= 0:
        notes.append("the block already meets the target without a bolt: no bolt force needed")
    if weight_kn is not None:
        out["t_kn"] = out["t_over_w"] * weight_kn
    if water_force_kn == 0 and weight_kn is not None:
        notes.append("no water force on the plane (U = 0): add it if water pressure can act")
    notes.append("bolts must anchor beyond the block")
    return out


# ---------------------------------------------------------------------------
# Thrust-moment check of a plain sprayed section
# ---------------------------------------------------------------------------

@tool("sprayed_concrete_thrust_moment", chapters="18", book_ref="fig:shotcrete-interaction",
      summary="Thrust-moment capacity of a plain sprayed concrete section: largest eccentricity at a thrust",
      params={"t_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 1.0,
                      "description": "section thickness t_c (m), not mm"},
              "fcc_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "compressive strength sigma_cc (MPa)"},
              "n_mn_m": {"type": "number", "description": "axial thrust N per metre of tunnel (MN/m); 1 MN = 1000 kN"},
              "e_mm": {"type": "number", "minimum": 0, "default": None,
                       "description": "eccentricity of the thrust (mm), if known"},
              "m_knm_m": {"type": "number", "minimum": 0, "default": None,
                          "description": "bending moment per metre (kNm/m), if known instead of e"}},
      returns={"n_squash_mn_m": "capacity in pure thrust sigma_cc t (MN/m)",
               "e_max_mm": "largest eccentricity the section carries at N (mm)",
               "m_capacity_knm_m": "moment capacity at N, N e_max (kNm/m)",
               "e_mm": "eccentricity of the action (mm), if given",
               "inside": "true if the action (N, M = N e) lies inside the envelope",
               "utilisation": "e/e_max, or N/N_squash without an eccentricity (-)"})
def sprayed_concrete_thrust_moment(t_m, fcc_mpa, n_mn_m, e_mm=None, m_knm_m=None):
    """Thrust-moment interaction of a plain sprayed section per metre (Chapter 18): a uniform compressive block of
    sigma_cc over t_c - 2e and no tensile strength, so N = sigma_cc (t_c - 2e), e_max = (t_c - N/sigma_cc)/2 and
    M = N e_max. An action N at eccentricity e plots at M = N e and must fall inside the envelope. Units: m, MPa,
    MN/m, mm, kNm/m. No partial factors."""
    if n_mn_m < 0:
        raise ToolError("net tension: a plain sprayed section has no tensile strength and the compressive-block "
                        "envelope does not apply")
    if e_mm is not None and m_knm_m is not None:
        if n_mn_m == 0 or abs(m_knm_m - n_mn_m * e_mm) > 0.02 * max(m_knm_m, 1e-9) + 1e-6:
            raise ToolError(f"M = {m_knm_m:g} kNm/m and e = {e_mm:g} mm are inconsistent with N = {n_mn_m:g} MN/m "
                            "(M = N e); give one of them")
    n_sq = fcc_mpa * t_m
    notes = []
    if n_mn_m > n_sq:
        e_max = 0.0
        notes.append("thrust exceeds the squash capacity of the section: outside the envelope at any eccentricity")
    else:
        e_max = (t_m - n_mn_m / fcc_mpa) / 2 * 1000.0
    out = {"n_squash_mn_m": n_sq, "e_max_mm": e_max, "m_capacity_knm_m": n_mn_m * e_max, "notes": notes}
    e = e_mm if e_mm is not None else (m_knm_m / n_mn_m if m_knm_m is not None and n_mn_m > 0 else None)
    if m_knm_m is not None and n_mn_m == 0:
        out.update(inside=m_knm_m == 0, utilisation=None)
        notes.append("moment with no thrust: a plain section carries none")
    elif e is not None:
        out.update(e_mm=e, inside=n_mn_m <= n_sq and e <= e_max, utilisation=e / e_max if e_max > 0 else None)
    else:
        out.update(inside=n_mn_m <= n_sq, utilisation=n_mn_m / n_sq)
    notes.append("the governing case is often a modest thrust with an eccentricity from profile irregularity")
    return out


# ---------------------------------------------------------------------------
# Sprayed shell with yielding elements on the ground reaction curve
# ---------------------------------------------------------------------------

def _ground_pressure_at(g: ccm.Ground, u_mm: float) -> float:
    """Pressure the ground demands to stop at wall displacement u (MPa): the inverse of the ground reaction curve."""
    if u_mm <= 0:
        return g.p0
    if ccm.grc_displacement(g, 0.0) <= u_mm:
        return 0.0
    return brentq(lambda p: ccm.grc_displacement(g, p) - u_mm, 0.0, g.p0, xtol=1e-10)


@tool("support_yielding_shell", chapters=["18", "16"], book_ref="fig:yielding-support",
      summary="Sprayed shell with yielding elements: equilibrium on the plateau, closure and the stiff-shell check",
      params={**GROUND,
              "us0_mm": {"type": "number", "minimum": 0,
                         "description": "RADIAL wall displacement u_s0 already released when the shell is installed "
                                        "(mm), not the diametral closure"},
              "t_m": {"type": "number", "exclusiveMinimum": 0, "description": "shell thickness (m), not mm"},
              "fcc_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "shell strength sigma_cc (MPa)"},
              "ec_gpa": {"type": "number", "exclusiveMinimum": 0, "description": "shell modulus E_c (GPa)"},
              "nu_c": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "default": 0.25,
                       "description": "Poisson's ratio of the sprayed concrete (-)"},
              "yield_pressure_mpa": {"type": "number", "exclusiveMinimum": 0,
                                     "description": "support pressure at which the yielding elements shorten (MPa)"},
              "shortening_mm": {"type": "number", "exclusiveMinimum": 0,
                                "description": "RADIAL shortening the elements allow before they close (mm); a "
                                               "total circumferential slot closure dC gives dC/(2 pi) radially"}},
      returns={"psm_mpa": "capacity of the shell (MPa)", "ks_mpa_per_m": "thin-ring stiffness of the shell (MPa/m)",
               "u_stiff_limit_mm": "wall displacement at which a stiff "
               "shell reaches its capacity (mm)", "p_ground_at_stiff_limit_mpa": "ground demand there (MPa)",
               "stiff_shell_fails": "true if a stiff shell reaches its capacity before equilibrium",
               "u_yield_mm": "displacement at which the elements start to yield (mm)",
               "u_close_mm": "displacement at which the elements close (mm)",
               "u_capacity_mm": "displacement at which the closed shell reaches its capacity (mm)",
               "p_eq_mpa": "equilibrium pressure with yielding elements (MPa)",
               "u_eq_mm": "equilibrium wall displacement with yielding elements (mm)",
               "branch": "where equilibrium lies: before_yield, plateau, after_closure, none"})
def support_yielding_shell(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa, us0_mm, t_m, fcc_mpa, ec_gpa,
                           yield_pressure_mpa, shortening_mm, nu_c=0.25, k=1.0):
    """Squeezing ground (Chapter 18): a sprayed shell installed at u_s0 with yielding elements (deformation slots)
    loads elastically to the yield pressure, converges at that pressure over the radial shortening, then stiffens
    again up to its thin-ring capacity sigma_cc t/a. The support line is intersected with the Mohr-Coulomb ground
    reaction curve of Chapter 16 (zero dilation), and the stiff shell without elements is checked for comparison.
    Units: MPa, m, GPa, mm. Circular tunnel in a hydrostatic field (k = 1, Ch 16 sec:analytical-assumptions); the
    tool's own tolerance treats k within 0.75 to 1.25 as hydrostatic at the mean stress p0 and refuses beyond."""
    if abs(k - 1.0) > 0.25:
        raise ToolError(f"the ground reaction curve assumes a hydrostatic field (k = 1); k = {k:g} is outside its "
                        "validity: use a numerical model (Chapter 17)")
    _thin(a_m, t_m)
    g = ccm.Ground(p0_mpa, a_m, nu, em_gpa, phi_deg, c_mpa)
    shell = ccm.support_ring(a_m, t_m, fcc_mpa, ec_gpa, nu_c, "sprayed shell")
    notes = _thin_ring_notes(a_m, t_m, fcc_mpa, ec_gpa, nu_c, shell.psm, shell.ks)
    if yield_pressure_mpa >= shell.psm:
        raise ToolError(f"yield pressure {yield_pressure_mpa:g} MPa is not below the shell capacity "
                        f"{shell.psm:.3g} MPa: the shell would fail before the elements yield")
    ks = shell.ks
    py = yield_pressure_mpa
    u_stiff = us0_mm + shell.usm
    p_dem = _ground_pressure_at(g, u_stiff)
    u_y = us0_mm + py / ks * 1000.0
    u_close = u_y + shortening_mm
    u_cap = u_close + (shell.psm - py) / ks * 1000.0
    if k != 1.0:
        notes.append(f"k = {k:g} treated as hydrostatic at p0 = {p0_mpa:g} MPa (taken as the mean far-field "
                     "stress); the book's ground reaction curve assumes k = 1, so the result is approximate")

    def disp(p):
        return ccm.grc_displacement(g, p)

    if disp(0.0) <= us0_mm:
        branch, p_eq, u_eq = "before_yield", 0.0, disp(0.0)
        notes.append("the ground comes to rest before the shell is loaded")
    elif disp(py) <= u_y:
        p_eq = brentq(lambda p: disp(p) - (us0_mm + p / ks * 1000.0), 0.0, py, xtol=1e-10)
        branch, u_eq = "before_yield", us0_mm + p_eq / ks * 1000.0
    elif disp(py) <= u_close:
        branch, p_eq, u_eq = "plateau", py, disp(py)
    elif disp(shell.psm) <= u_cap:
        p_eq = brentq(lambda p: disp(p) - (u_close + (p - py) / ks * 1000.0), py, shell.psm, xtol=1e-10)
        branch, u_eq = "after_closure", u_close + (p_eq - py) / ks * 1000.0
        notes.append("the elements close before equilibrium; the shell carries load again")
    else:
        branch, p_eq, u_eq = "none", None, None
        notes.append("no equilibrium: after closure the shell reaches its capacity while the ground still demands more")
    stiff_fails = p_dem > shell.psm
    return {"psm_mpa": shell.psm, "ks_mpa_per_m": ks, "u_stiff_limit_mm": u_stiff,
            "p_ground_at_stiff_limit_mpa": p_dem, "stiff_shell_fails": stiff_fails,
            "u_yield_mm": u_y, "u_close_mm": u_close, "u_capacity_mm": u_cap,
            "p_eq_mpa": p_eq, "u_eq_mm": u_eq, "branch": branch, "notes": notes}


# ---------------------------------------------------------------------------
# Judgement: the classifications the chapter teaches
# ---------------------------------------------------------------------------

_ROLES = {
    "grouted_bolt": ("reinforcement", "through its effect on the rock mass: confinement, a raised ground reaction "
                                      "curve, a stabilised block; the tie expression gives a boundary pressure for "
                                      "comparison only"),
    "anchored_bolt": ("reinforcement", "through its effect on the rock mass; the point-anchored tie expression of "
                                       "Appendix D applies to it directly"),
    "friction_bolt": ("reinforcement", "through its effect on the rock mass; soft and tolerant of large deformation"),
    "cable": ("reinforcement", "through its effect on the rock mass, reaching past large blocks"),
    "sprayed_concrete_shell": ("support", "as a structure: its own capacity against the pressure it attracts"),
    "steel_set": ("support", "as a structure: its own capacity against the pressure it attracts"),
    "lattice_girder": ("support", "mainly profile control and immediate support; little added capacity once encased"),
    "concrete_lining": ("support", "as a structure: its own capacity against the pressure it attracts"),
    "mesh": ("retention", "holds loose material between other elements; the attachment to the bolts governs"),
    "strap": ("retention", "holds loose material between other elements"),
}


@tool("support_element_role", chapters="18", book_ref="sec:reinforcement-vs-support",
      summary="Whether an element is reinforcement, support or retention, and how each is analysed",
      params={"element": {"type": "string", "enum": list(_ROLES),
                          "description": "the support or reinforcement element"}},
      returns={"role": "reinforcement, support or retention", "analysis": "how the chapter says it is assessed"})
def support_element_role(element):
    """The three functions of Chapter 18: reinforcement acts within the rock mass and improves its own capacity
    (bolts, cables); support acts on the boundary as a structure carrying the load the ground sheds (sprayed shells,
    steel sets, linings); retention holds loose material between other elements (mesh, straps). Treating grouted
    bolts as a boundary pressure uses the wrong model."""
    role, how = _ROLES[element]
    return {"role": role, "analysis": how}


_COUPLING = {
    "fully_grouted_rebar": "continuously_mechanically_coupled",
    "resin_anchored_bar": "continuously_mechanically_coupled",
    "split_set": "continuously_frictionally_coupled",
    "expandable_friction_bolt": "continuously_frictionally_coupled",
    "expansion_shell_anchor": "discretely_mechanically_coupled",
    "end_anchored_cable": "discretely_mechanically_coupled",
}
_COUPLING_NOTES = {
    "continuously_mechanically_coupled": ("stiff", "develops load locally wherever the rock moves; effective across "
                                                   "a joint opening anywhere along the bar; tolerant of losing one "
                                                   "section"),
    "discretely_mechanically_coupled": ("intermediate", "develops load only through displacement between its anchor "
                                                        "points; softer, and relies on the anchor remaining sound"),
    "continuously_frictionally_coupled": ("soft", "the softest and most forgiving of large deformation, at modest "
                                                  "capacity; suited to squeezing and burst-prone ground"),
}


@tool("bolt_load_transfer_class", chapters="18", book_ref="sec:bolt-types",
      summary="Load-transfer class of a reinforcement element (Windsor and Thompson) and its relative stiffness",
      params={"element": {"type": "string", "enum": list(_COUPLING), "description": "the reinforcement element"}},
      returns={"load_transfer_class": "continuously_mechanically_coupled, continuously_frictionally_coupled or "
               "discretely_mechanically_coupled", "relative_stiffness": "stiff, intermediate or soft",
               "behaviour": "what the class implies"})
def bolt_load_transfer_class(element):
    """Windsor and Thompson (1993) classification used in Chapter 18, by how load passes from rock to element:
    continuously mechanically coupled (grouted rebar, resin-anchored bar) are stiff; discretely mechanically coupled
    (expansion-shell anchors, end-anchored cables) are softer and rely on the anchor; continuously frictionally
    coupled (split sets, expandable friction bolts) are the softest and most forgiving of large deformation."""
    cls = _COUPLING[element]
    stiff, behaviour = _COUPLING_NOTES[cls]
    return {"load_transfer_class": cls, "relative_stiffness": stiff, "behaviour": behaviour}


@tool("bolt_design_basis", chapters="18", book_ref="sec:design-mechanism",
      summary="Bolting design route for the governing mechanism and the dimension that sets bolt length",
      params={"mechanism": {"type": "string", "enum": ["structurally_controlled", "stress_induced"],
                            "description": "governing failure mechanism"},
              "yield_zone_depth_m": {"type": "number", "minimum": 0, "default": None,
                                     "description": "depth of the computed yield zone beyond the wall (m)"},
              "block_dimension_m": {"type": "number", "minimum": 0, "default": None,
                                    "description": "critical block dimension normal to the wall, e.g. wedge apex "
                                                   "height (m)"}},
      returns={"analysis": "discrete or continuum", "approach": "what the calculation is",
               "governing_dimension_m": "larger of the given yield depth and block dimension (m); bolts must "
                                        "anchor beyond it"})
def bolt_design_basis(mechanism, yield_zone_depth_m=None, block_dimension_m=None):
    """Chapter 18: for structurally controlled failure the calculation is discrete (limit equilibrium of the
    identified block, bolt orientation set by the sliding plane); for stress-induced failure it is continuum
    (systematic bolting supplying modest confinement, anchored beyond the yield zone, appearing as a raised ground
    reaction curve). Pattern length is set from the larger of the yield zone depth and the critical block dimension,
    plus anchorage beyond it."""
    if mechanism == "structurally_controlled":
        out = {"analysis": "discrete", "approach": "limit equilibrium of the block; bolt force to a target factor of "
               "safety; orientation set by the sliding plane, not the excavation surface"}
    else:
        out = {"analysis": "continuum", "approach": "systematic pattern bolting supplying modest confinement, "
               "extending beyond the yield zone; effect appears as a raised ground reaction curve"}
    dims = [d for d in (yield_zone_depth_m, block_dimension_m) if d is not None]
    out["governing_dimension_m"] = max(dims) if dims else None
    out["notes"] = ["bolts must anchor beyond the governing dimension; empirical charts (Chapter 15) remain the "
                    "starting point"]
    return out
