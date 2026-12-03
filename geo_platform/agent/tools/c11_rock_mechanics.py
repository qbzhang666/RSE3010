"""Chapter 11: stress, strain and intact rock behaviour.

In-situ stress from depth and stress ratio (the demand), the Mohr-Coulomb and intact Hoek-Brown criteria (the
capacity), tensile strength from Hoek-Brown, Hoek-Martin and Griffith, and the conversion of the intact Hoek-Brown
envelope to equivalent Mohr-Coulomb parameters over a stated fitting range (Methods 1 and 2 of
sec:hb-to-mc-intact). Wraps geo_platform.rock, the code the companion application and the book's figures (f4.py)
use, so the tools, the application and the printed tables share one implementation.
"""

from __future__ import annotations

import math

import numpy as np

from ... import rock
from ..core import ToolError, tool

# Table tab:mi_values of Chapter 11 (typical value and +/- range), then Table tab:mi of Appendix E (value only).
_MI_CH11 = {"granite": (32, 3), "sandstone": (17, 4), "siltstone": (7, 2), "mudstone": (4, 2), "shale": (6, 2),
            "limestone_crystalline": (12, 3), "marble": (9, 3), "quartzite": (20, 3)}
_MI_APPX = {"granodiorite": 29, "diorite": 25, "gabbro": 27, "basalt": 25, "rhyolite": 25, "andesite": 25,
            "gneiss": 28, "schist": 12, "phyllite": 7, "amphibolite": 26, "claystone": 4, "greywacke": 18,
            "limestone_micritic": 9, "dolomite": 9, "slate": 7, "chalk": 7}

SCI = {"sigma_ci_mpa": {"type": "number", "exclusiveMinimum": 0,
                        "description": "uniaxial compressive strength of the INTACT rock sigma_ci (MPa), not kPa"}}
MI = {"mi": {"type": "number", "exclusiveMinimum": 0, "maximum": 50,
             "description": "Hoek-Brown material constant m_i of the intact rock (-); not m_b of the rock mass"}}
DEPTH = {
    "depth_m": {"type": "number", "exclusiveMinimum": 0, "description": "depth below ground surface z (m), not km"},
    "k": {"type": "number", "exclusiveMinimum": 0,
          "description": "ratio of the (maximum) horizontal to the vertical in-situ stress, sigma_h,k = k sigma_v (-)"},
    "gamma_kn_m3": {"type": "number", "minimum": 10, "maximum": 35, "default": 27.0,
                    "description": "unit weight of the overburden (kN/m3), NOT the density in kg/m3 "
                                   "(2700 kg/m3 is 26.5 kN/m3); the chapter's examples take 27"},
}
FIT_OUT = {"phi_m1_deg": "friction angle, Method 1 Mohr-circle regression (deg)",
           "c_m1_mpa": "cohesion, Method 1 (MPa)", "a_m1_mpa": "intercept A of R = A + B C (MPa)",
           "b_m1": "gradient B of R = A + B C (-)",
           "phi_m2_deg": "friction angle, Method 2 regression of sigma_1 on sigma_3 (deg)",
           "c_m2_mpa": "cohesion, Method 2 (MPa)", "a_fit_mpa": "intercept a_fit of sigma_1 = a + b sigma_3 (MPa)",
           "b_fit": "gradient b_fit = k_phi of the fitted line (-)",
           "r2_m1": "coefficient of determination of the Method 1 regression (-)",
           "r2_m2": "coefficient of determination of the Method 2 regression (-)",
           "sigma_t_fit_mpa": "tensile strength implied by the Method 2 pair (MPa, negative)"}


def _fit(s3, s1) -> dict:
    """Methods 1 and 2 of sec:hb-to-mc-intact on (sigma_3, sigma_1) pairs."""
    s3, s1 = np.asarray(s3, float), np.asarray(s1, float)
    if np.ptp(s3) <= 0:
        raise ToolError("all sigma_3 values are equal: a line cannot be fitted; give points over a range of confinement")
    C, R = (s1 + s3) / 2, (s1 - s3) / 2
    B, A = np.polyfit(C, R, 1)
    b, a = np.polyfit(s3, s1, 1)
    if not 0 < B < 1 or b <= 1:
        raise ToolError(f"the fitted gradient (B = {B:.3f}, b_fit = {b:.3f}) gives no friction angle between 0 and "
                        "90 degrees: the points do not describe a frictional envelope (check units and the order of "
                        "sigma_1 and sigma_3)")
    m1, m2 = rock.fit_mohr_circles(s3, s1), rock.fit_principal_line(s3, s1)
    notes = []
    if abs(m1.phi_deg - m2.phi_deg) > 1.0:
        notes.append(f"Methods 1 and 2 differ by {abs(m1.phi_deg - m2.phi_deg):.1f} deg; on the same points a large "
                     "difference usually indicates an arithmetic or unit error")
    return {"phi_m1_deg": m1.phi_deg, "c_m1_mpa": m1.c, "a_m1_mpa": m1.intercept, "b_m1": m1.slope,
            "r2_m1": m1.r2, "phi_m2_deg": m2.phi_deg, "c_m2_mpa": m2.c, "a_fit_mpa": m2.intercept,
            "b_fit": m2.slope, "r2_m2": m2.r2, "sigma_t_fit_mpa": rock.mc_tension(m2.c, m2.phi_deg),
            "notes": notes}


def _hb_check(sigma_ci_mpa, mi, sigma3_mpa):
    st = rock.hb_intact_tension(sigma_ci_mpa, mi)
    if sigma3_mpa < st - 1e-9:
        raise ToolError(f"sigma_3 = {sigma3_mpa:g} MPa lies below the Hoek-Brown tensile strength {st:.2f} MPa: the "
                        "rock has already failed in tension and the criterion has no sigma_1 there")
    return st


def _insitu(depth_m, k, gamma_kn_m3):
    """In-situ stresses and a note when gamma lies outside the 22-30 kN/m3 of rock (Ch 11, Appendix E)."""
    notes = []
    if not 22 <= gamma_kn_m3 <= 30:
        notes.append(f"unit weight {gamma_kn_m3:g} kN/m3 is outside the 22-30 kN/m3 range of rock (Appendix E); "
                     "acceptable for a soil overburden, otherwise check for a unit error")
    return rock.insitu_stresses(depth_m, k, gamma_kn_m3), notes


# ---------------------------------------------------------------------------
# Demand: in-situ stress with depth
# ---------------------------------------------------------------------------


@tool("intact_stress_demand", chapters="11", book_ref="sec:stress-and-the-in-situ-stress-field",
      summary="In-situ stresses from depth and stress ratio: sigma_v, sigma_h, ranked principal stresses, fitting limit, regime",
      params={**DEPTH,
              "k_h": {"type": "number", "exclusiveMinimum": 0, "default": None,
                      "description": "optional ratio of the MINIMUM horizontal stress sigma_h/sigma_v; give it only "
                                     "for the three-stress ranking (k is then k_H); must not exceed k"},
              "nu": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5, "default": None,
                     "description": "optional Poisson's ratio, to compare k with the elastic lower bound nu/(1-nu)"}},
      returns={"sigma_v_mpa": "vertical stress gamma z (MPa)",
               "sigma_h_mpa": "horizontal stress k sigma_v (MPa); with k_h given this is the MAXIMUM horizontal "
                              "stress sigma_H",
               "sigma_hmin_mpa": "minimum horizontal stress k_h sigma_v, if k_h given (MPa)",
               "sigma1_is_mpa": "major in-situ principal stress (MPa)",
               "sigma2_is_mpa": "intermediate in-situ principal stress, if k_h given (MPa)",
               "sigma3_is_mpa": "minor in-situ principal stress (MPa)",
               "sigma3_fit_max_mpa": "upper fitting limit for the Hoek-Brown to Mohr-Coulomb conversion (MPa)",
               "sigma1_direction": "vertical, horizontal or equal", "regime": "normal, strike_slip or reverse "
               "faulting (only with k_h)", "k_elastic": "elastic lower bound nu/(1-nu), if nu given (-)"})
def intact_stress_demand(depth_m, k, gamma_kn_m3=27.0, k_h=None, nu=None):
    """In-situ stress as the demand (Chapter 11): sigma_v = gamma z (gamma in kN/m3, so 27 kN/m3 = 0.027 MPa/m),
    sigma_h,k = k sigma_v; the stresses are ranked to give sigma_1^IS and sigma_3^IS (sigma_1 is not assumed
    vertical), and the fitting limit for the conversion to Mohr-Coulomb is sigma_3,fit,max = max(sigma_v, sigma_h,k).
    With k_h as well, sigma_H = k sigma_v and sigma_h = k_h sigma_v are ranked into sigma_1, sigma_2, sigma_3 and the
    faulting regime of Table tab:stress_regimes is returned. Units: m, kN/m3, MPa."""
    ins, notes = _insitu(depth_m, k, gamma_kn_m3)
    sv, sh = ins.sigma_v, ins.sigma_h
    out = {"sigma_v_mpa": sv, "sigma_h_mpa": sh, "notes": notes}
    if k_h is None:
        out.update(sigma1_is_mpa=ins.sigma_1, sigma3_is_mpa=ins.sigma_3, sigma3_fit_max_mpa=ins.sigma3_fit_max)
    else:
        if k_h > k:
            raise ToolError(f"k_h = {k_h:g} exceeds k = {k:g}: k is the ratio of the MAXIMUM horizontal stress and "
                            "sigma_H >= sigma_h by definition; swap them or check the data")
        shmin = k_h * sv
        s = sorted((sv, sh, shmin), reverse=True)
        if sv >= sh:
            regime = "normal"
        elif sv >= shmin:
            regime = "strike_slip"
        else:
            regime = "reverse"
        if min(abs(sv - sh), abs(sv - shmin)) < 1e-9:
            out["notes"].append("sigma_v equals a horizontal stress: the regime lies on a boundary between two cases")
        out.update(sigma_hmin_mpa=shmin, sigma1_is_mpa=s[0], sigma2_is_mpa=s[1], sigma3_is_mpa=s[2],
                   sigma3_fit_max_mpa=s[0], regime=regime)
        out["notes"].append("three-stress ranking: the fitting limit is taken as sigma_1^IS, as in the two-stress case")
    out["sigma1_direction"] = "equal" if abs(sh - sv) < 1e-12 else ("horizontal" if sh > sv else "vertical")
    if nu is not None:
        ke = nu / (1 - nu)
        out["k_elastic"] = ke
        if k < ke:
            out["notes"].append(f"k = {k:g} is below the elastic lower bound nu/(1-nu) = {ke:.2f}; check the ratio")
    return out


@tool("intact_elastic_constants", chapters=["11", "E"], book_ref="sec:constitutive-relations",
      summary="Isotropic elastic constants: shear and bulk modulus, elastic stress ratio nu/(1-nu), modulus ratio",
      params={"e_gpa": {"type": "number", "exclusiveMinimum": 0, "description": "Young's modulus E (GPa)"},
              "nu": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "description": "Poisson's ratio (-)"},
              "sigma_ci_mpa": {**SCI["sigma_ci_mpa"], "default": None,
                               "description": "optional intact UCS (MPa) for the modulus ratio E_i/sigma_ci"},
              "sigma_xx_mpa": {"type": "number", "default": None,
                               "description": "optional in-plane stress (MPa) for the plane-strain sigma_zz"},
              "sigma_yy_mpa": {"type": "number", "default": None,
                               "description": "optional in-plane stress (MPa) for the plane-strain sigma_zz"}},
      returns={"shear_modulus_gpa": "G = E/[2(1+nu)] (GPa)", "bulk_modulus_gpa": "K = E/[3(1-2nu)] (GPa)",
               "k_elastic": "lateral stress ratio under gravity with no lateral strain, nu/(1-nu) (-)",
               "modulus_ratio": "E_i/sigma_ci with both in MPa (-)",
               "sigma_zz_mpa": "plane-strain out-of-plane stress nu(sigma_xx + sigma_yy) (MPa)"})
def intact_elastic_constants(e_gpa, nu, sigma_ci_mpa=None, sigma_xx_mpa=None, sigma_yy_mpa=None):
    """Linear isotropic elasticity (Chapter 11): G = E/[2(1+nu)], K = E/[3(1-2nu)], the elastic stress ratio
    k = nu/(1-nu) (a lower bound to the in-situ ratio), the modulus ratio MR = E_i/sigma_ci (Appendix E), and under
    plane strain sigma_zz = nu(sigma_xx + sigma_yy). Isotropic only: bedded or foliated rock needs five constants."""
    out = {"shear_modulus_gpa": e_gpa / (2 * (1 + nu)), "bulk_modulus_gpa": e_gpa / (3 * (1 - 2 * nu)),
           "k_elastic": nu / (1 - nu), "notes": []}
    if sigma_ci_mpa is not None:
        out["modulus_ratio"] = e_gpa * 1000 / sigma_ci_mpa
        out["notes"].append("compare with the ranges by rock type in Appendix E (roughly 200-400 shale and mudstone, "
                            "230-250 sandstone, 280-670 limestone, 280-400 granite and gneiss)")
        if not 100 <= out["modulus_ratio"] <= 1000:
            out["notes"].append("modulus ratio outside 100-1000 (a coarse unit check, not a book range); check the "
                                "units of E (GPa) and sigma_ci (MPa)")
    if (sigma_xx_mpa is None) != (sigma_yy_mpa is None):
        raise ToolError("the plane-strain sigma_zz needs both sigma_xx_mpa and sigma_yy_mpa")
    if sigma_xx_mpa is not None:
        out["sigma_zz_mpa"] = nu * (sigma_xx_mpa + sigma_yy_mpa)
    return out


# ---------------------------------------------------------------------------
# Capacity: Mohr-Coulomb, Hoek-Brown, tension, Griffith
# ---------------------------------------------------------------------------


@tool("mohr_coulomb_strength", chapters="11", book_ref="sec:mohr-coulomb-criterion",
      summary="Mohr-Coulomb strength from c and phi: sigma_c, k_phi, sigma_1 at failure, tensile strength, failure plane angle",
      params={"c_mpa": {"type": "number", "minimum": 0, "description": "cohesion c (MPa)"},
              "phi_deg": {"type": "number", "minimum": 0, "exclusiveMaximum": 90,
                          "description": "friction angle phi (DEGREES, not radians)"},
              "sigma3_mpa": {"type": "number", "default": 0.0,
                             "description": "confining (minor principal) stress sigma_3 (MPa), compression positive"},
              "sigma1_demand_mpa": {"type": "number", "default": None,
                                    "description": "optional applied major principal stress (MPa) to compare"}},
      returns={"sigma_c_mpa": "uniaxial compressive strength 2c cos phi/(1 - sin phi) (MPa)",
               "k_phi": "(1 + sin phi)/(1 - sin phi) (-)", "sigma1_f_mpa": "sigma_1 at failure at sigma_3 (MPa)",
               "sigma_t_mpa": "uniaxial tensile strength (MPa, negative)",
               "theta_deg": "failure plane angle to the sigma_3 direction, 45 + phi/2 (deg)",
               "plane_to_sigma1_deg": "failure plane angle to the sigma_1 direction, 45 - phi/2 (deg)",
               "two_theta_deg": "tangent point on the Mohr circle from the sigma_1 end, 90 + phi (deg)",
               "centre_mpa": "centre C of the failure circle (MPa)", "radius_mpa": "radius R of the failure circle (MPa)",
               "capacity_over_demand": "sigma_1f/sigma_1 demand, if given (-)"})
def mohr_coulomb_strength(c_mpa, phi_deg, sigma3_mpa=0.0, sigma1_demand_mpa=None):
    """Mohr-Coulomb criterion (Chapter 11), compression positive: tau = c + sigma_n tan phi, or
    sigma_1 = sigma_c + k_phi sigma_3 with sigma_c = 2c cos phi/(1 - sin phi), k_phi = (1 + sin phi)/(1 - sin phi);
    tensile strength sigma_t = -2c cos phi/(1 + sin phi); failure plane at 45 + phi/2 to the sigma_3 direction.
    Linear: the parameters hold only over the stress range they were derived from, and extended into tension the
    criterion overstates the tensile strength. Units: MPa, degrees."""
    sc, kp, st = rock.mc_ucs(c_mpa, phi_deg), rock.mc_k_phi(phi_deg), rock.mc_tension(c_mpa, phi_deg)
    if sigma3_mpa < st - 1e-9:
        raise ToolError(f"sigma_3 = {sigma3_mpa:g} MPa is below the Mohr-Coulomb tensile strength {st:.2f} MPa: "
                        "tensile failure governs and the shear criterion does not apply")
    s1 = sc + kp * sigma3_mpa
    out = {"sigma_c_mpa": sc, "k_phi": kp, "sigma1_f_mpa": s1, "sigma_t_mpa": st,
           "theta_deg": 45 + phi_deg / 2, "plane_to_sigma1_deg": 45 - phi_deg / 2, "two_theta_deg": 90 + phi_deg,
           "centre_mpa": (s1 + sigma3_mpa) / 2, "radius_mpa": (s1 - sigma3_mpa) / 2, "notes": []}
    if sigma3_mpa < 0:
        out["notes"].append("sigma_3 in tension: Mohr-Coulomb often overestimates the tensile strength")
    if sigma1_demand_mpa is not None:
        if sigma1_demand_mpa < sigma3_mpa:
            raise ToolError("the applied sigma_1 is smaller than sigma_3: the principal stresses are in the wrong order")
        out["capacity_over_demand"] = s1 / sigma1_demand_mpa if sigma1_demand_mpa > 0 else None
    return out


@tool("mohr_circle_plane_stress", chapters="11", book_ref="sec:inelastic-behaviour-and-graphical-methods",
      summary="Normal and shear stress on a plane (e.g. a joint) from sigma_1, sigma_3 by the Mohr circle; optional slip check",
      params={"sigma1_mpa": {"type": "number", "description": "major principal stress sigma_1 (MPa), compression positive"},
              "sigma3_mpa": {"type": "number", "description": "minor principal stress sigma_3 (MPa), compression positive"},
              "theta_deg": {"type": "number", "minimum": 0, "maximum": 180,
                            "description": "angle between the plane's NORMAL and the sigma_1 direction (deg), equal to "
                                           "the plane's angle to the sigma_3 direction (the book's theta); with sigma_1 "
                                           "vertical it is the dip of the plane. Not the angle of the plane to sigma_1"},
              "joint_c_mpa": {"type": "number", "minimum": 0, "default": None,
                              "description": "optional cohesion of the plane (MPa) for the slip check"},
              "joint_phi_deg": {"type": "number", "minimum": 0, "exclusiveMaximum": 90, "default": None,
                                "description": "optional friction angle of the plane (DEGREES) for the slip check"}},
      returns={"sigma_n_mpa": "normal stress on the plane C + R cos 2theta (MPa)",
               "tau_mpa": "shear stress magnitude on the plane R |sin 2theta| (MPa)",
               "centre_mpa": "centre C = (sigma_1 + sigma_3)/2 (MPa)", "radius_mpa": "radius R = (sigma_1 - sigma_3)/2 (MPa)",
               "tau_strength_mpa": "shear strength c + sigma_n tan phi, if c and phi given (MPa)",
               "strength_over_stress": "tau_strength / tau, if c and phi given (-)",
               "slips": "true if the shear stress reaches the shear strength, if c and phi given"})
def mohr_circle_plane_stress(sigma1_mpa, sigma3_mpa, theta_deg, joint_c_mpa=None, joint_phi_deg=None):
    """Stress on a plane from the Mohr circle (Chapter 11): centre C = (sigma_1 + sigma_3)/2, radius
    R = (sigma_1 - sigma_3)/2, and the plane whose normal lies at theta to sigma_1 plots at 2theta from the sigma_1
    end: sigma_n = C + R cos 2theta, tau = R sin 2theta. Two-dimensional (sigma_2 ignored). With the plane's c and phi
    the shear strength c + sigma_n tan phi is compared with tau (joint strength itself is Chapter 9). Units: MPa, deg."""
    if sigma1_mpa < sigma3_mpa:
        raise ToolError("sigma_1 is smaller than sigma_3: the principal stresses are in the wrong order")
    C, R = (sigma1_mpa + sigma3_mpa) / 2, (sigma1_mpa - sigma3_mpa) / 2
    t2 = math.radians(2 * theta_deg)
    sn, tau = C + R * math.cos(t2), abs(R * math.sin(t2))
    out = {"sigma_n_mpa": sn, "tau_mpa": tau, "centre_mpa": C, "radius_mpa": R, "notes": []}
    if (joint_c_mpa is None) != (joint_phi_deg is None):
        raise ToolError("the slip check needs both joint_c_mpa and joint_phi_deg")
    if joint_c_mpa is not None:
        if sn < 0:
            out["notes"].append("the plane is in tension: it opens rather than slides, and c + sigma_n tan phi "
                                "does not apply")
        ts = joint_c_mpa + sn * math.tan(math.radians(joint_phi_deg))
        out.update(tau_strength_mpa=ts, strength_over_stress=ts / tau if tau > 0 else None, slips=bool(tau >= ts))
    return out


@tool("hoek_brown_intact_strength", chapters="11", book_ref="sec:hoek-brown-intact",
      summary="Intact Hoek-Brown strength: sigma_1 at failure at a confining stress, tensile strength, capacity/demand",
      params={**SCI, **MI,
              "sigma3_mpa": {"type": "number",
                             "description": "confining stress sigma_3 applied in the criterion (MPa), compression "
                                            "positive; for an in-situ check this is sigma_3^IS"},
              "sigma1_demand_mpa": {"type": "number", "default": None,
                                    "description": "optional major in-situ principal stress sigma_1^IS (MPa) to "
                                                   "compare with the capacity"}},
      returns={"sigma1_f_mpa": "major principal stress at failure (MPa)",
               "sigma_t_mpa": "Hoek-Brown tensile strength (MPa, negative)",
               "sigma3_over_sci": "confinement ratio sigma_3/sigma_ci (-)",
               "capacity_over_demand": "sigma_1f/sigma_1^IS, if the demand is given (-)"})
def hoek_brown_intact_strength(sigma_ci_mpa, mi, sigma3_mpa, sigma1_demand_mpa=None):
    """Intact Hoek-Brown criterion (Chapter 11): sigma_1f = sigma_3 + sigma_ci (m_i sigma_3/sigma_ci + 1)^0.5,
    and sigma_t = (sigma_ci/2)(m_i - sqrt(m_i^2 + 4)). For intact laboratory-scale rock only (s = 1, a = 0.5); the
    rock mass needs the generalised criterion with GSI and D (Chapter 12). The capacity sigma_1f is not the in-situ
    sigma_1^IS: give the demand to get their ratio. Units: MPa."""
    st = _hb_check(sigma_ci_mpa, mi, sigma3_mpa)
    s1 = float(rock.hb_sigma1(sigma3_mpa, sigma_ci_mpa, mi))
    out = {"sigma1_f_mpa": s1, "sigma_t_mpa": st, "sigma3_over_sci": sigma3_mpa / sigma_ci_mpa, "notes": []}
    hm = rock.hoek_martin_tension(sigma_ci_mpa, mi)
    if sigma3_mpa < hm:
        out["notes"].append(f"sigma_3 lies beyond the Hoek-Martin tensile cut-off {hm:.2f} MPa "
                            "(sec:griffith-tensile-cutoff); tensile failure is likely before the Hoek-Brown envelope "
                            "is reached")
    if sigma1_demand_mpa is not None:
        if sigma1_demand_mpa < sigma3_mpa:
            raise ToolError("the demand sigma_1^IS is smaller than sigma_3: the principal stresses are in the wrong order")
        out["capacity_over_demand"] = s1 / sigma1_demand_mpa if sigma1_demand_mpa > 0 else None
        if s1 < sigma1_demand_mpa:
            out["notes"].append("the demand exceeds the intact capacity")
        out["notes"].append("the margin belongs to the intact material; the rock mass is much weaker (Chapter 12)")
    if mi < 2 or mi > 35:
        out["notes"].append(f"m_i = {mi:g} lies outside the tabulated range (about 2 to 35)")
    return out


@tool("hoek_brown_intact_mi", chapters=["11", "E"], book_ref="tab:mi_values",
      summary="Typical Hoek-Brown m_i of an intact rock type, with the range where Chapter 11 tabulates it",
      params={"rock_type": {"type": "string", "enum": sorted(list(_MI_CH11) + list(_MI_APPX)),
                            "description": "rock type; limestone is split into crystalline and micritic"}},
      returns={"mi": "typical m_i (-)", "mi_low": "lower end of the range, if tabulated (-)",
               "mi_high": "upper end of the range, if tabulated (-)", "table": "the book table used"})
def hoek_brown_intact_mi(rock_type):
    """Typical m_i (Chapter 11 Table tab:mi_values, with +/- range; other rocks from Appendix E Table tab:mi).
    A value supplied by the project takes precedence over the tabulated one; values are approximate to a few units."""
    if rock_type in _MI_CH11:
        v, d = _MI_CH11[rock_type]
        return {"mi": v, "mi_low": v - d, "mi_high": v + d, "table": "tab:mi_values",
                "notes": ["a project-supplied m_i takes precedence over the tabulated value"]}
    return {"mi": _MI_APPX[rock_type], "mi_low": None, "mi_high": None, "table": "tab:mi",
            "notes": ["a project-supplied m_i takes precedence; values are uncertain by a few units"]}


@tool("tensile_strength_estimates", chapters="11", book_ref="sec:griffith-tensile-cutoff",
      summary="Tensile strength of intact rock from Hoek-Brown, the Hoek-Martin cut-off and Griffith, against a lab value",
      params={**SCI, **MI,
              "sigma_t_lab_mpa": {"type": "number", "default": None,
                                  "description": "optional laboratory tensile strength (MPa); tension is negative in "
                                                 "the book's convention, a positive value is read as a magnitude"}},
      returns={"sigma_t_hb_mpa": "Hoek-Brown (sigma_ci/2)(m_i - sqrt(m_i^2+4)) (MPa, negative)",
               "sigma_t_hm_mpa": "Hoek-Martin -sigma_ci/(8.62 + 0.7 m_i) (MPa, negative)",
               "hm_ratio": "sigma_ci/|sigma_t| = 8.62 + 0.7 m_i (-)",
               "sigma_t_griffith_mpa": "Griffith -sigma_ci/8 (MPa, negative)",
               "hm_over_hb": "|sigma_t,HM|/|sigma_t,HB| (-)",
               "sigma_t_governing_mpa": "the laboratory value when given, which governs (MPa)",
               "lab_over_hb": "laboratory / Hoek-Brown tensile strength, if the lab value is given (-)",
               "lab_over_hm": "laboratory / Hoek-Martin tensile strength, if the lab value is given (-)",
               "closest_to_lab": "hoek_brown or hoek_martin, whichever is closer to the lab value"})
def tensile_strength_estimates(sigma_ci_mpa, mi, sigma_t_lab_mpa=None):
    """Three estimates of intact tensile strength (Chapter 11), compression positive so tension is negative:
    Hoek-Brown sigma_t = (sigma_ci/2)(m_i - sqrt(m_i^2 + 4)); Hoek and Martin (2014) sigma_ci/|sigma_t| =
    8.62 + 0.7 m_i; Griffith sigma_c = 8|sigma_t| (a conceptual ratio, lower than usually measured). Where tensile
    failure matters the measured value governs and the expressions are checks on it. Units: MPa."""
    hb, hm = rock.hb_intact_tension(sigma_ci_mpa, mi), rock.hoek_martin_tension(sigma_ci_mpa, mi)
    out = {"sigma_t_hb_mpa": hb, "sigma_t_hm_mpa": hm, "hm_ratio": 8.62 + 0.7 * mi,
           "sigma_t_griffith_mpa": -sigma_ci_mpa / 8, "hm_over_hb": hm / hb, "notes": []}
    if sigma_t_lab_mpa is not None:
        lab = -abs(sigma_t_lab_mpa)
        if sigma_t_lab_mpa > 0:
            out["notes"].append("positive laboratory value read as a tensile magnitude")
        if lab == 0:
            raise ToolError("a laboratory tensile strength of zero is not a test result")
        out.update(sigma_t_governing_mpa=lab, lab_over_hb=lab / hb, lab_over_hm=lab / hm,
                   closest_to_lab="hoek_brown" if abs(hb - lab) <= abs(hm - lab) else "hoek_martin")
        out["notes"].append("where tensile failure matters the measured value governs")
    else:
        out["notes"].append("no laboratory value: the two expressions differ, and a measured value should govern")
    return out


@tool("intact_griffith_strength", chapters="11", book_ref="sec:griffith-tensile-cutoff",
      summary="Griffith criterion for compressive stress states: sigma_c = 8|sigma_t| and sigma_1 at a confining stress",
      params={"sigma_c_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                              "description": "uniaxial compressive strength (MPa); give this OR sigma_t_mpa"},
              "sigma_t_mpa": {"type": "number", "default": None,
                              "description": "tensile strength (MPa, negative or as a magnitude); give this OR sigma_c_mpa"},
              "sigma3_mpa": {"type": "number", "default": 0.0, "description": "confining stress sigma_3 (MPa)"}},
      returns={"sigma_t_mpa": "tensile strength (MPa, negative)", "sigma_c_mpa": "uniaxial compressive strength (MPa)",
               "sigma1_f_mpa": "sigma_1 at failure from (sigma_1 - sigma_3)^2 = 8|sigma_t|(sigma_1 + sigma_3) (MPa)"})
def intact_griffith_strength(sigma_c_mpa=None, sigma_t_mpa=None, sigma3_mpa=0.0):
    """Griffith theory (Chapter 11) for compressive stress states: (sigma_1 - sigma_3)^2 = 8|sigma_t|(sigma_1 +
    sigma_3), so sigma_c = 8|sigma_t|; Mohr envelope tau^2 = 4|sigma_t|(sigma_n + |sigma_t|). Conceptual: it explains
    the low tensile strength of brittle rock, but the ratio of 8 is lower than usually measured. Give sigma_c or
    sigma_t, not both. Units: MPa."""
    if (sigma_c_mpa is None) == (sigma_t_mpa is None):
        raise ToolError("give exactly one of sigma_c_mpa and sigma_t_mpa: Griffith ties them by sigma_c = 8|sigma_t|")
    T = sigma_c_mpa / 8 if sigma_c_mpa is not None else abs(sigma_t_mpa)
    if T <= 0:
        raise ToolError("the tensile strength must be non-zero")
    if sigma3_mpa < -T - 1e-9:
        raise ToolError(f"sigma_3 = {sigma3_mpa:g} MPa is below the tensile strength -{T:.2f} MPa: the rock has failed "
                        "in tension and the compressive form of the criterion does not apply")
    s1 = sigma3_mpa + 4 * T + 4 * math.sqrt(T * (T + sigma3_mpa))
    notes = ["the Griffith ratio sigma_c/|sigma_t| = 8 is lower than ordinarily measured"]
    if sigma3_mpa < 0:
        notes.append("tensile sigma_3: beyond the compressive stress states for which the book states the criterion")
    return {"sigma_t_mpa": -T, "sigma_c_mpa": 8 * T, "sigma1_f_mpa": s1, "notes": notes}


# ---------------------------------------------------------------------------
# Equivalent Mohr-Coulomb parameters
# ---------------------------------------------------------------------------


@tool("mohr_coulomb_fit_points", chapters="11", book_ref="sec:hb-to-mc-intact",
      summary="Fit c and phi to (sigma_3, sigma_1) failure pairs by Mohr-circle regression and by sigma_1-sigma_3 regression",
      params={"sigma3_mpa": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 60,
                             "description": "confining stresses sigma_3 of the failure points (MPa)"},
              "sigma1_mpa": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 60,
                             "description": "major principal stresses at failure, same order (MPa)"}},
      returns={**FIT_OUT, "sigma3_range_mpa": "[min, max] of the sigma_3 values, the range the pair holds over (MPa)"})
def mohr_coulomb_fit_points(sigma3_mpa, sigma1_mpa):
    """Equivalent Mohr-Coulomb parameters from failure points (Chapter 11). Method 1: circles C = (s1+s3)/2,
    R = (s1-s3)/2, regression R = A + B C, phi = asin B, c = A/cos phi. Method 2: sigma_1 = a_fit + b_fit sigma_3,
    sin phi = (b-1)/(b+1), c = a_fit (1 - sin phi)/(2 cos phi). The pair holds only over the range of the points.
    Units: MPa, degrees."""
    if len(sigma3_mpa) != len(sigma1_mpa):
        raise ToolError(f"{len(sigma3_mpa)} sigma_3 values but {len(sigma1_mpa)} sigma_1 values: give pairs")
    if any(a < b for a, b in zip(sigma1_mpa, sigma3_mpa)):
        raise ToolError("a point has sigma_1 < sigma_3: the principal stresses are in the wrong order")
    out = _fit(sigma3_mpa, sigma1_mpa)
    out["sigma3_range_mpa"] = [min(sigma3_mpa), max(sigma3_mpa)]
    return out


@tool("hoek_brown_intact_to_mohr_coulomb", chapters="11", book_ref="sec:hb-to-mc-intact",
      summary="Equivalent c and phi of the intact Hoek-Brown envelope over 0 <= sigma_3 <= sigma_3,fit,max (Methods 1 and 2)",
      params={**SCI, **MI,
              "sigma3_fit_max_mpa": {"type": "number", "exclusiveMinimum": 0,
                                     "description": "upper limit of the fitting range sigma_3,fit,max (MPa); the "
                                                    "chapter takes max(sigma_v, sigma_h,k) of the project"},
              "n_points": {"type": "integer", "minimum": 3, "maximum": 60, "default": 6,
                           "description": "number of evenly spaced sigma_3 values from 0 to the limit (the book uses 6)"}},
      returns={**FIT_OUT, "sigma3_points_mpa": "the generated sigma_3 values (MPa)",
               "sigma1_points_mpa": "the Hoek-Brown sigma_1 at each (MPa)",
               "a_fit_over_sci": "intercept a_fit / sigma_ci (-)"})
def hoek_brown_intact_to_mohr_coulomb(sigma_ci_mpa, mi, sigma3_fit_max_mpa, n_points=6):
    """Conversion of the intact Hoek-Brown envelope to equivalent Mohr-Coulomb c and phi (Chapter 11): n evenly
    spaced sigma_3 from 0 to sigma_3,fit,max, sigma_1 from the intact criterion, then Method 1 (Mohr circles) and
    Method 2 (sigma_1 on sigma_3). A narrower range gives a higher phi and a lower c; the pair is meaningful only
    with its range stated. The fitted line departs furthest from the envelope in tension. Units: MPa, degrees."""
    s3, s1 = rock.hb_points(sigma_ci_mpa, mi, 1.0, 0.5, sigma3_fit_max_mpa, n_points)
    out = _fit(s3, s1)
    out.update(sigma3_points_mpa=list(s3), sigma1_points_mpa=list(s1), a_fit_over_sci=out["a_fit_mpa"] / sigma_ci_mpa)
    out["notes"].append(f"valid over 0 <= sigma_3 <= {sigma3_fit_max_mpa:g} MPa only; state the range with the pair")
    if sigma3_fit_max_mpa > sigma_ci_mpa:
        out["notes"].append("the fitting range exceeds sigma_ci; check that sigma_3,fit,max and sigma_ci are both in MPa")
    return out


@tool("intact_design_sequence", chapters="11", book_ref="sec:design-data-and-stress-calculation",
      summary="Chapter 11 sequence for one rock: in-situ stresses, intact capacity at sigma_3^IS, tension, equivalent c and phi",
      params={**DEPTH, **SCI, **MI,
              "fit_range": {"type": "string", "enum": ["max_insitu", "min_insitu"], "default": "max_insitu",
                            "description": "upper fitting limit: max_insitu = max(sigma_v, sigma_h,k) (the chapter's "
                                           "choice for preliminary design) or min_insitu = sigma_3^IS (narrower)"},
              "n_points": {"type": "integer", "minimum": 3, "maximum": 60, "default": 6,
                           "description": "number of evenly spaced sigma_3 values from 0 to the limit (the book uses 6)"}},
      returns={"sigma_v_mpa": "vertical stress (MPa)", "sigma_h_mpa": "horizontal stress k sigma_v (MPa)",
               "sigma1_is_mpa": "major in-situ stress (MPa)", "sigma3_is_mpa": "minor in-situ stress (MPa)",
               "sigma3_fit_max_mpa": "fitting limit used (MPa)", "sigma1_f_mpa": "intact capacity at sigma_3^IS (MPa)",
               "capacity_over_demand": "sigma_1f / sigma_1^IS (-)", "sigma_t_hb_mpa": "Hoek-Brown tension (MPa)",
               "sigma_t_hm_mpa": "Hoek-Martin tension (MPa)", **FIT_OUT})
def intact_design_sequence(depth_m, k, sigma_ci_mpa, mi, gamma_kn_m3=27.0, fit_range="max_insitu", n_points=6):
    """The calculation sequence of Chapter 11 for one intact rock: sigma_v = gamma z, sigma_h,k = k sigma_v, ranked
    to sigma_1^IS and sigma_3^IS; the intact Hoek-Brown capacity at sigma_3 = sigma_3^IS compared with sigma_1^IS;
    tensile strength (Hoek-Brown and Hoek-Martin); and equivalent c, phi fitted over 0 to sigma_3,fit,max
    (Methods 1 and 2). Intact rock only: the rock mass strength is far lower (Chapter 12). Units: m, kN/m3, MPa."""
    ins, gnotes = _insitu(depth_m, k, gamma_kn_m3)
    s3max =ins.sigma3_fit_max if fit_range == "max_insitu" else ins.sigma_3
    s1f = float(rock.hb_sigma1(ins.sigma_3, sigma_ci_mpa, mi))
    s3, s1 = rock.hb_points(sigma_ci_mpa, mi, 1.0, 0.5, s3max, n_points)
    fit = _fit(s3, s1)
    out = {"sigma_v_mpa": ins.sigma_v, "sigma_h_mpa": ins.sigma_h, "sigma1_is_mpa": ins.sigma_1,
           "sigma3_is_mpa": ins.sigma_3, "sigma3_fit_max_mpa": s3max, "sigma1_f_mpa": s1f,
           "capacity_over_demand": s1f / ins.sigma_1,
           "sigma_t_hb_mpa": rock.hb_intact_tension(sigma_ci_mpa, mi),
           "sigma_t_hm_mpa": rock.hoek_martin_tension(sigma_ci_mpa, mi), **fit}
    out["notes"] = gnotes + out["notes"]
    out["notes"].append(f"c and phi valid over 0 <= sigma_3 <= {s3max:.2f} MPa only")
    out["notes"].append("the margin belongs to the intact material; the rock mass is much weaker (Chapter 12)")
    return out
