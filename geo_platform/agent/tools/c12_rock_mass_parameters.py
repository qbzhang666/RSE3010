"""Chapter 12: rock mass strength and design parameters.

The generalised Hoek--Brown constants, the rock mass strength (uniaxial, triaxial at in-situ confinement and
tensile), the five modulus relations of the chapter plus the Q-based one, and the equivalent Mohr--Coulomb pair
fitted over a stated range. Wraps geo_platform.rock, the code that draws the chapter's figures and the companion
application, so a tool result and the sandstone worked example (Table tab:modulus_comparison) cannot drift apart.
"""

from __future__ import annotations

from ... import rock
from ..core import ToolError, tool

# Table tab:Dfactor (Chapter 12) and Table tab:d-factor (Appendix E): suggested D by excavation method
_D_TABLE = {
    "tbm": (0.0, 0.0, 0.0, "TBM or other mechanical excavation, minimal disturbance"),
    "good_blasting": (0.5, 0.5, 0.5, "good quality drill-and-blast: controlled blasting, smooth wall, presplit"),
    "poor_blasting": (0.8, 0.8, 0.8, "poor quality drill-and-blast: uncontrolled production blasting, significant damage"),
    "very_poor_blasting": (1.0, 1.0, 1.0, "very poor blasting: heavy damage, stress relaxation"),
    "mechanical_squeezing": (None, 0.0, 0.5, "mechanical excavation in squeezing ground (strain-induced disturbance)"),
    "slope_controlled_blasting": (0.7, 0.7, 0.7, "slope excavation, small-scale controlled blasting"),
    "slope_production_blasting": (1.0, 1.0, 1.0, "slope excavation, production blasting"),
}

GSI = {"gsi": {"type": "number", "minimum": 1, "maximum": 100,
               "description": "Geological Strength Index GSI (-), 1-100; NOT the RMR or Q rating"}}
MI = {"mi": {"type": "number", "exclusiveMinimum": 0, "maximum": 50,
             "description": "Hoek-Brown constant m_i of the intact rock (-), e.g. 17 for sandstone"}}
D = {"d": {"type": "number", "minimum": 0, "maximum": 1,
           "description": "disturbance factor D (-), 0 to 1, from the excavation method (Table tab:Dfactor): "
                          "0 for TBM or mechanical excavation, 0.5 good controlled blasting, 0.8 poor production "
                          "blasting, 1.0 very poor blasting. A fraction, not a percentage"}}
SCI = {"sigma_ci_mpa": {"type": "number", "exclusiveMinimum": 0, "maximum": 500,
                        "description": "uniaxial compressive strength of the INTACT rock sigma_ci (MPa), not kPa"}}
EI = {"ei_gpa": {"type": "number", "exclusiveMinimum": 0, "maximum": 200,
                 "description": "Young's modulus of the INTACT rock E_i (GPa), not MPa"}}


def _hb(gsi: float, mi: float, d: float) -> rock.HBConstants:
    return rock.hb_constants(gsi, mi, d)


def _d_note(d: float) -> list[str]:
    if d > 0:
        return [f"D = {d:g} describes the damaged zone around the opening (one to two metres for a blasted tunnel); "
                "applying it to the whole rock mass understates strength beyond that zone"]
    return []


@tool("rock_mass_disturbance_factor", chapters=["12", "E"], book_ref="tab:Dfactor",
      summary="Suggested disturbance factor D for an excavation method (Table tab:Dfactor)",
      params={"excavation": {"type": "string", "enum": list(_D_TABLE),
                             "description": "excavation method: tbm (TBM or road-header, mechanical), good_blasting "
                                            "(controlled, smooth wall, presplit), poor_blasting (uncontrolled "
                                            "production blasting), very_poor_blasting, mechanical_squeezing, "
                                            "slope_controlled_blasting, slope_production_blasting"}},
      returns={"d": "suggested disturbance factor (-); null where the table gives a range",
               "d_min": "lower end of the suggested range (-)",
               "d_max": "upper end of the suggested range (-)", "description": "the table row"})
def rock_mass_disturbance_factor(excavation):
    """Disturbance factor D suggested for an excavation method (Chapter 12, Table tab:Dfactor; Appendix E). D lowers
    m_b, s and the modulus. It applies to the damaged annulus only (about one to two metres for blasted tunnels),
    not to the whole rock mass. Use before the Hoek-Brown tools when the request names the excavation method
    rather than D. Where the table gives a range (squeezing ground, 0-0.5), no single D is returned."""
    d, lo, hi, text = _D_TABLE[excavation]
    notes = ["apply D over the damaged zone only and D = 0 beyond it"]
    if d is None:
        notes.append(f"the table gives a range, {lo:g} to {hi:g}, and no single value: the choice within it is the "
                     "engineer's judgement; the upper end applies where squeezing strains damage the rock")
    return {"d": d, "d_min": lo, "d_max": hi, "description": text, "notes": notes}


@tool("hb_constants_rock_mass", chapters=["12", "F"], book_ref="sec:the-generalised-hoek-brown-criterion",
      summary="Generalised Hoek-Brown constants m_b, s and a_HB of a rock mass from GSI, m_i and D",
      params={**GSI, **MI, **D},
      returns={"mb": "rock mass constant m_b (-)", "s": "rock mass constant s (-)", "a_hb": "exponent a_HB (-)",
               "mb_over_mi": "m_b/m_i (-)", "scm_over_sci": "strength ratio sigma_cm/sigma_ci = s^a_HB (-)"})
def hb_constants_rock_mass(gsi, mi, d):
    """Generalised Hoek-Brown constants (Chapter 12): m_b = m_i exp((GSI-100)/(28-14D)),
    s = exp((GSI-100)/(9-3D)), a_HB = 1/2 + (e^(-GSI/15) - e^(-20/3))/6. GSI = 100 with D = 0 returns the intact
    criterion (m_b = m_i, s = 1, a = 0.5). D is the disturbance factor of the excavation method (0 for a TBM)."""
    hb = _hb(gsi, mi, d)
    notes = _d_note(d)
    if gsi == 100 and d == 0:
        notes.append("GSI 100 and D 0: the intact criterion is recovered")
    return {"mb": hb.mb, "s": hb.s, "a_hb": hb.a, "mb_over_mi": hb.mb / mi, "scm_over_sci": hb.s ** hb.a,
            "notes": notes}


@tool("rock_mass_strength", chapters=["12", "F"], book_ref="sec:rock-mass-strength-and-deformability",
      summary="Rock mass strength: sigma_cm, tensile strength (criterion and Hoek-Martin), sigma_1 at a confinement",
      params={**SCI, **MI, **GSI, **D,
              "sigma3_mpa": {"type": "number", "default": None,
                             "description": "optional confining stress sigma_3 (MPa) at which to evaluate the "
                                            "failure stress sigma_1m^f; the MINOR principal stress"}},
      returns={"mb": "m_b (-)", "s": "s (-)", "a_hb": "a_HB (-)", "sigma_cm_mpa": "rock mass UCS sigma_ci s^a (MPa)",
               "scm_over_sci": "sigma_cm/sigma_ci (-)", "sigma_tm_mpa": "tensile strength -s sigma_ci/m_b (MPa)",
               "sigma_tm_hm_mpa": "Hoek-Martin analogue -sigma_cm/(8.62 + 0.7 m_i) (MPa)",
               "tension_cutoff": "binding if the Hoek-Martin value is less tensile than sigma_tm, else non_binding",
               "sigma1_mpa": "failure stress sigma_1m^f at sigma3_mpa (MPa), when given"})
def rock_mass_strength(sigma_ci_mpa, mi, gsi, d, sigma3_mpa=None):
    """Rock mass strength from the generalised Hoek-Brown criterion (Chapter 12), compression positive:
    sigma_cm = sigma_ci s^a; sigma_tm = -s sigma_ci/m_b; the Hoek-Martin analogue sigma_tm,HM =
    -sigma_cm/(8.62 + 0.7 m_i), which truncates the envelope only where it is less tensile than sigma_tm; and,
    when sigma3_mpa is given, sigma_1m^f = sigma_3 + sigma_ci (m_b sigma_3/sigma_ci + s)^a. MPa throughout."""
    hb = _hb(gsi, mi, d)
    scm = rock.rock_mass_ucs(sigma_ci_mpa, hb)
    stm = rock.rock_mass_tension(sigma_ci_mpa, hb)
    sthm = rock.rock_mass_tension_hm(sigma_ci_mpa, hb, mi)
    out = {"mb": hb.mb, "s": hb.s, "a_hb": hb.a, "sigma_cm_mpa": scm, "scm_over_sci": scm / sigma_ci_mpa,
           "sigma_tm_mpa": stm, "sigma_tm_hm_mpa": sthm,
           "tension_cutoff": "binding" if sthm > stm else "non_binding", "notes": _d_note(d)}
    if sigma3_mpa is not None:
        if sigma3_mpa < stm:
            raise ToolError(f"sigma_3 = {sigma3_mpa:g} MPa is more tensile than the rock mass tensile strength "
                            f"{stm:.3g} MPa: the criterion gives no failure stress there")
        out["sigma1_mpa"] = float(rock.hb_sigma1(sigma3_mpa, sigma_ci_mpa, hb.mb, hb.s, hb.a))
        if sigma3_mpa < 0:
            out["notes"].append("tensile sigma_3: the tension end of the envelope is an extrapolation")
    return out


@tool("rock_mass_insitu_capacity", chapters="12", book_ref="sec:rock-mass-strength-and-deformability",
      summary="In-situ stresses from depth and k, the fitting limit, and the rock mass capacity sigma_1m^f at sigma_3^IS",
      params={**SCI, **MI, **GSI, **D,
              "depth_m": {"type": "number", "exclusiveMinimum": 0, "maximum": 5000, "description": "depth z (m)"},
              "k": {"type": "number", "exclusiveMinimum": 0, "maximum": 10,
                    "description": "ratio of horizontal to vertical in-situ stress, sigma_h,k = k sigma_v (-)"},
              "gamma_kn_m3": {"type": "number", "minimum": 10, "maximum": 35,
                              "description": "unit weight of the overburden (kN/m3), NOT the density in kg/m3; "
                                             "27 kN/m3 is the book's usual value"}},
      returns={"sigma_v_mpa": "vertical stress gamma z (MPa)", "sigma_h_mpa": "horizontal stress k sigma_v (MPa)",
               "sigma3_is_mpa": "minor in-situ stress min(sigma_v, sigma_h,k) (MPa)",
               "sigma1_is_mpa": "major in-situ stress, the demand (MPa)",
               "sigma3_fit_max_mpa": "upper fitting limit max(sigma_v, sigma_h,k) (MPa)",
               "sigma1m_f_mpa": "rock mass failure stress at sigma_3^IS, the capacity (MPa)",
               "capacity_over_demand": "sigma_1m^f / sigma_1^IS (-)", "sigma_cm_mpa": "rock mass UCS (MPa)"})
def rock_mass_insitu_capacity(sigma_ci_mpa, mi, gsi, d, depth_m, k, gamma_kn_m3):
    """Far-field capacity check of Chapter 12: sigma_v = gamma z, sigma_h,k = k sigma_v; the minor in-situ stress
    sigma_3^IS is the confinement, and the capacity sigma_1m^f = sigma_3^IS + sigma_ci (m_b sigma_3^IS/sigma_ci + s)^a
    is compared with the major in-situ stress sigma_1^IS. Also returns the upper fitting limit
    sigma_3,fit,max = max(sigma_v, sigma_h,k) for rock_mass_mc_fit. No stress concentration at the opening is
    included (that is Chapter 13)."""
    ins = rock.insitu_stresses(depth_m, k, gamma_kn_m3)
    hb = _hb(gsi, mi, d)
    cap = float(rock.hb_sigma1(ins.sigma_3, sigma_ci_mpa, hb.mb, hb.s, hb.a))
    notes = _d_note(d) + ["far-field comparison only: the stress concentration at the excavation boundary is not "
                          "included"]
    return {"sigma_v_mpa": ins.sigma_v, "sigma_h_mpa": ins.sigma_h, "sigma3_is_mpa": ins.sigma_3,
            "sigma1_is_mpa": ins.sigma_1, "sigma3_fit_max_mpa": ins.sigma3_fit_max, "sigma1m_f_mpa": cap,
            "capacity_over_demand": cap / ins.sigma_1, "sigma_cm_mpa": rock.rock_mass_ucs(sigma_ci_mpa, hb),
            "notes": notes}


@tool("rock_mass_mc_fit", chapters=["12", "F"], book_ref="sec:hb-to-mc",
      summary="Equivalent Mohr-Coulomb c and phi of a rock mass fitted to Hoek-Brown points over 0..sigma_3,fit,max",
      params={**SCI, **MI, **GSI, **D,
              "sigma3_fit_max_mpa": {"type": "number", "exclusiveMinimum": 0,
                                     "description": "upper fitting limit sigma_3,fit,max (MPa) = max(sigma_v, "
                                                    "sigma_h,k), the MAJOR of the two in-situ stresses, not the "
                                                    "minor in-situ stress sigma_3^IS"},
              "n_points": {"type": "integer", "minimum": 3, "maximum": 40, "default": 6,
                           "description": "number of evenly spaced points from sigma_3 = 0 (the book uses 6)"}},
      returns={"phi_m1_deg": "friction angle, Method 1 (Mohr circles R = A + B C) (deg)",
               "c_m1_mpa": "cohesion, Method 1 (MPa)", "a_m1_mpa": "intercept A of R on C (MPa)",
               "b_m1": "slope B of R on C (-)",
               "phi_m2_deg": "friction angle, Method 2 (sigma_1 = a + b sigma_3) (deg)",
               "c_m2_mpa": "cohesion, Method 2 (MPa)", "a_m2_mpa": "intercept a of the sigma_1-sigma_3 line (MPa)",
               "b_m2": "slope b of the sigma_1-sigma_3 line (-)", "sigma_cm_mpa": "rock mass UCS (MPa)",
               "intercept_over_scm": "Method 2 intercept / sigma_cm (-)",
               "sigma3_points_mpa": "sigma_3 of the fitted points (MPa)",
               "sigma1_points_mpa": "sigma_1m^f of the fitted points (MPa)"})
def rock_mass_mc_fit(sigma_ci_mpa, mi, gsi, d, sigma3_fit_max_mpa, n_points=6):
    """Equivalent Mohr-Coulomb parameters of a rock mass (Chapter 12): n points of the generalised Hoek-Brown
    envelope evenly spaced over 0 <= sigma_3 <= sigma_3,fit,max are fitted by a straight line, either to the Mohr
    circle centres and radii (Method 1: phi = asin B, c = A/cos phi) or in sigma_1-sigma_3 space (Method 2:
    sin phi = (b-1)/(b+1), c = a(1 - sin phi)/(2 cos phi)). The pair is valid only over the stated range.
    GSI 100 with D 0 gives the intact rock fit."""
    hb = _hb(gsi, mi, d)
    s3, s1 = rock.hb_points(sigma_ci_mpa, hb.mb, hb.s, hb.a, sigma3_fit_max_mpa, n_points)
    m1, m2 = rock.fit_mohr_circles(s3, s1), rock.fit_principal_line(s3, s1)
    scm = rock.rock_mass_ucs(sigma_ci_mpa, hb)
    notes = _d_note(d) + [f"quote the pair with its range: 0 to {sigma3_fit_max_mpa:g} MPa",
                          f"the fitted line overstates strength at low confinement: intercept "
                          f"{m2.intercept:.3g} MPa against sigma_cm {scm:.3g} MPa"]
    if sigma3_fit_max_mpa > sigma_ci_mpa:
        notes.append("fitting limit above sigma_ci: check the range")
    return {"phi_m1_deg": m1.phi_deg, "c_m1_mpa": m1.c, "a_m1_mpa": m1.intercept, "b_m1": m1.slope,
            "phi_m2_deg": m2.phi_deg, "c_m2_mpa": m2.c, "a_m2_mpa": m2.intercept, "b_m2": m2.slope,
            "sigma_cm_mpa": scm, "intercept_over_scm": m2.intercept / scm,
            "sigma3_points_mpa": [float(x) for x in s3], "sigma1_points_mpa": [float(x) for x in s1],
            "notes": notes}


@tool("modulus_hd_generalised", chapters=["12", "F"], book_ref="sec:rock-mass-strength-and-deformability",
      summary="Rock mass modulus, generalised Hoek-Diederichs (2006), from the measured intact modulus E_i, GSI and D",
      params={**EI, **GSI, **D},
      returns={"em_gpa": "rock mass modulus E_m (GPa)", "em_over_ei": "E_m/E_i (-)"})
def modulus_hd_generalised(ei_gpa, gsi, d):
    """Generalised Hoek and Diederichs (2006) modulus, the book's preferred estimate wherever E_i is measured:
    E_m = E_i (0.02 + (1 - D/2)/(1 + exp((60 + 15D - GSI)/11))). Needs the measured INTACT modulus E_i (GPa);
    if E_i is unknown, use modulus_hd_simplified instead (a different exponent, 75 + 25D - GSI)."""
    em = rock.modulus_hd_generalised(ei_gpa, gsi, d)
    return {"em_gpa": em, "em_over_ei": em / ei_gpa, "notes": _d_note(d)}


@tool("modulus_hd_simplified", chapters="12", book_ref="sec:rock-mass-strength-and-deformability",
      summary="Rock mass modulus, simplified Hoek-Diederichs (2006), from GSI and D only",
      params={**GSI, **D},
      returns={"em_gpa": "rock mass modulus E_m (GPa)"})
def modulus_hd_simplified(gsi, d):
    """Simplified Hoek and Diederichs (2006) modulus, for use where a reliable E_i is not available:
    E_m (GPa) = 100 (1 - D/2)/(1 + exp((75 + 25D - GSI)/11)). It ignores the intact modulus and can substantially
    overestimate E_m for weak rock of low intact stiffness (e.g. mudstone)."""
    return {"em_gpa": rock.modulus_hd_simplified(gsi, d),
            "notes": _d_note(d) + ["ignores E_i: may overestimate E_m for weak rock of low intact stiffness"]}


@tool("modulus_gsi_sigma_ci", chapters="12", book_ref="sec:rock-mass-strength-and-deformability",
      summary="Rock mass modulus from GSI, D and the intact strength sigma_ci (the GSI and sigma_ci expression)",
      params={**SCI, **GSI, **D},
      returns={"em_gpa": "rock mass modulus E_m (GPa)", "root_term": "true if the sqrt(sigma_ci/100) term applied"})
def modulus_gsi_sigma_ci(sigma_ci_mpa, gsi, d):
    """GSI and sigma_ci expression (Chapter 12, 'an earlier expression'): E_m (GPa) = (1 - D/2) sqrt(sigma_ci/100) 10^((GSI-10)/40) for
    sigma_ci <= 100 MPa, with the square-root term omitted for sigma_ci > 100 MPa. For use where E_i is unmeasured,
    and otherwise as a comparison."""
    em = rock.modulus_hoek_2002(sigma_ci_mpa, gsi, d)
    notes = _d_note(d)
    if sigma_ci_mpa > 100:
        notes.append("sigma_ci > 100 MPa: the square-root term is omitted")
    return {"em_gpa": em, "root_term": sigma_ci_mpa <= 100, "notes": notes}


@tool("modulus_rmr", chapters="12", book_ref="sec:rock-mass-strength-and-deformability",
      summary="Rock mass modulus from RMR: Bieniawski (2 RMR - 100, RMR > 50) or Serafim-Pereira",
      params={"rmr": {"type": "number", "minimum": 0, "maximum": 100,
                      "description": "Rock Mass Rating RMR (-) with the actual groundwater rating (the worked "
                                     "example uses the basic RMR 60), not the dry RMR'89 used to derive GSI; "
                                     "NOT GSI"},
              "method": {"type": "string", "enum": ["bieniawski", "serafim_pereira"],
                         "description": "bieniawski: E_m = 2 RMR - 100, valid for RMR > 50 only; "
                                        "serafim_pereira: E_m = 10^((RMR-10)/40), extends to poorer rock"}},
      returns={"em_gpa": "rock mass modulus E_m (GPa)"})
def modulus_rmr(rmr, method):
    """Rating-based modulus (Chapter 12): Bieniawski E_m (GPa) = 2 RMR - 100 for RMR > 50; Serafim and Pereira
    E_m (GPa) = 10^((RMR - 10)/40). Neither includes E_i, the disturbance factor or the excavation method: use as
    checks beside the Hoek-Diederichs estimate."""
    if method == "bieniawski":
        if rmr <= 50:
            raise ToolError(f"the Bieniawski expression applies only for RMR > 50 (RMR = {rmr:g}); "
                            "Serafim and Pereira extends to poorer rock")
        em = rock.modulus_bieniawski(rmr)
    else:
        em = rock.modulus_serafim_pereira(rmr)
    return {"em_gpa": em, "notes": ["rating-based: takes no account of D or of the intact modulus"]}


@tool("modulus_q_system", chapters="12", book_ref="sec:rock-mass-strength-and-deformability",
      summary="Rock mass modulus from the Q-system: E_m = 10 Q_c^(1/3) with Q_c = Q sigma_ci/100",
      params={"q": {"type": "number", "minimum": 0.001, "maximum": 1000, "description": "Q-system value (-)"},
              **SCI},
      returns={"qc": "normalised Q_c = Q sigma_ci/100 (-)", "em_gpa": "rock mass modulus E_m (GPa)"})
def modulus_q_system(q, sigma_ci_mpa):
    """Q-based modulus (Chapter 12): E_m (GPa) = 10 Q_c^(1/3), Q_c = Q sigma_ci/100 with sigma_ci in MPa. A check,
    useful where Q has been logged more reliably than RMR or GSI; it ignores E_i and D."""
    qc = q * sigma_ci_mpa / 100
    return {"qc": qc, "em_gpa": 10 * qc ** (1 / 3),
            "notes": ["rating-based: takes no account of D or of the intact modulus"]}


_NAMES = {"hd_generalised": "Hoek-Diederichs generalised", "hd_simplified": "Hoek-Diederichs simplified",
          "gsi_sigma_ci": "GSI and sigma_ci expression", "bieniawski": "Bieniawski", "serafim_pereira":
          "Serafim-Pereira", "q": "Q-system"}


@tool("modulus_estimates_compare", chapters="12", book_ref="tab:modulus_comparison",
      summary="All the chapter's rock mass modulus estimates side by side, with their range",
      params={**GSI, **D,
              "ei_gpa": {**EI["ei_gpa"], "default": None},
              "sigma_ci_mpa": {**SCI["sigma_ci_mpa"], "default": None},
              "rmr": {"type": "number", "minimum": 0, "maximum": 100, "default": None,
                      "description": "Rock Mass Rating RMR (-) for the rating-based relations, with the actual "
                                     "groundwater rating (the worked example uses the basic RMR 60), not the dry "
                                     "RMR'89 used to derive GSI; NOT GSI"},
              "q": {"type": "number", "minimum": 0.001, "maximum": 1000, "default": None,
                    "description": "Q-system value (-); needs sigma_ci_mpa"}},
      returns={"em_hd_generalised_gpa": "Hoek-Diederichs generalised (GPa), needs ei_gpa",
               "em_hd_simplified_gpa": "Hoek-Diederichs simplified (GPa)",
               "em_gsi_sigma_ci_gpa": "GSI and sigma_ci expression (GPa), needs sigma_ci_mpa",
               "em_bieniawski_gpa": "Bieniawski (GPa), needs rmr > 50; D = 0 only",
               "em_serafim_pereira_gpa": "Serafim-Pereira (GPa), needs rmr; D = 0 only",
               "em_q_gpa": "Q-system (GPa), needs q and sigma_ci_mpa; D = 0 only",
               "ref_em_bieniawski_gpa": "for D > 0: the undisturbed Bieniawski value, reference only, not a "
                                        "modulus at this D (the book's table prints '--')",
               "ref_em_serafim_pereira_gpa": "for D > 0: the undisturbed Serafim-Pereira value, reference only",
               "ref_em_q_gpa": "for D > 0: the undisturbed Q-based value, reference only",
               "range_min_gpa": "lowest estimate in the range (GPa)", "range_max_gpa": "highest (GPa)",
               "range_ratio": "highest/lowest (-)", "lowest": "relation giving the lowest estimate",
               "highest": "relation giving the highest estimate"})
def modulus_estimates_compare(gsi, d, ei_gpa=None, sigma_ci_mpa=None, rmr=None, q=None):
    """The modulus estimates of Chapter 12 for one rock mass, as in Table tab:modulus_comparison: Hoek-Diederichs
    generalised (needs E_i), simplified, the GSI and sigma_ci expression, Bieniawski and Serafim-Pereira (need RMR)
    and the Q-based form (needs Q and sigma_ci). For D > 0 the range covers only the relations that admit D; the
    rating-based ones take no account of D, so they are returned only under ref_ keys as undisturbed reference
    values (the book's table prints '--' for them). GPa throughout."""
    est, notes = {}, _d_note(d)
    if ei_gpa is not None:
        est["hd_generalised"] = rock.modulus_hd_generalised(ei_gpa, gsi, d)
    est["hd_simplified"] = rock.modulus_hd_simplified(gsi, d)
    if sigma_ci_mpa is not None:
        est["gsi_sigma_ci"] = rock.modulus_hoek_2002(sigma_ci_mpa, gsi, d)
    rated = {}
    if rmr is not None:
        if rmr > 50:
            rated["bieniawski"] = rock.modulus_bieniawski(rmr)
        else:
            notes.append(f"Bieniawski omitted: it applies only for RMR > 50 (RMR = {rmr:g})")
        rated["serafim_pereira"] = rock.modulus_serafim_pereira(rmr)
    if q is not None:
        if sigma_ci_mpa is None:
            raise ToolError("the Q-based modulus needs sigma_ci_mpa (Q_c = Q sigma_ci/100)")
        rated["q"] = 10 * (q * sigma_ci_mpa / 100) ** (1 / 3)
    ranged = dict(est) if d > 0 else {**est, **rated}
    if d > 0 and rated:
        notes.append("D > 0: the rating-based estimates take no account of D; they are left out of the range and "
                     "returned under ref_ keys as undisturbed reference values, not as moduli at this D")
    if ei_gpa is None:
        notes.append("no E_i: the generalised Hoek-Diederichs estimate, the preferred one, is not available")
    lo, hi = min(ranged, key=ranged.get), max(ranged, key=ranged.get)
    out = {f"em_{k}_gpa": v for k, v in est.items()}
    out.update({(f"ref_em_{k}_gpa" if d > 0 else f"em_{k}_gpa"): v for k, v in rated.items()})
    out.update(range_min_gpa=ranged[lo], range_max_gpa=ranged[hi], range_ratio=ranged[hi] / ranged[lo],
               lowest=_NAMES[lo], highest=_NAMES[hi], notes=notes)
    return out
