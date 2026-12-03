"""Chapter 19: linings, waterproofing and durability.

Segment actions and the compressibility and flexibility ratios reuse geo_platform.lining, the code behind the
companion application and the book's figures (f7.py segment_actions, lining_ratios). The Einstein and Schwartz
coefficients (Appendix D), Janssen's joint stiffness, the ring build and joint stagger, the carbonation front and
the water load on drained and tanked linings are reimplemented here from the expressions the book prints.
"""

from __future__ import annotations

import math

from ... import lining
from ..core import ToolError, tool

_THIN = 0.25          # t/a above which the thin-ring expressions are refused (as in the Chapter 16 tools)

RADIUS = {"type": "number", "exclusiveMinimum": 0,
          "description": "tunnel (lining) RADIUS a (m), not the diameter"}
THICK = {"type": "number", "exclusiveMinimum": 0, "description": "lining thickness t (m), not mm"}
LINING_E = {"type": "number", "exclusiveMinimum": 0, "description": "lining modulus E_l (GPa)"}
LINING_NU = {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "description": "lining Poisson's ratio nu_l"}
GROUND_E = {"type": "number", "exclusiveMinimum": 0,
            "description": "ground (rock mass or soil) modulus E (GPa); 2120 MPa is 2.12 GPa"}
GROUND_NU = {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "description": "ground Poisson's ratio nu"}
INERTIA = {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 1.0,
           "description": "I_eff/I for a jointed ring (Muir Wood's reduction), chosen by the engineer; 1 = no joints"}


def _ratios(radius_m, thickness_m, lining_e_gpa, lining_nu, em_gpa, nu, inertia_factor):
    if thickness_m > _THIN * radius_m:
        raise ToolError(f"t/a = {thickness_m / radius_m:.2f}: the lining solutions treat a thin ring (A and I per "
                        "metre of a shell); a lining this thick relative to its radius needs a thick-cylinder or "
                        "numerical model")
    return lining.ring_ratios(lining.Ring(radius_m, thickness_m, lining_e_gpa, lining_nu, em_gpa * 1000.0, nu,
                                          inertia_factor))


def _es(c, f, nu):
    """Einstein and Schwartz (1979) full-slip coefficients a0*, a2* (Appendix D)."""
    a0 = c * f * (1 - nu) / (c + f + c * f * (1 - nu)) if c is not None else None
    a2 = (f + 6) * (1 - nu) / (2 * f * (1 - nu) + 6 * (5 - 6 * nu))
    return a0, a2


# ---------------------------------------------------------------------------
# Segment under a transient case
# ---------------------------------------------------------------------------

@tool("segment_handling_actions", chapters="19", book_ref="fig:segment-actions",
      summary="Axial force, shear, moment and fibre stress in a segment on end supports under self-weight "
              "(demoulding, stacking, handling)",
      params={"centroid_radius_m": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "radius to the segment CENTROID (m): internal radius plus half "
                                                   "the thickness; not the diameter, not the intrados radius"},
              "angle_deg": {"type": "number", "exclusiveMinimum": 0, "description": "angle the segment subtends (deg)"},
              "width_m": {"type": "number", "exclusiveMinimum": 0, "description": "segment (ring) width b (m)"},
              "thickness_m": THICK,
              "unit_weight_kn_m3": {"type": "number", "exclusiveMinimum": 0, "maximum": 100,
                                    "description": "concrete UNIT WEIGHT (kN/m3), e.g. 25; not the density in kg/m3"},
              "extra_load_kn_m": {"type": "number", "minimum": 0, "default": 0.0,
                                  "description": "additional vertical load per metre of arc (kN/m), e.g. a stacked "
                                                 "segment above"},
              "e_gpa": {"type": "number", "exclusiveMinimum": 0, "default": 35.0,
                        "description": "concrete modulus (GPa); used only for the crown deflection"},
              "tensile_strength_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                       "description": "tensile strength at the age of the case (MPa), optional"}},
      returns={"q_kn_m": "load per metre of arc (kN/m)", "chord_m": "chord between the supports (m)",
               "reaction_kn": "vertical reaction at each support (kN)",
               "crown_moment_knm": "moment at the crown (kNm), positive with the intrados in tension",
               "max_moment_knm": "largest moment along the segment (kNm)",
               "end_axial_kn": "axial force at the supports (kN, compression +)",
               "end_shear_kn": "shear at the supports (kN)",
               "max_tension_mpa": "largest fibre tension (MPa)", "tension_face": "intrados or extrados",
               "crown_deflection_mm": "crown deflection from bending (mm)",
               "tension_fos": "tensile strength / max tension (-), when the strength is given"})
def segment_handling_actions(centroid_radius_m, angle_deg, width_m, thickness_m, unit_weight_kn_m3,
                             extra_load_kn_m=0.0, e_gpa=35.0, tensile_strength_mpa=None):
    """A segment as a circular arc on a pin and a roller at its ends, symmetric about its crown, under its
    self-weight q = gamma b t (plus an optional load), the stacking or handling case of Chapter 19. Statically
    determinate: V_A = q R theta/2, M(phi) = V_A R (sin phi + sin theta/2) - q R^2 [sin phi (phi + theta/2) + cos phi -
    cos theta/2]. Fibre stresses N/A -+ M/Z with Z = b t^2/6. Units: m, deg, kN/m3, kN, kNm, MPa. R is to the centroid."""
    if angle_deg >= 180:
        raise ToolError(f"a segment subtending {angle_deg:g} deg is not a segment of a ring built from several; the "
                        "end-supported arc model applies below 180 deg")
    if thickness_m >= centroid_radius_m:
        raise ToolError("thickness not less than the centroid radius: check that the radius is in m and the "
                        "thickness in m")
    seg = lining.Segment(centroid_radius_m, angle_deg, width_m, thickness_m, unit_weight_kn_m3, extra_load_kn_m, e_gpa)
    act = lining.segment_actions(seg)
    sts = lining.segment_stresses(seg, act)
    n = len(act["M"])
    t_in, t_ex = float((-sts["intrados"]).max()), float((-sts["extrados"]).max())
    tmax, face = (t_in, "intrados") if t_in >= t_ex else (t_ex, "extrados")
    notes = []
    if thickness_m / centroid_radius_m > 0.2:
        notes.append("thick segment: the curved-beam (centroid) model is approximate")
    out = {"q_kn_m": seg.q, "chord_m": seg.chord, "reaction_kn": float(act["reaction"][0]),
           "crown_moment_knm": float(act["M"][n // 2]), "max_moment_knm": float(act["M"].max()),
           "end_axial_kn": float(act["N"][0]), "end_shear_kn": float(act["V"][0]),
           "max_tension_mpa": max(tmax, 0.0), "tension_face": face,
           "crown_deflection_mm": lining.crown_deflection_mm(seg, act), "notes": notes}
    if tensile_strength_mpa is not None:
        out["tension_fos"] = tensile_strength_mpa / tmax if tmax > 0 else None
        if tmax >= tensile_strength_mpa:
            notes.append("the fibre tension reaches the tensile strength: the segment cracks in this case")
    return out


# ---------------------------------------------------------------------------
# Hoop thrust and ring capacity
# ---------------------------------------------------------------------------

@tool("ring_hoop_thrust", chapters=["19", "16", "D"], book_ref="sec:scc-and-ldp",
      summary="Hoop thrust N = p a of a thin ring under uniform pressure, its stress, and the ring or joint capacity",
      params={"pressure_mpa": {"type": "number", "minimum": 0,
                               "description": "uniform radial pressure on the ring (MPa); 687 kPa is 0.687 MPa"},
              "radius_m": RADIUS, "thickness_m": THICK,
              "fcc_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "concrete compressive strength sigma_cc (MPa), optional"},
              "joint_contact_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                  "description": "contact band height h_j at the radial joints (m), segmental rings "
                                                 "only; less than the thickness"}},
      returns={"n_kn_m": "hoop thrust per metre of tunnel (kN/m)", "hoop_stress_mpa": "N/t (MPa)",
               "joint_stress_mpa": "N/h_j at the radial joints (MPa)",
               "psm_ring_mpa": "thin-ring capacity sigma_cc t/a, Chapter 16 (MPa)",
               "psm_thick_mpa": "thick-cylinder capacity (sigma_cc/2)[1 - (a - t)^2/a^2], Appendix D (MPa)",
               "psm_joint_mpa": "joint-governed capacity sigma_cc h_j/a (MPa)",
               "psm_mpa": "governing thin-ring capacity: psm_ring_mpa, or psm_joint_mpa when h_j is given (MPa)",
               "fos": "psm_mpa / p (-)"})
def ring_hoop_thrust(pressure_mpa, radius_m, thickness_m, fcc_mpa=None, joint_contact_m=None):
    """Ring under a uniform radial pressure p: hoop thrust N = p a and mean stress N/t (Appendix D). With sigma_cc,
    the thin-ring capacity p_sm = sigma_cc t/a of Chapter 16 (sec:scc-and-ldp), and the Appendix D thick-cylinder
    capacity (sigma_cc/2)[1 - (a - t)^2/a^2], which the thin form overstates as t/a grows (Ch 16: under 10 % at
    t/a ~ 0.1). For a segmental ring the radial joints carry the thrust through a contact band h_j < t, so
    p_sm = sigma_cc h_j/a governs (Appendix D). Uniform load only: non-uniform load needs lining_es_thrust_moment."""
    if thickness_m > _THIN * radius_m:
        raise ToolError(f"t/a = {thickness_m / radius_m:.2f}: the thin-ring expressions apply only for t well below a")
    if joint_contact_m is not None and joint_contact_m > thickness_m:
        raise ToolError("the joint contact band h_j cannot exceed the segment thickness")
    n = pressure_mpa * 1000.0 * radius_m
    out = {"n_kn_m": n, "hoop_stress_mpa": n / thickness_m / 1000.0, "notes": []}
    if joint_contact_m is not None:
        out["joint_stress_mpa"] = n / joint_contact_m / 1000.0
    if fcc_mpa is not None:
        out["psm_ring_mpa"] = fcc_mpa * thickness_m / radius_m
        out["psm_thick_mpa"] = 0.5 * fcc_mpa * (1 - (radius_m - thickness_m) ** 2 / radius_m ** 2)
        psm = out["psm_ring_mpa"]
        if thickness_m / radius_m > 0.1:
            over = out["psm_ring_mpa"] / out["psm_thick_mpa"] - 1
            out["notes"].append(f"t/a = {thickness_m / radius_m:.3f} > 0.1: the thin-ring capacity overstates the "
                                f"Appendix D thick-cylinder value ({out['psm_thick_mpa']:.3g} MPa) by "
                                f"{100 * over:.1f} %")
        if joint_contact_m is not None:
            out["psm_joint_mpa"] = fcc_mpa * joint_contact_m / radius_m
            psm = out["psm_joint_mpa"]
        out["psm_mpa"] = psm
        out["fos"] = psm / pressure_mpa if pressure_mpa > 0 else None
        if pressure_mpa > psm:
            out["notes"].append("the pressure exceeds the ring capacity")
    return out


# ---------------------------------------------------------------------------
# Compressibility and flexibility ratios; Einstein and Schwartz
# ---------------------------------------------------------------------------

@tool("ring_flexibility_ratios", chapters=["19", "D"], book_ref="sec:charts-and-lining-solutions",
      summary="Compressibility ratio C and flexibility ratio F of a circular lining in elastic ground",
      params={"radius_m": RADIUS, "thickness_m": THICK, "lining_e_gpa": LINING_E, "lining_nu": LINING_NU,
              "em_gpa": GROUND_E, "nu": GROUND_NU, "inertia_factor": INERTIA},
      returns={"c": "compressibility ratio C (-)", "f": "flexibility ratio F (-)",
               "f_over_c": "F/C = 12 (a/t)^2 for a solid section (-)"})
def ring_flexibility_ratios(radius_m, thickness_m, lining_e_gpa, lining_nu, em_gpa, nu, inertia_factor=1.0):
    """Appendix D, quoted in Chapter 19: C = E a (1 - nu_l^2)/(E_l A_l (1 - nu^2)) and
    F = E a^3 (1 - nu_l^2)/(E_l I_l (1 - nu^2)), A and I per metre of tunnel. C governs how much ground load appears
    as thrust, F how much as moment; high F (flexible lining) carries thrust with little moment. Chapter 19's caveat:
    a flexible lining also converges more, so the advantage reverses where distortion or surface movement governs,
    and in soft ground a ring too thin for its radius is governed by buckling. Units: m, GPa."""
    r = _ratios(radius_m, thickness_m, lining_e_gpa, lining_nu, em_gpa, nu, inertia_factor)
    return {"c": r["C"], "f": r["F"], "f_over_c": r["F"] / r["C"]}


@tool("lining_es_coefficients", chapters=["19", "D"], book_ref="sec:charts-and-lining-solutions",
      summary="Einstein-Schwartz full-slip coefficients a0*, a2* and the thrust and moment ratios from C, F and nu",
      params={"f": {"type": "number", "exclusiveMinimum": 0, "description": "flexibility ratio F (-)"},
              "c": {"type": "number", "exclusiveMinimum": 0, "default": None,
                    "description": "compressibility ratio C (-); needed for the thrust coefficient"},
              "nu": GROUND_NU},
      returns={"a0_star": "thrust coefficient a0* (-)", "a2_star": "moment coefficient a2* (-)",
               "thrust_ratio_k1": "T/(p0 a) for k = 1, i.e. 1 - a0* (-)",
               "moment_ratio": "1 - 2 a2*, so that |M| = (1/2)(1 - k)(1 - 2 a2*) p0 a^2 (-)"})
def lining_es_coefficients(f, nu, c=None):
    """Einstein and Schwartz (1979), full slip, lining installed before the ground deforms (Appendix D):
    a0* = C F (1 - nu)/(C + F + C F (1 - nu)), a2* = (F + 6)(1 - nu)/(2 F (1 - nu) + 6 (5 - 6 nu)). The moment ratio
    1 - 2 a2* tends to zero at high F (flexible lining); the thrust ratio 1 - a0* is set by C. a0* and a2* are not
    the radius. nu is the GROUND Poisson's ratio."""
    a0, a2 = _es(c, f, nu)
    out = {"a2_star": a2, "moment_ratio": 1 - 2 * a2,
           "notes": ["full slip; no-slip gives higher thrust and lower moment, and both should be checked"]}
    if a0 is not None:
        out.update(a0_star=a0, thrust_ratio_k1=1 - a0)
    return out


@tool("lining_es_thrust_moment", chapters=["19", "D"], book_ref="sec:charts-and-lining-solutions",
      summary="Thrust and moment at crown and springline of a circular lining (Einstein-Schwartz, full slip)",
      params={"p0_mpa": {"type": "number", "exclusiveMinimum": 0, "description": "vertical far-field stress p0 (MPa)"},
              "k": {"type": "number", "minimum": 0, "description": "horizontal/vertical far-field stress ratio"},
              "radius_m": RADIUS, "thickness_m": THICK, "lining_e_gpa": LINING_E, "lining_nu": LINING_NU,
              "em_gpa": GROUND_E, "nu": GROUND_NU, "inertia_factor": INERTIA,
              "interface": {"type": "string", "enum": ["full_slip", "no_slip"], "default": "full_slip",
                            "description": "lining-ground interface; the book prints the full-slip solution"}},
      returns={"c": "compressibility ratio (-)", "f": "flexibility ratio (-)", "a0_star": "(-)", "a2_star": "(-)",
               "thrust_springline_kn_m": "T at the springline (kN/m)", "thrust_crown_kn_m": "T at the crown (kN/m)",
               "moment_abs_knm_m": "|M| at crown and springline, equal and opposite (kNm/m)",
               "stress_max_mpa": "largest compressive fibre stress T/A + M/Z (MPa)",
               "stress_min_mpa": "smallest fibre stress T/A - M/Z (MPa), negative = tension"})
def lining_es_thrust_moment(p0_mpa, k, radius_m, thickness_m, lining_e_gpa, lining_nu, em_gpa, nu,
                            inertia_factor=1.0, interface="full_slip"):
    """Einstein and Schwartz (1979) full-slip solution (Appendix D), theta from the springline:
    T = (1/2) p0 a [(1 + k)(1 - a0*) + (1 - k)(1 - 2 a2*) cos 2 theta], M = (1/2) p0 a^2 (1 - k)(1 - 2 a2*) cos 2 theta.
    The crown is in tension on its inner face when k < 1. Elastic ground, circular thin lining, lining installed
    before the ground deforms. inertia_factor reduces I in F only; the fibre stresses T/A -+ M/Z use the full
    unjointed section (A = t, Z = t^2/6 per metre). Units: MPa, m, GPa, kN, kNm."""
    if interface != "full_slip":
        raise ToolError("the book prints only the full-slip Einstein-Schwartz solution; the no-slip case (higher "
                        "thrust, lower moment) needs the no-slip coefficients of the original paper, Muir Wood or "
                        "Duddeck-Erdmann, or a numerical model")
    r = _ratios(radius_m, thickness_m, lining_e_gpa, lining_nu, em_gpa, nu, inertia_factor)
    a0, a2 = _es(r["C"], r["F"], nu)
    p = p0_mpa * 1000.0
    t_mean = 0.5 * p * radius_m * (1 + k) * (1 - a0)
    t_dev = 0.5 * p * radius_m * (1 - k) * (1 - 2 * a2)
    m = abs(0.5 * p * radius_m ** 2 * (1 - k) * (1 - 2 * a2))
    area, z = thickness_m, thickness_m ** 2 / 6.0          # per metre of the full (unjointed) section
    ts, tc = t_mean + t_dev, t_mean - t_dev
    fib = [(tt / area + sgn * m / z) / 1000.0 for tt in (ts, tc) for sgn in (1, -1)]
    notes = ["full slip, lining installed before the ground deforms"]
    if k < 1:
        notes.append("crown in tension on its inner face (k < 1)")
    elif k > 1:
        notes.append("springline in tension on its inner face (k > 1)")
    return {"c": r["C"], "f": r["F"], "a0_star": a0, "a2_star": a2, "thrust_springline_kn_m": ts,
            "thrust_crown_kn_m": tc, "moment_abs_knm_m": m, "stress_max_mpa": max(fib),
            "stress_min_mpa": min(fib), "notes": notes}


# ---------------------------------------------------------------------------
# Joints and ring build
# ---------------------------------------------------------------------------

@tool("segment_joint_stiffness", chapters="19", book_ref="fig:joint-stiffness",
      summary="Rotational stiffness of a radial joint (Janssen): closed value and its reduction as the joint opens",
      params={"e_gpa": {"type": "number", "exclusiveMinimum": 0, "description": "concrete modulus E (GPa)"},
              "width_m": {"type": "number", "exclusiveMinimum": 0, "description": "segment (ring) width b (m)"},
              "contact_height_m": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "height h_j of the contact band at the joint (m), not the full "
                                                  "segment thickness"},
              "eccentricity_m": {"type": "number", "minimum": 0, "default": None,
                                 "description": "eccentricity of the thrust e = M/N (m); or give thrust and moment"},
              "thrust_kn": {"type": "number", "exclusiveMinimum": 0, "default": None,
                            "description": "joint thrust N (kN, compression)"},
              "moment_knm": {"type": "number", "default": None, "description": "joint moment M (kNm)"},
              "thickness_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                              "description": "segment thickness t_c (m), optional check that h_j <= t_c"}},
      returns={"k_phi0_knm_rad": "closed-joint stiffness E b h_j^2/12 (kNm/rad)",
               "e_over_hj": "eccentricity / contact height (-)", "stiffness_ratio": "k_phi/k_phi0 (-)",
               "k_phi_knm_rad": "rotational stiffness at that eccentricity (kNm/rad)",
               "joint_open": "true once e > h_j/6"})
def segment_joint_stiffness(e_gpa, width_m, contact_height_m, eccentricity_m=None, thrust_kn=None, moment_knm=None,
                            thickness_m=None):
    """Janssen's model of a radial joint (Chapter 19): k_phi0 = E b h_j^2/12 while the whole band is in contact
    (e <= h_j/6); once the joint opens, k_phi/k_phi0 = 13.5 (e/h_j)(1 - 2 e/h_j)^2. That factor vanishes at
    e = h_j/2 (derived from the expression; the figure's curve ends there), where the thrust reaches the edge of the
    band; beyond it the joint cannot carry the thrust in compression and the tool refuses. Give e directly or the
    thrust N and moment M at the joint. Units: GPa, m, kN, kNm, kNm/rad."""
    if thickness_m is not None and contact_height_m > thickness_m:
        raise ToolError("the contact band h_j cannot exceed the segment thickness t_c")
    if eccentricity_m is None:
        if thrust_kn is None or moment_knm is None:
            raise ToolError("give the eccentricity, or both the thrust and the moment at the joint")
        eccentricity_m = abs(moment_knm) / thrust_kn
    elif thrust_kn is not None and moment_knm is not None and abs(abs(moment_knm) / thrust_kn - eccentricity_m) > 1e-6:
        raise ToolError("the eccentricity given disagrees with M/N")
    m = eccentricity_m / contact_height_m
    if m >= 0.5:
        raise ToolError(f"e/h_j = {m:.2f}: the thrust lies outside the contact band (e >= h_j/2), so the joint "
                        "cannot transmit it in compression; the joint hinges open and the case must be redesigned")
    ratio = 1.0 if m <= 1 / 6 else 13.5 * m * (1 - 2 * m) ** 2
    k0 = e_gpa * 1e6 * width_m * contact_height_m ** 2 / 12.0
    return {"k_phi0_knm_rad": k0, "e_over_hj": m, "stiffness_ratio": ratio, "k_phi_knm_rad": k0 * ratio,
            "joint_open": m > 1 / 6, "notes": []}


def _circ(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


@tool("ring_joint_stagger", chapters="19", book_ref="fig:ring-build",
      summary="Key angle, radial joint positions and the stagger between successive rings from their key positions",
      params={"segment_angle_deg": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "angle of each ordinary segment (deg)"},
              "n_segments": {"type": "integer", "minimum": 2,
                             "description": "number of ordinary segments, NOT counting the key"},
              "key_centres_deg": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 10,
                                  "description": "position of the key centre of each ring in build order, "
                                                 "measured clockwise from the crown (deg)"},
              "min_stagger_deg": {"type": "number", "minimum": 0, "default": None,
                                  "description": "required minimum offset between radial joints of adjacent "
                                                 "rings (deg), optional"}},
      returns={"key_angle_deg": "angle of the key, 360 - n x segment angle (deg)",
               "joints_deg": "radial joint positions of each ring (deg from the crown)",
               "stagger_by_pair_deg": "smallest joint offset between ring i and ring i+1 (deg)",
               "min_stagger_deg": "smallest offset over all adjacent pairs (deg)",
               "staggered": "true if no radial joint lines up with one in the neighbouring ring (and the required "
                            "minimum is met)"})
def ring_joint_stagger(segment_angle_deg, n_segments, key_centres_deg, min_stagger_deg=None):
    """Ring build of Chapter 19: n ordinary segments and a key closing the ring, key angle = 360 - n x segment
    angle. Rotating the build position between rings staggers the radial joints; aligned joints (cruciform joints)
    lose the coupling between rings and concentrate leakage. The tool lists each ring's joints and the smallest
    offset between joints of adjacent rings."""
    key = 360.0 - n_segments * segment_angle_deg
    if key <= 1e-9:
        raise ToolError(f"{n_segments} segments of {segment_angle_deg:g} deg already fill {n_segments * segment_angle_deg:g} "
                        "deg: no room for a key; the ring geometry is inconsistent")
    notes = []
    if key > segment_angle_deg:
        notes.append("the key is larger than an ordinary segment")
    rings = []
    for r in key_centres_deg:
        j = [(r - key / 2) % 360.0, (r + key / 2) % 360.0]
        j += [(r + key / 2 + i * segment_angle_deg) % 360.0 for i in range(1, n_segments)]
        rings.append([round(x, 6) for x in j])
    pairs = [min(_circ(a, b) for a in r1 for b in r2) for r1, r2 in zip(rings, rings[1:])]
    out = {"key_angle_deg": key, "joints_deg": rings, "notes": notes}
    if pairs:
        mn = min(pairs)
        ok = mn > 1e-6 and (min_stagger_deg is None or mn >= min_stagger_deg - 1e-9)
        out.update(stagger_by_pair_deg=pairs, min_stagger_deg=mn, staggered=ok)
        if mn <= 1e-6:
            notes.append("radial joints line up between adjacent rings (cruciform joints)")
    else:
        notes.append("one ring only: no stagger to check")
    return out


@tool("segment_crack_diagnosis", chapters="19", book_ref="sec:local-effects-build",
      summary="Probable cause of a crack or spall pattern in a segmental ring, as Chapter 19 reads it",
      params={"pattern": {"type": "string",
                          "enum": ["longitudinal_near_joint", "radial_mid_segment", "corner_spalling"],
                          "description": "observed pattern: longitudinal cracks near a joint, radial cracks at "
                                         "mid-segment, or spalling at segment corners"}},
      returns={"cause": "probable cause label", "remedy": "what the repair must address"})
def segment_crack_diagnosis(pattern):
    """Diagnostic reading of segment damage (Chapter 19, local effects and build quality): longitudinal cracks near
    a joint usually indicate bursting or eccentric thrust; radial cracks at mid-segment indicate flexure; corner
    spalling indicates lipping or point bearing. Repairs address the cause, and the build practice is corrected."""
    table = {"longitudinal_near_joint": ("bursting_or_eccentric_thrust",
                                         "bursting reinforcement and jack-shoe / joint contact detailing"),
             "radial_mid_segment": ("flexure", "the bending demand (ovalisation, load case)"),
             "corner_spalling": ("lipping_or_point_bearing", "build tolerance: lipping, stepping and packers")}
    cause, remedy = table[pattern]
    return {"cause": cause, "remedy": remedy, "notes": ["set acceptance against durability and watertightness"]}


# ---------------------------------------------------------------------------
# Durability and water
# ---------------------------------------------------------------------------

@tool("lining_cover_time", chapters="19", book_ref="fig:carbonation-cover",
      summary="Time for a carbonation or chloride front x = K sqrt(t) to reach the cover, and the cover for a life",
      params={"cover_mm": {"type": "number", "exclusiveMinimum": 0, "description": "cover to the reinforcement (mm)"},
              "k_mm_per_sqrt_yr": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                   "description": "penetration coefficient K (mm per square root of year)"},
              "nominal_cover_mm": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                   "description": "reference (nominal) cover c_nom (mm)"},
              "nominal_time_years": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                     "description": "time the front takes to reach the nominal cover (years)"},
              "design_life_years": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                    "description": "design life (years), optional"}},
      returns={"time_to_cover_years": "time for the front to reach the cover (years)",
               "time_ratio": "t/t_nom = (c/c_nom)^2 (-)", "k_mm_per_sqrt_yr": "K used (mm/yr^0.5)",
               "cover_for_life_mm": "cover the front reaches at the design life, K sqrt(life) (mm)",
               "reaches_within_life": "true if the front reaches the cover within the design life"})
def lining_cover_time(cover_mm, k_mm_per_sqrt_yr=None, nominal_cover_mm=None, nominal_time_years=None,
                      design_life_years=None):
    """Chapter 19: a carbonation or chloride front advances as x = K sqrt(t), so the time to reach a cover c is
    (c/K)^2 and scales with the square of the cover: a cover 20 % short is reached in 64 % of the time. Give K, or a
    nominal cover with the time to reach it (K is then c_nom/sqrt(t_nom)); a nominal cover alone gives the time
    ratio only. Units: mm, years."""
    if k_mm_per_sqrt_yr is not None and nominal_cover_mm is not None and nominal_time_years is not None:
        k2 = nominal_cover_mm / math.sqrt(nominal_time_years)
        if abs(k2 - k_mm_per_sqrt_yr) > 0.02 * k_mm_per_sqrt_yr:
            raise ToolError(f"K = {k_mm_per_sqrt_yr:g} disagrees with the reference cover and time "
                            f"(K = {k2:.3g} mm/yr^0.5)")
    k = k_mm_per_sqrt_yr
    if k is None and nominal_cover_mm is not None and nominal_time_years is not None:
        k = nominal_cover_mm / math.sqrt(nominal_time_years)
    if k is None and nominal_cover_mm is None:
        raise ToolError("the penetration coefficient K, or a reference cover with the time to reach it, is needed")
    out = {"notes": ["x = K sqrt(t): K, or a reference cover with its time, must be supplied"]}
    if nominal_cover_mm is not None:
        out["time_ratio"] = (cover_mm / nominal_cover_mm) ** 2
    if k is not None:
        out["k_mm_per_sqrt_yr"] = k
        out["time_to_cover_years"] = (cover_mm / k) ** 2
        if design_life_years is not None:
            out["cover_for_life_mm"] = k * math.sqrt(design_life_years)
            out["reaches_within_life"] = out["time_to_cover_years"] < design_life_years
    return out


def _submerged_area(r, h):
    """Area of a circle of radius r below a horizontal line at height h above its centre."""
    if h >= r:
        return math.pi * r * r
    if h <= -r:
        return 0.0
    return r * r * (math.pi - math.acos(h / r)) + h * math.sqrt(r * r - h * h)


@tool("lining_water_load", chapters=["19", "7"], book_ref="sec:drained-tanked-systems",
      summary="Water pressure, hoop thrust and empty-tunnel uplift of a drained or tanked lining below a water table",
      params={"system": {"type": "string", "enum": ["drained", "tanked"],
                         "description": "drained (drainage layer to a sump) or tanked (membrane, full head)"},
              "axis_depth_m": {"type": "number", "exclusiveMinimum": 0,
                               "description": "depth of the tunnel AXIS below the ground surface (m)"},
              "water_table_depth_m": {"type": "number", "minimum": 0,
                                      "description": "depth of the DESIGN water table below the ground surface (m): "
                                                     "the recovered long-term level, not the construction drawdown"},
              "extrados_radius_m": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "OUTER radius of the lining (m)"},
              "thickness_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                              "description": "lining thickness (m), for the self-weight in the uplift check"},
              "gamma_w_kn_m3": {"type": "number", "exclusiveMinimum": 0, "default": 9.81,
                                "description": "unit weight of water (kN/m3)"},
              "gamma_c_kn_m3": {"type": "number", "exclusiveMinimum": 0, "default": 25.0,
                                "description": "unit weight of the lining concrete (kN/m3)"},
              "overburden_kn_m": {"type": "number", "minimum": 0, "default": 0.0,
                                  "description": "weight of the ground above and any other permanent downward load "
                                                 "resisting uplift (kN per m of tunnel); 0 = lining weight only"}},
      returns={"head_axis_m": "water head at the axis (m)", "p_crown_kpa": "pressure at the crown (kPa)",
               "p_axis_kpa": "pressure at the axis level (kPa)", "p_invert_kpa": "pressure at the invert (kPa)",
               "hoop_thrust_kn_m": "thrust from the mean water pressure, p_axis r_e (kN/m); only when the ring "
                                   "is fully submerged (water table at or above the crown)",
               "buoyancy_kn_m": "upward water force on the empty tunnel (kN/m)",
               "lining_weight_kn_m": "lining self-weight (kN/m)",
               "uplift_fos": "(lining weight + overburden_kn_m) / buoyancy (-); excludes the ground above unless "
                             "overburden_kn_m is given"})
def lining_water_load(system, axis_depth_m, water_table_depth_m, extrados_radius_m, thickness_m=None,
                      gamma_w_kn_m3=9.81, gamma_c_kn_m3=25.0, overburden_kn_m=0.0):
    """Chapters 19 and 7: a tanked lining resists the full hydrostatic head, 9.81 kPa per metre of head, rising from
    crown to invert; a drained lining with working drains carries little water pressure (taken here as zero). The
    head is taken at the recovered water table. Returns the pressures, the thrust p_axis r_e of the mean water
    pressure (fully submerged ring only), and, for a tanked lining, the uplift check of the empty tunnel: buoyancy
    gamma_w x submerged area against the lining weight plus overburden_kn_m. The ground above counts only if given
    in overburden_kn_m. Units: m, kN/m3, kPa, kN/m."""
    if extrados_radius_m >= axis_depth_m:
        raise ToolError("the lining extrados reaches the ground surface: check the axis depth and the radius")
    if thickness_m is not None and thickness_m >= extrados_radius_m:
        raise ToolError("lining thickness not less than the extrados radius")
    h = axis_depth_m - water_table_depth_m           # water table above the axis
    r = extrados_radius_m
    notes = []
    tanked = system == "tanked"
    if tanked:
        pc, pa, pi_ = (gamma_w_kn_m3 * max(h - r, 0.0), gamma_w_kn_m3 * max(h, 0.0), gamma_w_kn_m3 * max(h + r, 0.0))
        buoy = gamma_w_kn_m3 * _submerged_area(r, h)
    else:
        pc = pa = pi_ = buoy = 0.0
        notes.append("drained: water pressure taken as zero (book: the lining carries little water pressure while "
                     "the drains work); permanent pumping and drain maintenance are the price")
    out = {"head_axis_m": h, "p_crown_kpa": pc, "p_axis_kpa": pa, "p_invert_kpa": pi_,
           "buoyancy_kn_m": buoy, "notes": notes}
    if h >= r or not tanked:
        out["hoop_thrust_kn_m"] = pa * r
    else:
        notes.append("water table below the crown: the ring is not fully submerged, p_axis is not the mean pressure "
                     "round it, and the thrust p_axis r_e is not returned")
    if thickness_m is not None:
        w = gamma_c_kn_m3 * math.pi * (r * r - (r - thickness_m) ** 2)
        out["lining_weight_kn_m"] = w
        if buoy > 0:
            out["uplift_fos"] = (w + overburden_kn_m) / buoy
            if overburden_kn_m == 0:
                notes.append("uplift_fos counts the lining weight only: add the weight of the ground above in "
                             "overburden_kn_m (the check matters in shallow ground)")
            elif out["uplift_fos"] < 1:
                notes.append("the empty tunnel floats: buoyancy exceeds the lining weight plus the overburden given")
    return out
