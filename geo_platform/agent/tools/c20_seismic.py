"""Chapter 20: seismic and dynamic design.

Free-field strain from the particle velocity (Newmark), full-slip ovaling of a circular lining against the
flexibility ratio (Wang 1993, with the book's F of Appendix D), Rayleigh damping for a dynamic model, the
fault-crossing screen and the buoyancy screen for liquefiable ground, and the split between shaking and ground
failure. The ovaling and damping relations follow the figure script tools/figs/f7.py (ovaling_flexibility,
rayleigh_damping); the ratios C and F reuse geo_platform.lining, the code of the companion application.
"""

from __future__ import annotations

import math

from ... import lining
from ..core import ToolError, tool

_SETTINGS = ("uniform_ground", "portal", "junction", "stiffness_transition", "shaft", "station_box",
             "fault_crossing")
_INTERACTION = {"portal", "junction", "stiffness_transition", "shaft", "station_box"}


@tool("seismic_free_field_strain", chapters="20", book_ref="sec:hazard-deformation",
      summary="Free-field axial strain (Newmark) and shear strain from the peak particle velocity and the wave speed C_s",
      params={"pgv_m_s": {"type": "number", "exclusiveMinimum": 0,
                          "description": "peak particle velocity v_max (m/s), not mm/s or cm/s"},
              "cs_m_s": {"type": "number", "exclusiveMinimum": 0,
                         "description": "apparent shear-wave propagation velocity C_s (m/s), not km/s"},
              "incidence_deg": {"type": "number", "minimum": 0, "maximum": 90, "default": None,
                                "description": "angle between the wave and the tunnel axis (deg); omit for the worst case, 45"},
              "setting": {"type": "string", "enum": list(_SETTINGS), "default": "uniform_ground",
                          "description": "where the strain is imposed: uniform_ground along a running tunnel, or a "
                                         "portal, junction, stiffness_transition, shaft connection, station_box "
                                         "or fault_crossing"},
              "flexibility_ratio": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                    "description": "optional: the lining's flexibility ratio F (Appendix D), to check "
                                                   "that the lining is flexible relative to the ground"}},
      returns={"axial_strain": "free-field axial strain at the given incidence (-), worst case if none given",
               "axial_strain_max": "axial strain at the worst angle, 45 deg: v_max/(2 C_s) (-)",
               "shear_strain_max": "free-field shear strain that drives ovaling, v_max/C_s (-)",
               "incidence_deg": "angle used (deg)"})
def seismic_free_field_strain(pgv_m_s, cs_m_s, incidence_deg=None, setting="uniform_ground", flexibility_ratio=None):
    """Free-field deformation method (Chapter 20, after Newmark 1968): a shear wave of peak particle velocity v_max
    and speed C_s at angle theta to the axis gives an axial strain eps_a = (v_max/C_s) sin(theta) cos(theta), greatest
    at 45 deg where it is v_max/(2 C_s); the free-field shear strain for ovaling is v_max/C_s. Units m/s.
    Valid where the lining is flexible relative to the ground and the ground is uniform over a wavelength. Not valid
    at portals, junctions, shafts, station boxes or other stiffness transitions (interaction analysis), nor for fault
    rupture (permanent displacement)."""
    if setting in _INTERACTION:
        raise ToolError(f"free-field strain is unconservative at a {setting.replace('_', ' ')}: the deformation "
                        "concentrates at the interface, so an interaction (numerical) analysis is required")
    if setting == "fault_crossing":
        raise ToolError("fault rupture imposes permanent displacement, not transient strain: the free-field method "
                        "does not apply; design the crossing to accommodate the displacement")
    ratio = pgv_m_s / cs_m_s
    th = 45.0 if incidence_deg is None else float(incidence_deg)
    t = math.radians(th)
    notes = []
    if pgv_m_s > 3.0:
        notes.append("v_max above 3 m/s is far beyond recorded strong motion: check the units (m/s)")
    if cs_m_s < 50.0:
        notes.append("C_s below 50 m/s is implausibly low for a shear-wave speed: check the units (m/s)")
    if incidence_deg is None:
        notes.append("incidence unknown: the worst orientation, 45 deg, is taken")
    if flexibility_ratio is not None and flexibility_ratio < 7.0:
        notes.append(f"F = {flexibility_ratio:g} is below the 7 to 9 at which the lining distorts as the free field: "
                     "the lining is stiff relative to the ground, so imposing the free-field strain is outside the "
                     "condition the book states; consider an interaction analysis")
    return {"axial_strain": ratio * math.sin(t) * math.cos(t), "axial_strain_max": ratio / 2.0,
            "shear_strain_max": ratio, "incidence_deg": th, "notes": notes}


@tool("seismic_ovaling_full_slip", chapters=["20", "D"], book_ref="sec:simplified-seismic",
      summary="Full-slip ovaling of a circular lining (Wang): flexibility ratio, distortion relative to the free field, moment",
      params={"nu": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 0.5,
                     "description": "Poisson's ratio of the GROUND"},
              "flexibility_ratio": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                    "description": "the book's flexibility ratio F (Appendix D), if known; otherwise "
                                                   "give the lining and ground properties"},
              "radius_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                           "description": "RADIUS a of the opening (m), as in Appendix D; not the diameter"},
              "thickness_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                              "description": "SOLID lining thickness t (m); A = t and I = t^3/12 per metre. A "
                                             "segmental lining needs an effective I reduced for its joints (Ch 19): "
                                             "compute F for it and pass flexibility_ratio instead"},
              "e_lining_gpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "lining modulus E_l (GPa)"},
              "nu_lining": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "default": None,
                            "description": "lining Poisson's ratio nu_l"},
              "e_ground_mpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "ground modulus E (MPa), not GPa"},
              "shear_strain": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "free-field shear strain gamma_max (-), e.g. v_max/C_s; for the moment"},
              "section": {"type": "string", "enum": ["circular", "rectangular"], "default": "circular",
                          "description": "cross-section shape"}},
      returns={"flexibility_ratio": "book's F (-)", "compressibility_ratio": "book's C (-), if properties given",
               "wang_flexibility_ratio": "Wang's ratio F(1 - nu)/6 (-)", "k1": "full-slip coefficient K_1 (-)",
               "distortion_ratio": "lining distortion / free-field distortion (-)",
               "cavity_distortion_ratio": "unlined cavity limit 4(1 - nu) (-)",
               "conforms": "true if the lining distorts more than the free field",
               "moment_knm_m": "maximum moment K_1 E a^2 gamma/[6(1 + nu)] (kNm/m), if E, a and gamma given"})
def seismic_ovaling_full_slip(nu, flexibility_ratio=None, radius_m=None, thickness_m=None, e_lining_gpa=None,
                              nu_lining=None, e_ground_mpa=None, shear_strain=None, section="circular"):
    """Ovaling of a circular lining under free-field shear, full slip (Chapter 20, Wang 1993). The book's
    F = E a^3 (1 - nu_l^2)/(E_l I_l (1 - nu^2)) (Appendix D); Wang's ratio is F(1 - nu)/6,
    K_1 = 12(1 - nu)/(2 F_w + 5 - 6 nu), the distortion ratio (2/3) K_1 F_w equals 1 near F = 7 to 9 and tends to
    4(1 - nu) (an unlined cavity) for a flexible lining; the moment is K_1 E a^2 gamma_max/[6(1 + nu)]. Give F, or a,
    t, E_l, nu_l and E. Circular sections only: a rectangular box racks and needs a racking analysis."""
    if section != "circular":
        raise ToolError("the ovaling solution applies to a circular section only; a rectangular structure racks "
                        "rather than ovalises and needs a racking (frame-ground interaction) analysis")
    props = [radius_m, thickness_m, e_lining_gpa, nu_lining, e_ground_mpa]
    out = {}
    notes = []
    if all(v is not None for v in props):
        r = lining.ring_ratios(lining.Ring(radius_m, thickness_m, e_lining_gpa, nu_lining, e_ground_mpa, nu))
        if flexibility_ratio is not None and abs(flexibility_ratio - r["F"]) > 0.02 * r["F"]:
            raise ToolError(f"the flexibility ratio given, {flexibility_ratio:g}, disagrees with F = {r['F']:.3g} "
                            "from the lining and ground properties")
        f = r["F"]
        out["compressibility_ratio"] = r["C"]
        notes.append("F computed for a solid section (I = t^3/12); a segmental ring has a lower effective I")
    elif flexibility_ratio is not None:
        f = flexibility_ratio
    else:
        raise ToolError("the flexibility ratio F is needed, or all of radius_m, thickness_m, e_lining_gpa, "
                        "nu_lining and e_ground_mpa to compute it")
    fw = f * (1 - nu) / 6.0
    k1 = 12 * (1 - nu) / (2 * fw + 5 - 6 * nu)
    ratio = 2.0 / 3.0 * k1 * fw
    out.update(flexibility_ratio=f, wang_flexibility_ratio=fw, k1=k1, distortion_ratio=ratio,
               cavity_distortion_ratio=4 * (1 - nu), conforms=ratio > 1.0)
    if shear_strain is not None:
        if e_ground_mpa is None or radius_m is None:
            raise ToolError("the moment needs e_ground_mpa and radius_m as well as shear_strain")
        out["moment_knm_m"] = k1 * e_ground_mpa * radius_m ** 2 * shear_strain / (6 * (1 + nu)) * 1000.0
    notes.append("full slip: lower thrust and higher moment than no slip; check both interface conditions "
                 "(the no-slip solution is not part of this tool)")
    out["notes"] = notes
    return out


@tool("seismic_rayleigh_damping", chapters="20", book_ref="sec:dynamic-analysis",
      summary="Rayleigh damping coefficients a_R and b_R matching a target ratio at two frequencies, and the dip between",
      params={"target_damping_pct": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 100,
                                     "description": "target damping ratio (%), e.g. 5 for 5 % (not 0.05)"},
              "f1_hz": {"type": "number", "exclusiveMinimum": 0, "description": "lower matching frequency (Hz), not rad/s"},
              "f2_hz": {"type": "number", "exclusiveMinimum": 0, "description": "upper matching frequency (Hz), not rad/s"},
              "f_check_hz": {"type": "number", "exclusiveMinimum": 0, "default": None,
                             "description": "optional frequency (Hz) at which to report the damping"}},
      returns={"a_r_per_s": "mass-proportional coefficient a_R (1/s)", "b_r_s": "stiffness-proportional coefficient b_R (s)",
               "damping_min_pct": "lowest damping, between the two frequencies (%)",
               "f_min_hz": "frequency of the lowest damping, sqrt(f1 f2) (Hz)",
               "damping_at_check_pct": "damping at f_check (%), if given"})
def seismic_rayleigh_damping(target_damping_pct, f1_hz, f2_hz, f_check_hz=None):
    """Rayleigh damping (Chapter 20): the damping ratio at circular frequency omega is a_R/(2 omega) + b_R omega/2.
    Matching the target xi at omega_1 and omega_2 gives a_R = 2 xi omega_1 omega_2/(omega_1 + omega_2) and
    b_R = 2 xi/(omega_1 + omega_2). The ratio falls below the target between the two frequencies and rises above it
    outside them, so choose them to bracket the range that matters and state them. Frequencies in Hz."""
    if f2_hz <= f1_hz:
        raise ToolError("the two matching frequencies must differ, with f2_hz above f1_hz")
    xi = target_damping_pct / 100.0
    w1, w2 = 2 * math.pi * f1_hz, 2 * math.pi * f2_hz
    a_r = 2 * xi * w1 * w2 / (w1 + w2)
    b_r = 2 * xi / (w1 + w2)
    out = {"a_r_per_s": a_r, "b_r_s": b_r, "damping_min_pct": math.sqrt(a_r * b_r) * 100.0,
           "f_min_hz": math.sqrt(f1_hz * f2_hz), "notes": []}
    if f_check_hz is not None:
        w = 2 * math.pi * f_check_hz
        out["damping_at_check_pct"] = (a_r / (2 * w) + b_r * w / 2) * 100.0
        if not f1_hz <= f_check_hz <= f2_hz:
            out["notes"].append("check frequency outside the matching pair: damping above the target")
    if target_damping_pct < 1.0:
        out["notes"].append("target below 1 %: confirm the value is a percentage, not a fraction")
    return out


@tool("seismic_fault_crossing_screen", chapters="20", book_ref="sec:permanent-displacement",
      summary="Screen of the ways to accommodate fault displacement: oversize margin, articulation, ductile, accept and repair",
      params={"displacement_m": {"type": "number", "exclusiveMinimum": 0, "description": "expected fault displacement (m)"},
              "clearance_m": {"type": "number", "minimum": 0,
                              "description": "clearance an enlarged section provides around the operating envelope (m)"},
              "location_constrained": {"type": "boolean",
                                       "description": "true if WHERE the rupture will cross the alignment is well "
                                                      "constrained"},
              "zone_narrow": {"type": "boolean", "default": None,
                              "description": "true if the fault zone is narrow, false if wide; omit if not known. "
                                             "Articulation needs a narrow zone AND a well-constrained location"},
              "zone_width_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "width of the zone within which the rupture may cross (m)"},
              "small_fraction_max": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 0.5,
                                     "description": "largest displacement/clearance ratio counted as 'small relative "
                                                    "to the clearance' (-). The book gives no number; 0.5 is this "
                                                    "screen's assumption, state it with the result"},
              "ductile_capacity_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                     "description": "offset a ductile lining can spread without collapse (m), from the "
                                                    "lining design; the book gives no general value. Omit if unknown"}},
      returns={"displacement_clearance_ratio": "displacement / clearance (-)",
               "oversize_ok": "displacement small relative to the clearance (ratio <= small_fraction_max)",
               "oversize_margin_m": "clearance - displacement (m)",
               "enlarged_length_min_m": "least length of enlarged section: the rupture zone width (m)",
               "articulation_suitable": "true for a narrow zone with a well-constrained location; null if unknown",
               "ductile_suitable": "displacement within the stated ductile capacity; null if no capacity given",
               "options_not_ruled_out": "options the screen leaves open (suitable or unknown)"})
def seismic_fault_crossing_screen(displacement_m, clearance_m, location_constrained, zone_narrow=None,
                                  zone_width_m=None, small_fraction_max=0.5, ductile_capacity_m=None):
    """Fault crossing (Chapter 20): no lining resists rupture, so the design accommodates it. Oversizing works only
    while the displacement is small relative to the clearance (displacement/clearance <= small_fraction_max, an
    assumption to state) and the enlarged section spans the whole zone in which the rupture may cross; articulation
    suits a narrow zone whose location is well constrained; a ductile lining spreads a modest offset but not a large
    one; accept and repair remains where the displacement is large or its location poorly known. Lengths in m."""
    margin = clearance_m - displacement_m
    ratio = displacement_m / clearance_m if clearance_m > 0 else math.inf
    over = ratio <= small_fraction_max
    notes = [f"'small relative to the clearance' taken as displacement/clearance <= {small_fraction_max:g}; "
             "the book gives no number"]
    if not over and margin > 0:
        notes.append("the displacement fits within the clearance but is not small relative to it: oversizing is "
                     "marginal")
    if not location_constrained or zone_narrow is False:
        art = False
    elif zone_narrow:
        art = True
    else:
        art = None
        notes.append("articulation needs a narrow zone as well as a constrained location: state whether the zone "
                     "is narrow")
    if ductile_capacity_m is None:
        duct = None
        notes.append("a ductile lining spreads a modest offset but cannot absorb a large one; the book gives no "
                     "threshold, so give ductile_capacity_m to decide it")
    else:
        duct = displacement_m <= ductile_capacity_m
    opts = [o for o, ok in (("oversize", over), ("articulate", art is not False), ("ductile", duct is not False),
                            ("accept_and_repair", True)) if ok]
    if zone_width_m is None and over:
        notes.append("give the rupture zone width: the enlarged section must span all of it")
    out = {"displacement_clearance_ratio": ratio, "oversize_ok": over, "oversize_margin_m": margin,
           "articulation_suitable": art, "ductile_suitable": duct, "options_not_ruled_out": opts, "notes": notes}
    if zone_width_m is not None:
        out["enlarged_length_min_m"] = zone_width_m
    return out


@tool("seismic_buoyancy_screen", chapters="20", book_ref="sec:permanent-displacement",
      summary="Overall unit weight of a circular tunnel against the unit weight of liquefied soil (uplift screen)",
      params={"outer_radius_m": {"type": "number", "exclusiveMinimum": 0, "description": "OUTER radius (m), not the diameter"},
              "thickness_m": {"type": "number", "exclusiveMinimum": 0, "description": "lining thickness (m)"},
              "lining_unit_weight_kn_m3": {"type": "number", "exclusiveMinimum": 0, "maximum": 100,
                                           "description": "unit weight of the lining (kN/m3), not density in kg/m3"},
              "soil_unit_weight_kn_m3": {"type": "number", "exclusiveMinimum": 0, "maximum": 100,
                                         "description": "saturated unit weight of the liquefied soil (kN/m3)"},
              "internal_load_kn_m": {"type": "number", "minimum": 0, "default": 0.0,
                                     "description": "permanent internal weight per metre (kN/m), e.g. invert fill; "
                                                    "0 = the tunnel empty"}},
      returns={"weight_kn_m": "weight per metre, structure and contents (kN/m)",
               "overall_unit_weight_kn_m3": "weight / gross enclosed area (kN/m3)",
               "unit_weight_ratio": "overall / liquefied soil unit weight (-)",
               "uplift_tendency": "true if the tunnel is lighter than the liquefied soil"})
def seismic_buoyancy_screen(outer_radius_m, thickness_m, lining_unit_weight_kn_m3, soil_unit_weight_kn_m3,
                            internal_load_kn_m=0.0):
    """Liquefaction screen (Chapter 20): a shallow tunnel whose overall unit weight (structure and enclosed air
    together, weight per gross enclosed volume) is well below that of the liquefied soil can float. Circular
    section: W = gamma_l pi (R^2 - (R - t)^2) + internal load; overall unit weight W/(pi R^2). Assess the tunnel
    empty (internal_load 0) as well as in service."""
    if thickness_m >= outer_radius_m:
        raise ToolError("thickness must be less than the outer radius")
    w = lining_unit_weight_kn_m3 * math.pi * (outer_radius_m ** 2 - (outer_radius_m - thickness_m) ** 2)
    w += internal_load_kn_m
    g = w / (math.pi * outer_radius_m ** 2)
    notes = ["screen of the structure alone, for a shallow tunnel as in the book: the weight and shear resistance "
             "of the cover are ignored; the book's criterion is 'well below', so read unit_weight_ratio",
             "overall unit weight taken as weight / (pi R^2), the book's 'structure and enclosed air together'"]
    if internal_load_kn_m > 0:
        notes.append("assess the tunnel empty as well as in service")
    return {"weight_kn_m": w, "overall_unit_weight_kn_m3": g, "unit_weight_ratio": g / soil_unit_weight_kn_m3,
            "uplift_tendency": g < soil_unit_weight_kn_m3, "notes": notes}


_MECH = {
    "ground_shaking": ("transient_deformation",
                       "free-field deformation (axial, bending, ovaling or racking) and the flexibility ratio"),
    "fault_rupture": ("permanent_displacement",
                      "accommodate the displacement: oversize, articulate, ductile lining, or accept and repair"),
    "liquefaction": ("permanent_displacement",
                     "ground improvement or added weight against flotation; repeat the shaking check without confinement"),
    "landsliding": ("permanent_displacement",
                    "slope stability; accommodate the permanent displacement (critical at portals)"),
}


@tool("seismic_hazard_treatment", chapters="20", book_ref="sec:seismic-performance",
      summary="Whether a seismic mechanism is ground shaking (transient) or ground failure (permanent) and how it is checked",
      params={"mechanism": {"type": "string", "enum": list(_MECH),
                            "description": "ground_shaking, fault_rupture, liquefaction or landsliding"}},
      returns={"demand": "transient_deformation or permanent_displacement", "category": "shaking or ground_failure",
               "check": "how the book treats it"})
def seismic_hazard_treatment(mechanism):
    """Shaking against ground failure (Chapter 20): shaking imposes transient deformation the structure follows and
    recovers from; ground failure (fault rupture, liquefaction, landsliding) imposes permanent displacement the
    structure must accommodate. They are checked separately, not combined; ground failure can remove the
    confinement the shaking argument relies on, so the shaking check is repeated for the degraded ground."""
    demand, check = _MECH[mechanism]
    return {"demand": demand, "category": "shaking" if mechanism == "ground_shaking" else "ground_failure",
            "check": check,
            "notes": ["check shaking and ground failure separately; repeat the shaking check for degraded confinement"]}
