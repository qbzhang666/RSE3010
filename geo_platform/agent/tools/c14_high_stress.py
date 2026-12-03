"""Chapter 14: squeezing, swelling and high-stress ground.

The deformation allowance for a yielding support in squeezing ground, the swelling-pressure screen, the arc of a
spalling notch, the energy demand of an ejected slab, the capacity and displacement compatibility of a yielding
support system, and the loading-system stiffness criterion for stable or violent failure. The book computes these
only in its figure scripts (tools/figs/f5.py: squeezing_allowance, spalling_notch, burst_energy, burst_stiffness),
so they are reimplemented here. The Hoek-Marinos strain and the Martin spalling depth are Chapter 15 tools.
"""

from __future__ import annotations

import math

from ..core import ToolError, tool

G = 9.81  # m/s2

# Table tab:squeezing-classification (Chapter 15), lower bound inclusive
_CLASSES = ((1.0, "few_problems"), (2.5, "minor"), (5.0, "severe"), (10.0, "very_severe"), (math.inf, "extreme"))
# Section sec:squeezing-strategy: the strategy the chapter attaches to each class
_STRATEGY = {
    "few_problems": ("none", "few support problems (tab:squeezing-classification)"),
    "minor": ("resist_viable", "resist (stiff, strong support) is viable only in this class and rapidly becomes "
                               "uneconomic as convergence is suppressed; the chapter prescribes no single strategy here"),
    "severe": ("yield", "yield: sliding sets, deformation slots or yielding bolts with an over-excavation allowance"),
    "very_severe": ("yield", "yield with reprofiling planned from the outset; avoid (realign) where the zone is local"),
    "extreme": ("yield", "conventional support cannot succeed: yield with planned, repeated reprofiling, or avoid "
                         "(realign or change depth)"),
}


def _squeeze_class(strain_pct: float) -> str:
    for hi, name in _CLASSES:
        if strain_pct < hi:
            return name
    return "extreme"


@tool("squeezing_allowance_radial", chapters="14", book_ref="sec:squeezing-strategy",
      summary="Radial over-excavation allowance in squeezing ground: closure strain x radius, mean and percentile",
      params={"a_m": {"type": "number", "exclusiveMinimum": 0,
                      "description": "tunnel RADIUS a (m), not the diameter"},
              "strain_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100,
                             "description": "predicted closure strain u/a of the mean (deterministic) estimate, in "
                                            "PER CENT (3.7 for 3.7 %), not a fraction"},
              "percentile_strain_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100, "default": None,
                                        "description": "closure strain at an upper percentile of the prediction "
                                                       "(per cent), e.g. the 84th percentile; optional"},
              "percentile": {"type": "number", "exclusiveMinimum": 50, "exclusiveMaximum": 100, "default": 84,
                             "description": "which percentile percentile_strain_pct is (label only)"}},
      returns={"allowance_mm": "radial allowance at the mean strain, eps x a (mm)",
               "squeezing_class": "class of the mean strain (Table tab:squeezing-classification)",
               "strategy": "strategy the chapter attaches to that class: none, resist_viable (minor class: resist is "
                           "viable only here) or yield (normal answer from the severe class up)",
               "strategy_note": "the strategy in words",
               "percentile_allowance_mm": "radial allowance at the percentile strain (mm)",
               "percentile_class": "class of the percentile strain",
               "margin_mm": "difference the margin has to cover, percentile minus mean (mm)",
               "spans_class_boundary": "true if mean and percentile strains fall in different classes"})
def squeezing_allowance_radial(a_m, strain_pct, percentile_strain_pct=None, percentile=84):
    """Over-excavation allowance for a yielding support in squeezing ground (Chapter 14): a radial dimension equal to
    the predicted closure strain times the radius, allowance = (eps/100) a, with a margin for the scatter of the
    prediction taken from an upper-percentile strain. Strain in per cent, radius in m, allowance in mm. Returns the
    squeezing class of each strain and the strategy the chapter attaches to it. The allowance is radial; converting it
    to an enlarged design profile (crown, wall, invert) is a separate step."""
    notes = []
    if strain_pct < 0.3:
        notes.append("strain below 0.3 %: check that the strain was given in per cent and not as a fraction")
    cls = _squeeze_class(strain_pct)
    strat, strat_note = _STRATEGY[cls]
    out = {"allowance_mm": strain_pct / 100 * a_m * 1000, "squeezing_class": cls, "strategy": strat,
           "strategy_note": strat_note}
    if percentile_strain_pct is not None:
        if percentile_strain_pct < strain_pct:
            raise ToolError(f"the {percentile:g}th-percentile strain ({percentile_strain_pct:g} %) is below the mean "
                            f"({strain_pct:g} %): with the strain rising monotonically as the rock mass parameters "
                            "worsen, an upper percentile cannot lie below the strain at mean parameters; the request "
                            "is self-contradictory (are the two values swapped?)")
        pcls = _squeeze_class(percentile_strain_pct)
        pa = percentile_strain_pct / 100 * a_m * 1000
        out.update(percentile_allowance_mm=pa, percentile_class=pcls, margin_mm=pa - out["allowance_mm"],
                   spans_class_boundary=pcls != cls)
        if pcls != cls:
            notes.append(f"the {percentile:g}th percentile lies in the {pcls} class, the mean in the {cls} class: "
                         "the margin spans a class boundary and may change the strategy")
    if cls in ("very_severe", "extreme"):
        notes.append("plan reprofiling from the outset; consider avoiding the zone if it is localised")
    if cls == "extreme":
        notes.append("strain above 10 %: conventional support cannot succeed")
    out["notes"] = notes
    return out


_SWELL = {
    "smectite_mudrock": {"low": 0.1, "high": 2.0, "text": "0.1 to 2 MPa"},
    "anhydrite": {"low": None, "high": None, "text": "several MPa"},
}


@tool("swelling_pressure_screen", chapters="14", book_ref="sec:swelling-ground",
      summary="Screen a measured swelling pressure against the chapter's indicative magnitudes and remedies",
      params={"rock_type": {"type": "string", "enum": list(_SWELL),
                            "description": "smectite_mudrock (swells on wetting) or anhydrite (converts to gypsum)"},
              "swelling_pressure_mpa": {"type": "number", "exclusiveMinimum": 0,
                                        "description": "swelling pressure from oedometer swelling tests on core (MPa)"}},
      returns={"indicative_range": "indicative magnitude for the rock type, as printed",
               "indicative_low_mpa": "lower end of the mudrock range (MPa), null for anhydrite",
               "indicative_high_mpa": "upper end of the mudrock range (MPa), null for anhydrite",
               "position": "smectite mudrock: below, within or above the printed 0.1 to 2 MPa; anhydrite: "
                           "not_applicable (the book prints only 'several MPa', no numeric range)",
               "remedies": "the chapter's remedies in order: keep water away, then resist or accommodate"})
def swelling_pressure_screen(rock_type, swelling_pressure_mpa):
    """Swelling screen of Chapter 14. Swelling pressure (oedometer tests on core) continues for years and concentrates
    at the invert. Indicative magnitudes: 0.1 to 2 MPa for smectite-bearing mudrocks, several MPa for
    anhydrite-bearing rock; towards the upper end a compressible layer becomes the practical choice over a heavy
    invert. Returns where the measured value lies; the choice between resisting and accommodating stays with the
    engineer. Not a squeezing check: squeezing is a different mechanism with different remedies."""
    p = swelling_pressure_mpa
    r = _SWELL[rock_type]
    notes = ["pressure concentrates at the invert, where water collects"]
    if rock_type == "smectite_mudrock":
        lo, hi = r["low"], r["high"]
        position = "below" if p < lo else ("within" if p <= hi else "above")
        if position == "above":
            notes.append(f"{p:g} MPa exceeds the indicative 2 MPa for smectite mudrocks: check for anhydrite or the "
                         "test")
    else:
        position = "not_applicable"
        notes.append("the book gives anhydrite-bearing rock only as 'several MPa', with no numeric range to compare "
                     "against")
    return {"indicative_range": r["text"], "indicative_low_mpa": r["low"], "indicative_high_mpa": r["high"],
            "position": position,
            "remedies": ["keep water away from the rock",
                         "resist the pressure with a heavy invert",
                         "accommodate the strain with a compressible layer (practical towards the upper end)"],
            "notes": notes}


@tool("spalling_notch_arc", chapters="14", book_ref="sec:brittle-failure",
      summary="Boundary arc of a circular opening where the Kirsch tangential stress exceeds the spalling initiation level",
      params={"sigma1_mpa": {"type": "number", "exclusiveMinimum": 0,
                             "description": "major far-field stress in the plane of the section (MPa)"},
              "sigma3_mpa": {"type": "number",
                             "description": "minor far-field stress in the plane of the section (MPa)"},
              "ucs_mpa": {"type": "number", "exclusiveMinimum": 0,
                          "description": "laboratory unconfined compressive strength of the intact rock (MPa)"},
              "rock_mass": {"type": "string",
                            "enum": ["massive", "moderately_jointed", "closely_jointed", "highly_fractured", "weak",
                                     "anisotropic"],
                            "description": "rock mass condition; the method applies to massive or moderately "
                                           "jointed strong rock only (not closely jointed, highly fractured, weak "
                                           "or anisotropic rock masses)"},
              "initiation_ratio": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": 0.4,
                                   "description": "spalling initiation as sigma_theta/UCS (the chapter's 0.4)"}},
      returns={"sigma_max_mpa": "maximum boundary tangential stress 3 sigma1 - sigma3 (MPa)",
               "sigma_min_boundary_mpa": "minimum boundary tangential stress 3 sigma3 - sigma1 (MPa)",
               "sigma_max_over_ucs": "sigma_max/UCS (-)", "spalling": "true if sigma_max exceeds the initiation level",
               "half_angle_deg": "half-width of the overstressed arc either side of the normal to sigma1 (deg)",
               "arc_deg": "total angular width of each notch (deg)"})
def spalling_notch_arc(sigma1_mpa, sigma3_mpa, ucs_mpa, rock_mass, initiation_ratio=0.4):
    """Brittle spalling (Chapter 14): notches form on the sides of a CIRCULAR opening normal to sigma1, where the
    ELASTIC (Kirsch) tangential stress sigma_theta = (s1 + s3) - 2 (s1 - s3) cos 2theta (theta from the sigma1
    direction) exceeds about 0.4 UCS. Returns the overstressed half-angle about the normal to sigma1. Massive to
    moderately jointed strong rock with stress-driven failure only; not weak, closely jointed, highly fractured or
    anisotropic rock masses (Ch 14 sec:brittle-failure; Ch 15 sec:screening-brittle). The depth of the notch
    (Martin's relation) is a Chapter 15 tool."""
    if rock_mass in ("closely_jointed", "highly_fractured", "weak", "anisotropic"):
        raise ToolError(f"rock mass '{rock_mass}': brittle spalling applies to massive to moderately jointed strong "
                        "rock in which failure is stress-driven, not to weak, closely jointed, highly fractured or "
                        "anisotropic rock masses")
    if sigma3_mpa > sigma1_mpa:
        raise ToolError("sigma3 exceeds sigma1: sigma1 must be the major stress in the plane of the section")
    s1, s3 = sigma1_mpa, sigma3_mpa
    thr = initiation_ratio * ucs_mpa
    smax, smin = 3 * s1 - s3, 3 * s3 - s1
    notes = []
    if s1 == s3:
        half = 90.0 if 2 * s1 > thr else 0.0
    else:
        c = (s1 + s3 - thr) / (2 * (s1 - s3))
        if c >= 1:
            half = 90.0
        elif c <= -1:
            half = 0.0
        else:
            half = 90.0 - 0.5 * math.degrees(math.acos(c))
    if half >= 90.0:
        notes.append("the whole boundary exceeds the initiation level")
    if smin < 0:
        notes.append(f"tension {smin:.1f} MPa on the boundary in the sigma1 direction")
    return {"sigma_max_mpa": smax, "sigma_min_boundary_mpa": smin, "sigma_max_over_ucs": smax / ucs_mpa,
            "spalling": smax > thr, "half_angle_deg": half, "arc_deg": 2 * half, "notes": notes}


@tool("burst_energy_demand", chapters="14", book_ref="sec:rockburst-support",
      summary="Energy demand of an ejected slab per unit area, E = rho t v^2 / 2, plus gravity work from the back",
      params={"slab_thickness_m": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "thickness t of the ejected slab (m)"},
              "density_kg_m3": {"type": "number", "minimum": 1000, "maximum": 5000,
                                "description": "rock DENSITY rho (kg/m3), not the unit weight in kN/m3"},
              "ejection_velocity_m_s": {"type": "number", "exclusiveMinimum": 0,
                                        "description": "ejection velocity v (m/s), commonly a few m/s"},
              "from_back": {"type": "boolean", "default": False,
                            "description": "true if the slab falls from the back (roof): gravity work is added"},
              "support_displacement_mm": {"type": "number", "minimum": 0, "default": None,
                                          "description": "displacement of the support over which gravity does work "
                                                         "(mm); needed when from_back is true"}},
      returns={"kinetic_kj_m2": "kinetic energy per unit area (kJ/m2)",
               "gravity_kj_m2": "gravity work rho g t delta for a slab from the back (kJ/m2)",
               "demand_kj_m2": "total energy demand per unit area (kJ/m2)"})
def burst_energy_demand(slab_thickness_m, density_kg_m3, ejection_velocity_m_s, from_back=False,
                        support_displacement_mm=None):
    """Dynamic support demand (Chapter 14): kinetic energy of ejected rock per unit area of surface,
    E = 0.5 rho t v^2, for a slab of thickness t and density rho ejected at v. Where the slab falls from the back the
    work done by gravity over the support's displacement, rho g t delta, adds to it. The velocity is assumed rather
    than measured and enters squared, so it is the dominant uncertainty. Units: m, kg/m3, m/s -> kJ/m2."""
    ke = 0.5 * density_kg_m3 * slab_thickness_m * ejection_velocity_m_s ** 2 / 1000
    gw = 0.0
    notes = []
    if from_back:
        if support_displacement_mm is None:
            raise ToolError("a slab falling from the back needs the support displacement over which gravity does "
                            "work (support_displacement_mm)")
        gw = density_kg_m3 * G * slab_thickness_m * support_displacement_mm / 1000 / 1000
    elif support_displacement_mm:
        notes.append("support displacement ignored: gravity work is added only for a slab falling from the back")
    if slab_thickness_m > 2:
        notes.append(f"slab thickness {slab_thickness_m:g} m is unusually thick for an ejected slab: check that it "
                     "was given in m and not in mm")
    if ejection_velocity_m_s > 10:
        notes.append(f"v = {ejection_velocity_m_s:g} m/s is high; ejection velocities are commonly a few m/s")
    notes.append("the ejection velocity is assumed and enters squared: it dominates the uncertainty")
    return {"kinetic_kj_m2": ke, "gravity_kj_m2": gw, "demand_kj_m2": ke + gw, "notes": notes}


@tool("burst_support_check", chapters=["14", "E"], book_ref="sec:rockburst-support",
      summary="Energy capacity of a yielding bolt pattern per unit area and displacement compatibility of the system",
      params={"bolt_kind": {"type": "string", "enum": ["yielding", "stiff_rebar"],
                            "description": "yielding (energy-absorbing) bolt, or a stiff grouted rebar"},
              "bolt_energy_kj": {"type": "number", "exclusiveMinimum": 0,
                                 "description": "energy absorption of one bolt (kJ), typically 20 to 50 kJ; "
                                                "not its load capacity in kN"},
              "bolt_spacing_m": {"type": "number", "exclusiveMinimum": 0,
                                 "description": "bolt spacing on a square pattern (m), or the circumferential "
                                                "spacing if ring_spacing_m is given"},
              "ring_spacing_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                 "description": "longitudinal spacing (m) if the pattern is not square"},
              "bolt_displacement_mm": {"type": "number", "exclusiveMinimum": 0,
                                       "description": "displacement over which the bolt absorbs its energy (mm)"},
              "mesh_displacement_mm": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                       "description": "displacement at which the mesh tears (mm), if mesh is used"},
              "shotcrete_displacement_mm": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                            "description": "displacement at which the sprayed concrete cracks and "
                                                           "sheds (mm), if used"},
              "demand_kj_m2": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "energy demand per unit area (kJ/m2), from burst_energy_demand"}},
      returns={"capacity_kj_m2": "rated bolt energy per unit area of surface, E_bolt/(s1 s2) (kJ/m2); NOT available "
                                 "to the system when compatible is false (the bolt achieves nothing behind an "
                                 "element that fails first)",
               "capacity_over_demand": "capacity/demand (-), if a demand is given; null when compatible is false, "
                                       "because the rated capacity is then not available",
               "system_displacement_mm": "displacement the whole system can follow: the smallest element capacity (mm)",
               "governing_element": "bolt, mesh or shotcrete: the element that limits the displacement",
               "compatible": "true if every retention element deforms through the bolt's displacement",
               "energy_ok": "true if capacity >= demand and the system is compatible"})
def burst_support_check(bolt_kind, bolt_energy_kj, bolt_spacing_m, bolt_displacement_mm, ring_spacing_m=None,
                        mesh_displacement_mm=None, shotcrete_displacement_mm=None, demand_kj_m2=None):
    """Dynamic support capacity (Chapter 14 and Table tab:support-props): yielding bolts rated in kJ (20 to 50 kJ
    typical) give a capacity per unit area E_bolt/(s1 s2). System compatibility governs: every element must deform
    through the same displacement, so the system is limited by the element with the smallest displacement capacity
    (mesh tearing, sprayed concrete shedding); the retention system is usually the weak link. A stiff high-capacity
    bolt absorbs almost nothing, so it is refused."""
    if bolt_kind == "stiff_rebar":
        raise ToolError("a stiff grouted rebar accommodates almost no displacement and absorbs almost no energy; "
                        "dynamic support needs yielding (energy-absorbing) elements rated in kJ, not kN")
    s2 = bolt_spacing_m if ring_spacing_m is None else ring_spacing_m
    cap = bolt_energy_kj / (bolt_spacing_m * s2)
    elems = {"bolt": bolt_displacement_mm}
    if mesh_displacement_mm is not None:
        elems["mesh"] = mesh_displacement_mm
    if shotcrete_displacement_mm is not None:
        elems["shotcrete"] = shotcrete_displacement_mm
    gov = min(elems, key=elems.get)
    sysd = elems[gov]
    compatible = all(v >= bolt_displacement_mm for v in elems.values())
    notes = []
    if not compatible:
        notes.append(f"the system is limited to {sysd:g} mm by the {gov}; the bolt's energy over "
                     f"{bolt_displacement_mm:g} mm is not available behind it")
    if not 20 <= bolt_energy_kj <= 50:
        notes.append("bolt energy outside the 20 to 50 kJ typical of energy-absorbing bolts (tab:support-props)")
    out = {"capacity_kj_m2": cap, "system_displacement_mm": sysd, "governing_element": gov,
           "compatible": compatible, "notes": notes}
    if demand_kj_m2 is not None:
        out.update(demand_kj_m2=demand_kj_m2, capacity_over_demand=cap / demand_kj_m2 if compatible else None,
                   energy_ok=bool(cap >= demand_kj_m2 and compatible))
        if not compatible:
            notes.append("capacity_over_demand withheld: the rated bolt capacity is not available to an "
                         "incompatible system")
    return out


@tool("burst_stiffness_check", chapters="14", book_ref="sec:energy-stability",
      summary="Stable or violent failure: loading-system stiffness against the post-peak stiffness of the failing rock",
      params={"k_surround_mn_m": {"type": "number", "exclusiveMinimum": 0,
                                  "description": "unloading stiffness of the surrounding rock mass or loading "
                                                 "system (MN/m)"},
              "k_post_peak_mn_m": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "magnitude of the post-peak (softening) stiffness of the failing "
                                                  "volume (MN/m), entered as a positive number"},
              "peak_load_mn": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "peak load of the failing volume (MN), for the excess energy"}},
      returns={"stable": "true if the surround is stiffer than the post-peak slope (failure controlled)",
               "stiffness_ratio": "k_surround/k_post_peak (-); above 1 is stable",
               "excess_energy_mj": "area between the surround unloading line and the post-peak line from the peak "
                                   "to zero load, F_p^2/2 (1/k_s - 1/k_pp) (MJ); 0 if stable. Linear softening to "
                                   "zero load (no residual strength) assumed; this expression is the area of the "
                                   "shaded region of fig:burst-stiffness and is not printed in the book"})
def burst_stiffness_check(k_surround_mn_m, k_post_peak_mn_m, peak_load_mn=None):
    """Relative stiffness criterion of Chapter 14 (the same as for yielding and bursting pillars): if the surrounding
    rock (loading system) is stiffer than the post-peak stiffness of the failing volume, load sheds gradually and
    failure is controlled; if softer, it unloads faster than the failing volume sheds strength and the excess energy,
    the area between the two unloading lines from the peak, drives a violent failure. The verdict is the book's
    criterion; the excess energy is an idealisation of the schematic figure (linear softening to zero load, no
    residual strength) that the book does not print as an equation. Units: MN/m, MN -> MJ."""
    ratio = k_surround_mn_m / k_post_peak_mn_m
    stable = ratio > 1.0
    out = {"stable": stable, "stiffness_ratio": ratio, "notes": []}
    if abs(ratio - 1.0) < 0.1:
        out["notes"].append("stiffnesses within 10 %: the outcome is marginal")
    if peak_load_mn is not None:
        out["notes"].append("excess energy assumes linear softening to zero load (no residual strength); the book "
                            "prints no equation for it")
        out["excess_energy_mj"] = 0.0 if stable else 0.5 * peak_load_mn ** 2 * (1 / k_surround_mn_m -
                                                                                 1 / k_post_peak_mn_m)
    return out
