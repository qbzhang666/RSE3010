"""Chapter 23: mechanised tunnelling.

The face pressure over the face height of a closed-face machine, the annulus grout volume and the volume loss a
grout shortfall implies, advance rate from penetration rate and utilisation, the rotary specific energy of a
cutterhead, the disc spacing-to-penetration ratio and the intervention regime at a chamber pressure, with two
look-up tools for the chapter's judgement tables (machine selection, failure modes). The annulus equation and the
rotary specific energy e_s = 2 pi N T/(A u) are printed in sec:face-pressure-grouting and sec:machine-data; the
face-pressure profile over the face height exists only in the figure script tools/figs/f8.py (face_pressure). All are
implemented here; the golden tests check the numbers the chapter and its captions print.
"""

from __future__ import annotations

import math

from ..core import ToolError, tool

GAMMA_W = 10.0              # fig:face-pressure-profile is drawn with 10 kN/m3 water
GAMMA_MAX = 30.0            # above this a "unit weight" is almost certainly a density in kg/m3
UTIL_DIFFICULT_PCT = 20.0   # sec:performance-power: below 20 per cent in difficult ground
UTIL_GOOD_PCT = 50.0        # 40 to 50 per cent on a well-run drive in good ground
SPR_LOW, SPR_HIGH = 10.0, 20.0          # sec:cutterhead-tools: disc cutters work efficiently at s/p of 10 to 20
AIR_LOW_BAR, AIR_HIGH_BAR = 3.0, 4.0    # sec:guidance-interventions: compressed air limit of order 3 to 4 bar


# ---------------------------------------------------------------------------
# Face pressure over the face height
# ---------------------------------------------------------------------------


@tool("face_pressure_profile", chapters=["23", "F"], book_ref="fig:face-pressure-profile",
      summary="Closed-face (slurry or EPB) pressure over the face height: collapse and blow-out bounds at crown, "
              "axis and invert, the admissible crown and axis window, and a check of a target pressure",
      params={
          "crown_depth_m": {"type": "number", "exclusiveMinimum": 0,
                            "description": "depth of the CROWN below the ground surface (m), not the depth to the "
                                           "axis"},
          "face_height_m": {"type": "number", "exclusiveMinimum": 0,
                            "description": "face height = excavated DIAMETER (m), not the radius"},
          "gamma_kn_m3": {"type": "number", "exclusiveMinimum": 0,
                          "description": "total (bulk) unit weight of the ground (kN/m3, about 16 to 23 for soil), "
                                         "not a density in kg/m3 or t/m3"},
          "medium_gamma_kn_m3": {"type": "number", "exclusiveMinimum": 0,
                                 "description": "unit weight of the chamber medium (kN/m3, above that of water): "
                                                "bentonite slurry for a slurry machine, conditioned soil for EPB; "
                                                "sets the pressure gradient over the face; not a density in kg/m3"},
          "water_table_depth_m": {"type": "number", "minimum": 0, "default": 0.0,
                                  "description": "depth of the water table below the ground surface (m); 0 = at "
                                                 "the surface"},
          "gamma_w_kn_m3": {"type": "number", "exclusiveMinimum": 0, "default": GAMMA_W,
                            "description": "unit weight of water (kN/m3); the book's figure uses 10"},
          "k_earth": {"type": "number", "exclusiveMinimum": 0, "maximum": 1.5, "default": None,
                      "description": "collapse bound as an effective earth pressure rising with depth: ratio of the "
                                     "effective face pressure to the vertical effective stress (-). Give this OR "
                                     "sigma_eff_kpa"},
          "sigma_eff_kpa": {"type": "number", "minimum": 0, "default": None,
                            "description": "collapse bound as a uniform effective pressure over the face, e.g. the "
                                           "wedge-silo resultant of Chapter 13 (kPa). Give this OR k_earth"},
          "margin_kpa": {"type": "number", "minimum": 0, "default": 0.0,
                         "description": "control margin added to the collapse bound and subtracted from the "
                                        "blow-out bound (kPa)"},
          "target_kpa": {"type": "number", "minimum": 0, "default": None,
                         "description": "operating (target) pressure to check (kPa), at the reference level "
                                        "target_level"},
          "target_level": {"type": "string", "enum": ["crown", "axis"], "default": None,
                           "description": "reference level at which target_kpa applies: crown or axis (required "
                                          "with target_kpa)"}},
      returns={"water_crown_kpa": "pore pressure at the crown (kPa)", "water_axis_kpa": "at the axis (kPa)",
               "water_invert_kpa": "at the invert (kPa)",
               "collapse_crown_kpa": "collapse bound at the crown (kPa)", "collapse_axis_kpa": "at the axis (kPa)",
               "collapse_invert_kpa": "at the invert (kPa)",
               "blowout_crown_kpa": "blow-out bound (total overburden) at the crown (kPa)",
               "blowout_axis_kpa": "at the axis (kPa)", "blowout_invert_kpa": "at the invert (kPa)",
               "crown_to_invert_kpa": "rise of the chamber pressure from crown to invert, medium_gamma x D (kPa)",
               "crown_min_kpa": "lowest crown pressure satisfying both bounds over the whole face (kPa)",
               "crown_max_kpa": "highest crown pressure satisfying both bounds over the whole face (kPa)",
               "crown_mid_kpa": "middle of the crown window (kPa); null if the window is closed",
               "axis_min_kpa": "window at the axis, lower end (kPa)", "axis_max_kpa": "upper end (kPa)",
               "window_open": "true if a pressure exists that satisfies both bounds from crown to invert",
               "collapse_governs_at": "crown or invert: where the collapse margin is smallest",
               "blowout_governs_at": "crown or invert: where the blow-out margin is smallest",
               "target_crown_kpa": "target expressed at the crown (kPa)",
               "target_axis_kpa": "at the axis (kPa)", "target_invert_kpa": "at the invert (kPa)",
               "target_within": "true if the target satisfies both bounds from crown to invert",
               "collapse_margin_min_kpa": "smallest margin of the target above the collapse bound (kPa)",
               "blowout_margin_min_kpa": "smallest margin of the target below the blow-out bound (kPa)"})
def face_pressure_profile(crown_depth_m, face_height_m, gamma_kn_m3, medium_gamma_kn_m3, water_table_depth_m=0.0,
                          gamma_w_kn_m3=GAMMA_W, k_earth=None, sigma_eff_kpa=None, margin_kpa=0.0, target_kpa=None,
                          target_level=None):
    """Converts the operating window of a closed-face machine into a chamber pressure over the face height
    (Chapter 23, fig:face-pressure-profile; Appendix F face support sequence). Collapse bound: pore pressure plus
    an effective pressure, either k_earth x vertical effective stress (rising with depth) or a uniform sigma_eff
    (wedge-silo). Blow-out bound: total overburden gamma z. The chamber pressure rises with the medium's unit weight,
    p(z) = p_crown + medium_gamma (z - z_crown); both bounds are checked at crown and invert at once. Units kPa, m,
    kN/m3. Water table at or below the surface; the ground unit weight is taken uniform above and below it."""
    if (k_earth is None) == (sigma_eff_kpa is None):
        raise ToolError("give the collapse bound either as k_earth (effective earth pressure rising with depth) or "
                        "as sigma_eff_kpa (uniform effective pressure, e.g. wedge-silo), exactly one of them")
    if target_kpa is not None and target_level is None:
        raise ToolError("a target pressure needs its reference level (crown or axis): the specification must state "
                        "the single level at which the target applies")
    if gamma_kn_m3 > GAMMA_MAX or medium_gamma_kn_m3 > GAMMA_MAX:
        raise ToolError(f"a unit weight above {GAMMA_MAX:g} kN/m3 is not a soil or chamber medium: check that the "
                        "unit weights are in kN/m3 and not densities in kg/m3 (2000 kg/m3 is about 20 kN/m3)")
    if gamma_kn_m3 <= gamma_w_kn_m3:
        raise ToolError("ground unit weight must exceed that of water; check that a unit weight in kN/m3, not a "
                        "density in t/m3 or g/cm3 (2.0 t/m3 is about 20 kN/m3), was given")
    zc, d = crown_depth_m, face_height_m
    za, zi = zc + d / 2, zc + d

    def water(z):
        return gamma_w_kn_m3 * max(z - water_table_depth_m, 0.0)

    def collapse(z):
        u = water(z)
        eff = k_earth * (gamma_kn_m3 * z - u) if k_earth is not None else sigma_eff_kpa
        return u + eff

    def blowout(z):
        return gamma_kn_m3 * z

    m = margin_kpa
    gm = medium_gamma_kn_m3
    lo_c, lo_i = collapse(zc) + m, collapse(zi) + m - gm * d
    hi_c, hi_i = blowout(zc) - m, blowout(zi) - m - gm * d
    cmin, cmax = max(lo_c, lo_i), min(hi_c, hi_i)
    is_open = cmax >= cmin
    notes = ["pressures are total, gauge (kPa); the bounds are linear (or convex, with the water table within the "
             "face) in depth, so crown and invert govern"]
    if m == 0:
        notes.append("no control margin included (Appendix F adds one to each bound)")
    if gm < gamma_w_kn_m3:
        notes.append(f"chamber medium of {gm:g} kN/m3 is lighter than water: a bentonite slurry or conditioned soil "
                     "is heavier; check that a unit weight in kN/m3, not a density in t/m3, was given")
    if gm >= gamma_kn_m3:
        notes.append("chamber medium as heavy as the ground: the blow-out margin is then smallest at the invert")
    if not is_open:
        notes.append("window closed over the face height: no single chamber pressure satisfies both bounds from "
                     "crown to invert; the alignment, the ground (treatment) or the method must change")
    out = {"water_crown_kpa": water(zc), "water_axis_kpa": water(za), "water_invert_kpa": water(zi),
           "collapse_crown_kpa": collapse(zc), "collapse_axis_kpa": collapse(za),
           "collapse_invert_kpa": collapse(zi),
           "blowout_crown_kpa": blowout(zc), "blowout_axis_kpa": blowout(za), "blowout_invert_kpa": blowout(zi),
           "crown_to_invert_kpa": gm * d, "crown_min_kpa": cmin, "crown_max_kpa": cmax,
           "crown_mid_kpa": 0.5 * (cmin + cmax) if is_open else None,
           "axis_min_kpa": cmin + gm * d / 2, "axis_max_kpa": cmax + gm * d / 2, "window_open": is_open,
           "collapse_governs_at": "crown" if lo_c >= lo_i else "invert",
           "blowout_governs_at": "crown" if hi_c <= hi_i else "invert", "notes": notes}
    if target_kpa is not None:
        pc = target_kpa if target_level == "crown" else target_kpa - gm * d / 2
        if pc < 0:
            raise ToolError("the target at the axis implies a negative pressure at the crown")
        cm = min(pc - collapse(zc), pc + gm * d - collapse(zi))
        bm = min(blowout(zc) - pc, blowout(zi) - (pc + gm * d))
        out.update(target_crown_kpa=pc, target_axis_kpa=pc + gm * d / 2, target_invert_kpa=pc + gm * d,
                   target_within=bool(cm >= m and bm >= m), collapse_margin_min_kpa=cm, blowout_margin_min_kpa=bm)
    return out


# ---------------------------------------------------------------------------
# Annulus grouting
# ---------------------------------------------------------------------------


@tool("annulus_grout_volume", chapters="23", book_ref="sec:face-pressure-grouting",
      summary="Theoretical annulus grout volume per ring and the volume loss implied by a grout shortfall",
      params={
          "bore_diameter_m": {"type": "number", "exclusiveMinimum": 0,
                              "description": "excavated bore DIAMETER (m), not the radius"},
          "extrados_diameter_m": {"type": "number", "exclusiveMinimum": 0,
                                  "description": "outer (extrados) DIAMETER of the segmental ring (m), not the "
                                                 "radius and not the internal diameter"},
          "ring_length_m": {"type": "number", "exclusiveMinimum": 0,
                            "description": "ring length (width) along the tunnel (m), not mm"},
          "grout_injected_m3": {"type": "number", "minimum": 0, "default": None,
                                "description": "grout volume actually injected per ring (m3); give this OR "
                                               "shortfall_m3"},
          "shortfall_m3": {"type": "number", "minimum": 0, "default": None,
                           "description": "persistent grout shortfall per ring against the THEORETICAL annulus "
                                          "(m3), not against a specified over-fill allowance"}},
      returns={"annulus_m3": "theoretical annulus volume per ring (m3)",
               "excavated_m3": "excavated volume per ring, pi/4 D_bore^2 L (m3)",
               "annulus_width_m": "radial width of the annulus (m)",
               "annulus_of_excavated_pct": "theoretical annulus as a share of the excavated volume (%)",
               "shortfall_m3": "shortfall against the theoretical annulus (m3)",
               "shortfall_pct": "shortfall as a share of the annulus (%)",
               "volume_loss_pct": "volume loss implied: shortfall / excavated volume (%)"})
def annulus_grout_volume(bore_diameter_m, extrados_diameter_m, ring_length_m, grout_injected_m3=None,
                         shortfall_m3=None):
    """Annulus grouting (Chapter 23): theoretical annulus V = (pi/4)(D_bore^2 - D_extrados^2) L per ring, reconciled
    ring by ring against the grout injected. A persistent shortfall measured against the THEORETICAL annulus
    converts to a volume loss V_L = shortfall / ((pi/4) D_bore^2 L). Judge it against the design V_L and the
    settlement limits, not on the grout record alone. Diameters and lengths in m, volumes in m3."""
    if extrados_diameter_m >= bore_diameter_m:
        raise ToolError("the segment extrados must be smaller than the bore: with no gap there is no annulus to "
                        "grout (check that the diameters were not swapped and that both are diameters)")
    if grout_injected_m3 is not None and shortfall_m3 is not None:
        raise ToolError("give either the grout injected or the shortfall, not both")
    v_ann = math.pi / 4 * (bore_diameter_m ** 2 - extrados_diameter_m ** 2) * ring_length_m
    v_exc = math.pi / 4 * bore_diameter_m ** 2 * ring_length_m
    notes = []
    width = (bore_diameter_m - extrados_diameter_m) / 2
    if width > 0.3:
        notes.append(f"annulus {width:.2f} m wide: unusually large; check the diameters")
    out = {"annulus_m3": v_ann, "excavated_m3": v_exc, "annulus_width_m": width,
           "annulus_of_excavated_pct": v_ann / v_exc * 100}
    if grout_injected_m3 is not None:
        shortfall_m3 = v_ann - grout_injected_m3
        if shortfall_m3 < 0:
            notes.append("grout injected exceeds the theoretical annulus: no shortfall (over-fill into the ground "
                         "or the tail); the volume loss from the grout record is taken as zero")
            shortfall_m3 = 0.0
    if shortfall_m3 is not None:
        if shortfall_m3 > v_ann + 1e-9:
            raise ToolError(f"a shortfall of {shortfall_m3:g} m3 exceeds the theoretical annulus of {v_ann:.2f} m3: "
                            "the shortfall is measured against the theoretical annulus, so it cannot exceed it")
        out.update(shortfall_m3=shortfall_m3, shortfall_pct=shortfall_m3 / v_ann * 100,
                   volume_loss_pct=shortfall_m3 / v_exc * 100)
        notes.append("judge the implied V_L against the design V_L and the settlement limits")
    out["notes"] = notes
    return out


# ---------------------------------------------------------------------------
# Performance
# ---------------------------------------------------------------------------


@tool("tbm_advance_rate", chapters="23", book_ref="sec:performance-power",
      summary="Advance rate and daily advance from penetration rate and utilisation; drive duration",
      params={
          "penetration_rate_m_h": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "penetration rate while boring (m/h), from CSM, NTNU or Q_TBM; "
                                                  "not mm/rev"},
          "utilisation_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100,
                              "description": "utilisation = share of time the machine is boring, in PER CENT "
                                             "(35 for 35 %, not 0.35)"},
          "hours_per_day_h": {"type": "number", "exclusiveMinimum": 0, "maximum": 24, "default": 24,
                              "description": "working hours per calendar day (h); the book's figures use 24"},
          "drive_length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                             "description": "drive length (m), for the duration"}},
      returns={"advance_m_h": "advance rate = penetration x utilisation (m/h)",
               "advance_m_d": "advance per day (m/day)", "duration_d": "drive duration (days)"})
def tbm_advance_rate(penetration_rate_m_h, utilisation_pct, hours_per_day_h=24, drive_length_m=None):
    """Advance rate (Chapter 23): advance = penetration rate x utilisation, utilisation being the share of time the
    machine is boring. Prediction models give penetration only; utilisation must come from comparable projects,
    not the supplier: 40 to 50 per cent on a well-run drive in good ground, below 20 per cent in difficult ground."""
    adv = penetration_rate_m_h * utilisation_pct / 100
    day = adv * hours_per_day_h
    notes = []
    if utilisation_pct > UTIL_GOOD_PCT:
        notes.append(f"utilisation {utilisation_pct:g} % exceeds the 40 to 50 % of a well-run drive in good ground: "
                     "likely optimistic; take utilisation from comparable projects")
    elif utilisation_pct < UTIL_DIFFICULT_PCT:
        notes.append("utilisation below 20 %: typical of difficult ground")
    if utilisation_pct <= 1:
        notes.append("utilisation is in per cent: a fraction such as 0.35 means 35 %")
    out = {"advance_m_h": adv, "advance_m_d": day, "notes": notes}
    if drive_length_m is not None:
        out["duration_d"] = drive_length_m / day
    return out


@tool("tbm_specific_energy", chapters="23", book_ref="sec:machine-data",
      summary="Rotary specific energy e_s = 2 pi N T/(A u) of a cutterhead, its power and excavation rate",
      params={
          "diameter_m": {"type": "number", "exclusiveMinimum": 0,
                         "description": "cutterhead (face) DIAMETER (m), not the radius"},
          "rotation_rpm": {"type": "number", "exclusiveMinimum": 0,
                           "description": "cutterhead rotation speed (rev/min), not rad/s"},
          "torque_knm": {"type": "number", "exclusiveMinimum": 0,
                         "description": "cutterhead torque (kN m), not MN m"},
          "penetration_rate_m_h": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "penetration rate while boring (m/h), not mm/rev"},
          "thrust_kn": {"type": "number", "minimum": 0, "default": None,
                        "description": "total thrust (kN), for the thrust term F/A"},
          "drive_length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                             "description": "drive length (m), for the cutting energy of the drive"}},
      returns={"area_m2": "face area (m2)", "power_kw": "power delivered at the cutterhead 2 pi N T (kW)",
               "excavation_rate_m3_h": "excavated volume per hour of boring (m3/h)",
               "es_mj_m3": "rotary specific energy (MJ/m3)", "es_kwh_m3": "the same in kWh/m3",
               "thrust_term_mj_m3": "thrust contribution F/A (MJ/m3)",
               "cutting_energy_mwh": "rotary cutting energy of the drive, e_s x excavated volume (MWh)"})
def tbm_specific_energy(diameter_m, rotation_rpm, torque_knm, penetration_rate_m_h, thrust_kn=None,
                        drive_length_m=None):
    """Rotary specific energy (Chapter 23, Teale): e_s = 2 pi N T/(A u), N in rev/s, T in kN m, A in m2, u in m/s,
    giving kJ/m3; returned in MJ/m3. The power 2 pi N T is that delivered at the cutterhead, NOT the installed power.
    The thrust term F/A is small (of order 0.3 MJ/m3). A sustained rise at constant thrust means stronger or less
    fractured rock, or blunt tools, which have to be excluded first. The drive's cutting energy is e_s x volume, before drive efficiency and the
    shield and back-up loads that make up E_TBM (Chapter 3)."""
    area = math.pi * diameter_m ** 2 / 4
    n = rotation_rpm / 60
    power = 2 * math.pi * n * torque_knm                 # kW
    q = area * penetration_rate_m_h / 3600               # m3/s
    es = power / q / 1000                                # MJ/m3
    out = {"area_m2": area, "power_kw": power, "excavation_rate_m3_h": q * 3600, "es_mj_m3": es,
           "es_kwh_m3": es / 3.6, "notes": ["power at the cutterhead, not the installed power of the machine"]}
    if thrust_kn is not None:
        out["thrust_term_mj_m3"] = thrust_kn / area / 1000
    if drive_length_m is not None:
        out["cutting_energy_mwh"] = es * area * drive_length_m / 3600
    if penetration_rate_m_h > 15:
        out["notes"].append(f"penetration rate {penetration_rate_m_h:g} m/h is high: check that it is in m/h, not "
                            "mm/rev")
    return out


@tool("tbm_disc_spacing_ratio", chapters="23", book_ref="sec:cutterhead-tools",
      summary="Disc cutter spacing-to-penetration ratio and whether the head chips, grinds or leaves cracks unlinked",
      params={
          "spacing_mm": {"type": "number", "exclusiveMinimum": 0, "description": "disc track spacing (mm)"},
          "penetration_mm_rev": {"type": "number", "exclusiveMinimum": 0,
                                 "description": "penetration per cutterhead revolution (mm/rev)"}},
      returns={"ratio": "spacing / penetration (-)",
               "regime": "grinding (below about 10), efficient (10 to 20), unlinked (above about 20)"})
def tbm_disc_spacing_ratio(spacing_mm, penetration_mm_rev):
    """Disc cutting efficiency (Chapter 23): disc cutters chip efficiently at a spacing-to-penetration ratio of
    roughly 10 to 20; too close and the machine grinds, too far and the cracks between tracks fail to link. The
    optimum shifts with the brittleness of the rock, so the bounds are approximate."""
    r = spacing_mm / penetration_mm_rev
    regime = "grinding" if r < SPR_LOW else ("efficient" if r <= SPR_HIGH else "unlinked")
    return {"ratio": r, "regime": regime,
            "notes": ["bounds 10 and 20 are approximate; the optimum shifts with the brittleness of the rock"]}


@tool("tbm_intervention_mode", chapters="23", book_ref="sec:guidance-interventions",
      summary="Intervention regime at a chamber pressure: atmospheric, compressed air, at the limit, or saturation",
      params={
          "chamber_pressure_kpa": {"type": "number", "minimum": 0,
                                   "description": "gauge pressure at which the chamber must be held during the "
                                                  "intervention (kPa; 1 bar = 100 kPa)"},
          "limit_bar": {"type": "number", "exclusiveMinimum": 0, "default": None,
                        "description": "compressed-air limit of the regulation that applies (bar gauge); if not "
                                       "given the book's order of 3 to 4 bar is used as a band"}},
      returns={"pressure_bar": "chamber pressure (bar gauge)",
               "mode": "atmospheric, compressed_air, at_limit (check the regulation) or saturation"})
def tbm_intervention_mode(chamber_pressure_kpa, limit_bar=None):
    """Interventions (Chapter 23): entering the chamber at low pressure is compressed-air work under medical
    supervision, with decompression time rising steeply with pressure; above the compressed-air limit, of the
    order of 3 to 4 bar and set by the regulation that applies, saturation techniques are used. At zero pressure
    the intervention is atmospheric, which needs a stable face (competent ground or ground treated in advance)."""
    bar = chamber_pressure_kpa / 100
    notes = []
    if bar == 0:
        mode = "atmospheric"
        notes.append("atmospheric intervention needs a stable face: locate it in competent ground or treat the "
                     "ground in advance")
    elif limit_bar is not None:
        mode = "compressed_air" if bar <= limit_bar else "saturation"
    elif bar < AIR_LOW_BAR:
        mode = "compressed_air"
    elif bar <= AIR_HIGH_BAR:
        mode = "at_limit"
        notes.append("within the 3 to 4 bar order of the compressed-air limit: the regulation that applies decides")
    else:
        mode = "saturation"
    if mode in ("compressed_air", "at_limit"):
        notes.append("decompression time rises steeply with pressure; plan interventions where an atmospheric "
                     "entry is possible")
    return {"pressure_bar": bar, "mode": mode, "notes": notes}


# ---------------------------------------------------------------------------
# Judgement tables
# ---------------------------------------------------------------------------

_MACHINES = {
    "open_gripper": ("Braces against the tunnel walls; bolts, mesh and sprayed concrete installed close behind the "
                     "head", "Self-supporting rock", "Ground that will not hold a grip pad"),
    "single_shield": ("Reacts on the completed segmental ring; supports the perimeter",
                      "Rock that will not hold a grip pad but whose face stands", "Boring and ring building alternate"),
    "double_shield": ("Grippers in good rock, the ring in poor ground; boring and ring building simultaneous",
                      "Good rock with reaches of poor ground",
                      "Length and mechanical complexity; tight curves and squeezing ground"),
    "epb": ("Face supported by conditioned soil in the chamber, discharged through a screw conveyor",
            "Fine-grained and well-graded soils; clays and silts condition readily",
            "Uniform sands and gravels, which condition with difficulty or not at all"),
    "slurry": ("Face supported by pressurised bentonite suspension through a filter cake",
               "Clean sands and medium gravels",
               "Very open or gap-graded gravel, where no filter cake forms; the separation plant in fine soils"),
    "multi_mode": ("Converted between modes", "Alignments crossing a small number of long, well-identified domains",
                   "Conversion takes days, so it cannot follow variability at the face"),
}

_GROUND = {
    "self_supporting_rock": (["open_gripper"], ["double_shield"]),
    "rock_no_grip_face_stands": (["single_shield"], ["double_shield"]),
    "good_rock_with_poor_reaches": (["double_shield"], []),
    "fine_grained_soil": (["epb"], []),
    "silty_sand": (["epb", "slurry"], []),
    "clean_sand_medium_gravel": (["slurry"], []),
    "uniform_sand_gravel": ([], ["slurry"]),
    "open_gap_graded_gravel": ([], []),
    "few_long_domains": (["multi_mode"], []),
}


@tool("tbm_machine_selection", chapters="23", book_ref="tab:machine-selection",
      summary="Machine family (open gripper, single or double shield, EPB, slurry, multi-mode) suited to a ground "
              "type, with its thrust reaction, support and limit (Table tab:machine-selection)",
      params={
          "ground": {"type": "string", "enum": list(_GROUND),
                     "description": "ground the drive is in: self_supporting_rock; rock_no_grip_face_stands (rock "
                                    "that will not hold a grip pad but whose face stands); good_rock_with_poor_reaches; "
                                    "fine_grained_soil (clays, silts, well-graded soils); silty_sand; "
                                    "clean_sand_medium_gravel; uniform_sand_gravel; open_gap_graded_gravel (very "
                                    "open or gap-graded gravel); few_long_domains (alignment crossing a small "
                                    "number of long, well-identified ground domains)"}},
      returns={"suited": "machine families the table assigns to the ground",
               "alternatives": "families that also work, at a cost", "rows": "the table row of each suited family"})
def tbm_machine_selection(ground):
    """Machine selection (Chapter 23, Table tab:machine-selection): selection follows the ground and water, before
    plant. Open gripper for self-supporting rock; single shield where the rock will not hold a grip pad; double
    shield for good rock with reaches of poor ground; EPB for fine-grained and well-graded soils; slurry for clean
    sands and medium gravels; either in silty sand; multi-mode for a few long domains. Returns the table rows; the
    engineer weighs settlement limits, water head, length and curvature."""
    suited, alts = _GROUND[ground]
    notes = []
    if ground == "open_gap_graded_gravel":
        notes.append("outside both closed-face envelopes: a slurry machine forms no filter cake and the pressure is "
                     "lost into the ground; coarser bentonite, additives and a denser slurry extend the range, and "
                     "beyond it the ground must be treated (Chapter 13, alternatives to face pressure)")
    if ground == "uniform_sand_gravel":
        notes.append("the table names uniform sands and gravels only as the limit of EPB, which conditions them with "
                     "difficulty or not at all; slurry works where they are clean sands or medium gravels and a "
                     "filter cake forms, but very open uniform gravel is outside both envelopes "
                     "(see open_gap_graded_gravel)")
    if ground == "silty_sand":
        notes.append("the EPB and slurry envelopes overlap in silty sand, where either will work")
    if ground == "few_long_domains":
        notes.append("conversion takes days: multi-mode suits a few long domains, not variability at the face")
    rows = [{"family": f, "thrust_and_support": _MACHINES[f][0], "ground": _MACHINES[f][1], "limit": _MACHINES[f][2]}
            for f in suited + alts]
    return {"suited": suited, "alternatives": alts, "rows": rows, "notes": notes}


_FAILURES = {
    "shield_jamming": ("squeezing_ground", "friction_exceeds_thrust",
                       "Convergence closes onto the shield and friction rises beyond available thrust",
                       "Overcut and thrust"),
    "cutterhead_clogging": ("sticky_clay", "torque_rises_head_stalls",
                            "Cohesive material packs the openings and torque rises until the head stalls",
                            "Conditioning and head design"),
    "boulder_damage": ("boulders_in_soft_ground", "tools_damaged_by_unseen_obstructions",
                       "Tools are damaged; in a closed-face machine boulders cannot be seen before they are struck",
                       "Tool selection and rock crushers"),
    "mixed_face_working": ("mixed_face", "uneven_wear_steering_overexcavation",
                           "Uneven wear, steering difficulty and over-excavation of the softer horizon",
                           "Alignment, probing, and a steering and thrust policy"),
    "loss_into_cavities": ("karst_cavities", "sudden_loss_of_face_pressure_and_grout",
                           "Sudden loss of face pressure and grout", "Probing and grouting"),
    "excessive_wear": ("abrasive_ground", "boring_becomes_interventions",
                       "Boring becomes a sequence of interventions",
                       "Abrasivity testing, tool selection and planned intervention locations"),
}


@tool("tbm_failure_mode", chapters="23", book_ref="tab:tbm-failure-modes",
      summary="Characteristic TBM failure mode from its ground signature or its effect on the machine, with the "
              "mitigation to specify before procurement (Table tab:tbm-failure-modes)",
      params={
          "signature": {"type": "string", "enum": [v[0] for v in _FAILURES.values()], "default": None,
                        "description": "ground signature: squeezing_ground, sticky_clay, boulders_in_soft_ground, "
                                       "mixed_face, karst_cavities, abrasive_ground"},
          "effect": {"type": "string", "enum": [v[1] for v in _FAILURES.values()], "default": None,
                     "description": "observed effect on the machine (give this OR signature)"}},
      returns={"failure_mode": "the failure mode", "signature": "its ground signature",
               "effect": "its effect on the machine", "mitigation": "mitigation to specify before procurement"})
def tbm_failure_mode(signature=None, effect=None):
    """Failure modes of mechanised tunnelling (Chapter 23, Table tab:tbm-failure-modes): shield jamming (squeezing),
    cutterhead clogging (sticky clay), boulder damage, mixed-face working, loss into karst cavities and excessive
    wear (abrasive ground). Give the ground signature or the effect; returns the mode and its mitigation, which has
    to be specified before procurement."""
    if (signature is None) == (effect is None):
        raise ToolError("give exactly one of signature (the ground) or effect (what the machine shows)")
    for mode, (sig, eff, text, mit) in _FAILURES.items():
        if sig == signature or eff == effect:
            return {"failure_mode": mode, "signature": sig, "effect": text, "mitigation": mit,
                    "notes": ["shield jamming is predicted with the squeezing assessment of Chapter 14; mixed faces "
                              "are treated in Chapter 13"] if mode in ("shield_jamming", "mixed_face_working") else []}
    raise ToolError("no failure mode matches")  # pragma: no cover - enums make this unreachable
