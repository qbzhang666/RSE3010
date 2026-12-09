"""Chapter 13: ground behaviour and face stability.

Behaviour class from the two diagnostic ratios, the suspension load and beam-building stiffness of roof bolting, the
Broms-Bennermark stability ratio, the wedge-silo face pressure and the face pressure window between collapse and
blow-out. The methods exist in the book only in the figure script tools/figs/f5.py (behaviour_map, roof_bolting,
stability_ratio, wedge_silo, face_window), so they are reimplemented here; the golden tests check the numbers the
chapter prints. The chapter prints neither the wedge-silo equations nor the coefficients K = 0.8 (silo) and 0.4
(wedge) of f5.py, so the wedge-silo values are checked against the figure data (figures/ch13/*.csv) as a parity
check with the book's figures, and against the caption statements.
"""

from __future__ import annotations

import math

import numpy as np

from ..._lazy import lazy
from ..core import ToolError, tool

brentq = lazy("scipy.optimize", "brentq")
minimize_scalar = lazy("scipy.optimize", "minimize_scalar")

GAMMA_W = 9.81
LB_CONTINUUM = 0.1          # sec:sidewalls-fractured: below about a tenth, equivalent continuum
LB_DISCRETE = 1.0 / 3.0     # above about a third, discrete analysis
LB_MASSIVE = 3.0            # fig:behaviour-class-map: drawn but not printed; the caption calls it indicative

_ROUTES = {
    "massive": "elastic analysis with boundary stress checks (Chapters 11 and 16)",
    "stratified": "beam or voussoir arch analysis of the roof beds (sec:stratified-and-blocky)",
    "blocky": "structural analysis and limit equilibrium of blocks (Chapter 9)",
    "transition": "run both an equivalent continuum and a discrete analysis (sec:methods-together)",
    "heavily_fractured": "equivalent continuum with Hoek-Brown parameters, empirical or numerical (Chapters 15, 17)",
    "weak_soft": "face stability and deformation control (sec:soft-ground-behaviour, sec:face-support)",
    "high_stress": "spalling prediction and depth of failure (Chapter 14)",
}


# ---------------------------------------------------------------------------
# Behaviour class
# ---------------------------------------------------------------------------

@tool("behaviour_class", chapters="13", book_ref="sec:behaviour-classes",
      summary="Ground behaviour class and analysis route from the strength-to-stress ratio and block size to span l_b/B",
      params={"strength_to_stress": {"type": "string", "enum": ["high", "low"],
                                     "description": "rock mass strength to in-situ stress ratio, judged high or low "
                                                    "(the book gives no numeric boundary)"},
              "block_size_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "typical block edge length l_b set by the discontinuity spacing (m), "
                                              "not mm"},
              "span_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "span B of the opening (m)"},
              "dominant_structure": {"type": "string", "enum": ["joints", "bedding"], "default": "joints",
                                     "description": "bedding = bedding or lamination is the dominant structure"},
              "intact_material": {"type": "string", "enum": ["weak", "strong_brittle"], "default": None,
                                  "description": "intact material at a low strength ratio: weak, or strong and brittle"}},
      returns={"behaviour_class": "massive, stratified, blocky, transition, heavily_fractured, weak_soft or high_stress",
               "lb_over_b": "block size to span l_b/B (-)", "treatment": "continuum, run_both or discrete",
               "analysis_route": "the analysis the class implies (sec:analysis-route)"})
def behaviour_class(strength_to_stress, block_size_m=None, span_m=None, dominant_structure="joints",
                    intact_material=None):
    """Behaviour class of Chapter 13 (fig:behaviour-class-map, sec:analysis-route). At a low strength-to-stress
    ratio the intact material decides: weak -> weak and soft ground (face stability), strong and brittle ->
    high-stress ground (spalling). At a high ratio, bedding as the dominant structure gives stratified rock;
    otherwise l_b/B decides: below 0.1 heavily fractured (equivalent continuum), 0.1 to 1/3 transition (run both),
    above 1/3 blocky (limit equilibrium). The book prints only 0.1 and 1/3; the blocky/massive boundary of about 3
    is the indicative line drawn in the figure, and massive rock is identified by sparse jointing."""
    notes = []
    lb = None
    if block_size_m is not None and span_m is not None:
        lb = block_size_m / span_m
    elif (block_size_m is None) != (span_m is None):
        raise ToolError("l_b/B needs both block_size_m and span_m")
    if strength_to_stress == "low":
        if intact_material is None:
            raise ToolError("at a low strength-to-stress ratio the class is set by the intact material: give "
                            "intact_material (weak, or strong_brittle)")
        cls = "weak_soft" if intact_material == "weak" else "high_stress"
        treatment = "continuum"
        notes.append("at a low strength ratio the class is set by the intact material, not by block size")
    elif dominant_structure == "bedding":
        cls, treatment = "stratified", "discrete"
        notes.append("stratified rock is identified from the type of structure, not from the ratios")
    else:
        if lb is None:
            raise ToolError("at a high strength ratio the class depends on l_b/B: give block_size_m and span_m")
        if lb < LB_CONTINUUM:
            cls, treatment = "heavily_fractured", "continuum"
        elif lb < LB_DISCRETE:
            cls, treatment = "transition", "run_both"
        elif lb <= LB_MASSIVE:
            cls, treatment = "blocky", "discrete"
        else:
            cls, treatment = "massive", "continuum"
        if cls == "massive" or abs(lb / LB_MASSIVE - 1) < 0.2:
            notes.append("the blocky/massive boundary l_b/B = 3 is the indicative line of fig:behaviour-class-map, "
                         "not a printed limit; massive rock is identified by sparse jointing")
        for edge in (LB_CONTINUUM, LB_DISCRETE, LB_MASSIVE):
            if abs(lb / edge - 1) < 0.2:
                notes.append(f"l_b/B = {lb:.3g} is near the indicative boundary {edge:.3g}; check both classes")
    return {"behaviour_class": cls, "lb_over_b": lb, "treatment": treatment, "analysis_route": _ROUTES[cls],
            "notes": notes}


# ---------------------------------------------------------------------------
# Roof bolting of laminated roofs
# ---------------------------------------------------------------------------

@tool("roof_bolt_suspension_load", chapters=["13", "E"], book_ref="sec:laminated-roof-support",
      summary="Suspension load per roof bolt W = gamma h s1 s2, with the factor of safety on a bolt capacity",
      params={"gamma_kn_m3": {"type": "number", "exclusiveMinimum": 0,
                              "description": "unit weight of the suspended rock (kN/m3), not density in kg/m3"},
              "thickness_m": {"type": "number", "exclusiveMinimum": 0,
                              "description": "thickness h of the weak beds suspended (m)"},
              "spacing_m": {"type": "number", "exclusiveMinimum": 0, "description": "bolt spacing s_b (m), not mm"},
              "spacing_across_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                   "description": "spacing in the other direction (m); default = square pattern"},
              "bolt_capacity_kn": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                   "description": "bolt capacity (kN), e.g. 130-180 kN for a 20 mm rebar"},
              "bolt_length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                "description": "bolt length (m); it must reach beyond the suspended beds"}},
      returns={"load_kn": "load per bolt (kN)", "fos": "bolt capacity / load (-), if a capacity is given",
               "anchorage_length_m": "bolt length beyond the suspended beds (m), if a length is given"})
def roof_bolt_suspension_load(gamma_kn_m3, thickness_m, spacing_m, spacing_across_m=None, bolt_capacity_kn=None,
                              bolt_length_m=None):
    """Suspension of weak roof beds from a competent horizon (Chapter 13, fig:roof-bolt-load): each bolt carries
    the weight of its tributary block, W = gamma h s1 s2 (square pattern: gamma h s_b^2). Units kN/m3, m, kN.
    Valid only where a competent horizon lies within reach and the bolt is anchored in it; a bolt no longer than
    the suspended thickness is refused. Anchorage and bond are not checked here."""
    s2 = spacing_m if spacing_across_m is None else spacing_across_m
    notes = ["requires a competent horizon within bolt reach in which the bolt is anchored"]
    out = {"load_kn": gamma_kn_m3 * thickness_m * spacing_m * s2}
    if bolt_length_m is not None:
        if bolt_length_m <= thickness_m:
            raise ToolError(f"a {bolt_length_m:g} m bolt does not reach beyond {thickness_m:g} m of suspended beds: "
                            "suspension needs anchorage in a competent horizon; use beam building or cables")
        out["anchorage_length_m"] = bolt_length_m - thickness_m
        notes.append(f"embedment beyond the suspended beds is {out['anchorage_length_m']:.3g} m; the book gives no "
                     "minimum, but where embedment is short the bond governs before the bar yields (Appendix E)")
    if bolt_capacity_kn is not None:
        out["fos"] = bolt_capacity_kn / out["load_kn"]
        notes.append("FoS against the capacity given; 130-180 kN for a 20 mm rebar is the bar yield load "
                     "(tab:support-props), which bond at short embedment can reduce")
    if gamma_kn_m3 > 40:
        notes.append(f"unit weight {gamma_kn_m3:g} kN/m3 is high for rock: was a density in kg/m3 intended?")
    out["notes"] = notes
    return out


@tool("roof_beam_building_stiffness", chapters="13", book_ref="sec:laminated-roof-support",
      summary="Stiffness of beds bolted into one beam relative to the same beds acting separately (n^2 for equal beds)",
      params={"n_beds": {"type": "integer", "minimum": 1, "description": "number of beds"},
              "thicknesses_m": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0},
                                "default": None,
                                "description": "bed thicknesses (m); default = equal beds"}},
      returns={"stiffness_ratio": "bending stiffness bolted / separate (-)"})
def roof_beam_building_stiffness(n_beds, thicknesses_m=None):
    """Beam building (Chapter 13): bending stiffness rises with the cube of thickness, so beds clamped into one beam
    have stiffness (sum t)^3 against sum t^3 for the beds acting separately; for n equal beds the ratio is n^2.
    Assumes full shear transfer across the bedding, which needs close spacing and pretension."""
    t = [1.0] * n_beds if thicknesses_m is None else list(thicknesses_m)
    if len(t) != n_beds:
        raise ToolError(f"{len(t)} thicknesses given for {n_beds} beds")
    return {"stiffness_ratio": sum(t) ** 3 / sum(x ** 3 for x in t),
            "notes": ["full composite action assumed: closely spaced, pretensioned bolts"]}


@tool("roof_bolting_mode", chapters="13", book_ref="sec:laminated-roof-support",
      summary="Which way roof bolts should act in a bedded roof: suspension, beam building or clamping",
      params={"competent_horizon_within_reach": {"type": "boolean",
                                                 "description": "a competent horizon lies within bolt length"},
              "concern": {"type": "string", "enum": ["bed_separation", "abutment_slip"], "default": "bed_separation",
                          "description": "the mode of concern: bed separation and sag, or slip at the abutments "
                                         "of a voussoir bed"}},
      returns={"mode": "suspension, beam_building or clamping",
               "alternative": "the other option the book names (cable_suspension for beam building), else None"})
def roof_bolting_mode(competent_horizon_within_reach, concern="bed_separation"):
    """Selection rule of Chapter 13 for bolts in a laminated roof: clamping where the concern is slip at the
    abutments of a voussoir bed; otherwise suspension where a competent horizon lies within bolt length (the most
    reliable and easiest to verify), and beam building where it does not (effective only if pretension is
    achieved and maintained), with cables to extend the reach as the alternative."""
    if concern == "abutment_slip":
        return {"mode": "clamping", "alternative": None,
                "notes": ["clamping raises normal stress across the bedding to prevent slip at the abutments"]}
    if competent_horizon_within_reach:
        return {"mode": "suspension", "alternative": None,
                "notes": ["check the load per bolt, W = gamma h s_b^2, against the bolt capacity"]}
    return {"mode": "beam_building", "alternative": "cable_suspension",
            "notes": ["beam building depends on pretension being achieved and maintained",
                      "cables extend the reach to a competent horizon beyond bolt length"]}


# ---------------------------------------------------------------------------
# Face stability
# ---------------------------------------------------------------------------

@tool("face_stability_ratio", chapters=["13", "F"], book_ref="sec:face-stability-analysis",
      summary="Broms-Bennermark stability ratio N = (sigma_s + gamma z - sigma_T)/s_u of a face in undrained clay",
      params={"gamma_kn_m3": {"type": "number", "exclusiveMinimum": 0, "description": "bulk unit weight (kN/m3)"},
              "z_axis_m": {"type": "number", "exclusiveMinimum": 0,
                           "description": "depth of the tunnel AXIS below the surface (m), not the cover to the crown"},
              "su_kpa": {"type": "number", "exclusiveMinimum": 0, "description": "undrained shear strength (kPa)"},
              "sigma_s_kpa": {"type": "number", "minimum": 0, "default": 0.0, "description": "surface surcharge (kPa)"},
              "sigma_t_kpa": {"type": "number", "minimum": 0, "default": 0.0,
                              "description": "support pressure applied at the face (kPa); 0 = unsupported"},
              "n_critical": {"type": "number", "exclusiveMinimum": 0, "default": 6.0,
                             "description": "critical ratio; about 6 (Broms and Bennermark 1967)"}},
      returns={"stability_ratio": "N (-)", "stable": "true if N <= n_critical",
               "sigma_t_required_kpa": "face pressure giving N = n_critical (kPa), 0 if none needed",
               "su_min_unsupported_kpa": "s_u for which the unsupported face has N = n_critical (kPa)",
               "overburden_kpa": "sigma_s + gamma z (kPa)"})
def face_stability_ratio(gamma_kn_m3, z_axis_m, su_kpa, sigma_s_kpa=0.0, sigma_t_kpa=0.0, n_critical=6.0):
    """Stability ratio of Chapter 13: N = (sigma_s + gamma z - sigma_T)/s_u with z the depth of the axis, all
    stresses in kPa. Instability above about N = 6 (Broms and Bennermark 1967), a screening test; Davis et al.
    (1980) refine the critical value with C/D and heading length. Total stress, cohesive (undrained) ground only;
    frictional ground needs the wedge-silo model (face_stability_wedge_silo)."""
    ob = sigma_s_kpa + gamma_kn_m3 * z_axis_m
    if sigma_t_kpa > ob:
        raise ToolError(f"face pressure {sigma_t_kpa:g} kPa exceeds the total overburden {ob:g} kPa: N < 0 lies "
                        "outside this tool's range (the stability ratio screens collapse); check blow-out against "
                        "the overburden instead")
    n = (ob - sigma_t_kpa) / su_kpa
    notes = ["total-stress screen for cohesive ground; undrained, short term"]
    if abs(n / n_critical - 1) < 0.1:
        notes.append("N is close to the critical value; refine with Davis et al. (1980) for C/D and heading length")
    if su_kpa > 1000:
        notes.append(f"s_u = {su_kpa:g} kPa is very high for clay: was it given in Pa?")
    return {"stability_ratio": n, "stable": n <= n_critical, "overburden_kpa": ob,
            "sigma_t_required_kpa": max(ob - n_critical * su_kpa, 0.0),
            "su_min_unsupported_kpa": ob / n_critical, "notes": notes}


def _wedge_silo(d, cover, gamma, c, phi_deg, k_silo, k_wedge):
    """Required effective face pressure (kPa) and the critical wedge angle (deg): square face of side d, cover
    above the crown, Janssen silo stress on the wedge (Anagnostou and Kovari 1996), maximised over the angle."""
    tp = math.tan(math.radians(phi_deg))
    b = h = d

    def s_of(om):
        om = np.asarray(om, dtype=float)
        cot = 1 / np.tan(om)
        area = b * h * cot
        perim = 2 * (b + h * cot)
        r = area / perim
        sv = (r * gamma - c) / (k_silo * tp) * (1 - np.exp(-k_silo * tp * cover / r)) if cover > 0 else 0 * om
        sv = np.clip(sv, 0, None)
        g = 0.5 * b * h ** 2 * cot * gamma
        v = sv * area
        ts = c * h ** 2 * cot / 2 + tp * k_wedge * (sv * h ** 2 * cot / 2 + gamma * h ** 3 * cot / 6)
        return ((g + v) * (np.sin(om) - np.cos(om) * tp) - c * b * h / np.sin(om) - 2 * ts) / (np.cos(om) + np.sin(om) * tp)

    lo, hi = math.radians(15), math.radians(85)
    grid = np.linspace(lo, hi, 701)
    s = s_of(grid)
    i = int(np.argmax(s))
    a, z = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    best_om, best_s = float(grid[i]), float(s[i])
    if z > a:
        r = minimize_scalar(lambda x: -float(s_of(x)), bounds=(a, z), method="bounded", options={"xatol": 1e-8})
        if -r.fun > best_s:
            best_om, best_s = float(r.x), -float(r.fun)
    return max(best_s / (b * h), 0.0), math.degrees(best_om)


WEDGE = {
    "d_m": {"type": "number", "exclusiveMinimum": 0,
            "description": "side of the square face the model idealises (m); the book's figures use the face "
                           "height, e.g. 10 m"},
    "cover_m": {"type": "number", "minimum": 0,
                "description": "cover C above the CROWN (m), not the depth to the axis"},
    "phi_deg": {"type": "number", "minimum": 0, "maximum": 50, "description": "effective friction angle phi' (deg)"},
    "c_kpa": {"type": "number", "minimum": 0, "default": 0.0, "description": "effective cohesion c' (kPa)"},
    "k_silo": {"type": "number", "exclusiveMinimum": 0, "default": 0.8,
               "description": "earth pressure coefficient K in the silo (-); 0.8 is the value used in the book's "
                              "figures (tools/figs/f5.py), not printed in the text"},
    "k_wedge": {"type": "number", "exclusiveMinimum": 0, "default": 0.4,
                "description": "earth pressure coefficient K on the wedge sides (-); 0.4 is the value used in the "
                               "book's figures (tools/figs/f5.py), not printed in the text"},
}


def _check_phi(phi_deg):
    if phi_deg < 1.0:
        raise ToolError("the wedge-silo model is for frictional ground (phi' > 0); undrained clay (phi = 0) is "
                        "checked in total stress with the stability ratio (face_stability_ratio)")


@tool("face_stability_wedge_silo", chapters=["13", "F"], book_ref="sec:face-stability-analysis",
      summary="Wedge-silo required effective face support pressure in frictional ground (Anagnostou and Kovari)",
      params={**WEDGE, "gamma_kn_m3": {"type": "number", "exclusiveMinimum": 0,
                                       "description": "unit weight in the effective-stress sense (kN/m3): dry or "
                                                      "moist above the water table, submerged (gamma_sat - 9.81) "
                                                      "below it"}},
      returns={"sigma_t_eff_kpa": "required effective support pressure, uniform over the face (kPa)",
               "wedge_angle_deg": "inclination of the critical sliding plane from horizontal (deg)",
               "c_over_d": "cover to face size C/D (-)"})
def face_stability_wedge_silo(d_m, cover_m, gamma_kn_m3, phi_deg, c_kpa=0.0, k_silo=0.8, k_wedge=0.4):
    """Wedge-silo model of Chapter 13 (fig:wedge-silo; Anagnostou and Kovari 1996): a wedge at the face loaded by
    a prism whose weight is reduced by arching (Janssen's silo theory); the required pressure is the maximum over
    the wedge angle. It becomes nearly constant once C/D exceeds about one and falls sharply with cohesion. Units
    m, kN/m3, kPa. Effective stresses: add the pore pressure at the face for the total support pressure."""
    _check_phi(phi_deg)
    p, om = _wedge_silo(d_m, cover_m, gamma_kn_m3, c_kpa, phi_deg, k_silo, k_wedge)
    notes = []
    if cover_m < d_m:
        notes.append("C/D < 1: arching is not fully developed and the pressure still rises with cover")
    if p == 0.0:
        notes.append("the face is self-supporting in this model; credit for cohesion needs testing and a check "
                     "at c' = 0")
    elif c_kpa > 0:
        notes.append("the result is very sensitive to c'; check also at c' = 0")
    return {"sigma_t_eff_kpa": p, "wedge_angle_deg": om, "c_over_d": cover_m / d_m, "notes": notes}


@tool("face_stability_pressure_window", chapters=["13", "F"], book_ref="sec:face-support-pressure",
      summary="Face pressure window at the crown below the water table: collapse (wedge-silo + water) vs blow-out",
      params={**WEDGE,
              "gamma_sat_kn_m3": {"type": "number", "exclusiveMinimum": 0,
                                  "description": "saturated (total) unit weight of the ground (kN/m3), greater "
                                                 "than gamma_w"},
              "water_above_surface_m": {"type": "number", "minimum": 0, "default": 0.0,
                                        "description": "depth of free water above the ground surface, e.g. a "
                                                       "river (m); 0 = water table at the surface. The water table "
                                                       "must be at or above the surface; for a deeper water table "
                                                       "use face_stability_wedge_silo and add the pore pressure by "
                                                       "hand"},
              "gamma_w_kn_m3": {"type": "number", "exclusiveMinimum": 0, "default": GAMMA_W,
                                "description": "unit weight of water (kN/m3), default 9.81"}},
      returns={"collapse_kpa": "minimum pressure at the crown: wedge-silo effective + pore pressure (kPa)",
               "blowout_kpa": "maximum pressure at the crown: total overburden (kPa)",
               "window_kpa": "blow-out minus collapse (kPa); negative = closed",
               "window_open": "true if blow-out exceeds collapse",
               "sigma_t_eff_kpa": "wedge-silo effective pressure (kPa)", "pore_pressure_kpa": "at the crown (kPa)",
               "closure_cover_m": "cover below which the window is closed (m)"})
def face_stability_pressure_window(d_m, cover_m, phi_deg, gamma_sat_kn_m3, c_kpa=0.0, k_silo=0.8, k_wedge=0.4,
                                   water_above_surface_m=0.0, gamma_w_kn_m3=GAMMA_W):
    """Operating window of a closed-face machine at the crown (Chapter 13, fig:face-pressure-window), water table
    at or above the ground surface only (a deeper water table is not represented). Lower bound (collapse):
    wedge-silo pressure in submerged ground, taken as uniform over the face, plus the pore pressure. Upper bound
    (blow-out): total overburden at the crown. No margins are included (Appendix F adds a control margin to the
    lower and subtracts one from the upper bound). If the window is closed the alignment or the method must change."""
    _check_phi(phi_deg)
    if gamma_sat_kn_m3 <= gamma_w_kn_m3:
        raise ToolError(f"saturated unit weight {gamma_sat_kn_m3:g} kN/m3 is not greater than that of water "
                        f"{gamma_w_kn_m3:g} kN/m3: the submerged unit weight would be negative")
    gsub = gamma_sat_kn_m3 - gamma_w_kn_m3
    hw = water_above_surface_m

    def bounds(cov):
        eff = _wedge_silo(d_m, cov, gsub, c_kpa, phi_deg, k_silo, k_wedge)[0]
        u = gamma_w_kn_m3 * (cov + hw)
        return eff, u, eff + u, gamma_sat_kn_m3 * cov + gamma_w_kn_m3 * hw

    eff, u, lo, hi = bounds(cover_m)

    def g(cov):
        b = bounds(cov)
        return b[3] - b[2]

    grid = np.linspace(0.0, max(4 * d_m, 2 * cover_m, 40.0), 401)
    vals = [g(x) for x in grid]
    closure = None
    if vals[0] >= 0:
        closure = 0.0
    else:
        for j in range(1, len(grid)):
            if vals[j] >= 0:
                closure = brentq(g, grid[j - 1], grid[j], xtol=1e-6)
                break
    notes = ["pressures at the crown; the blow-out margin is smallest at the crown",
             "no control margins included"]
    if closure is None:
        notes.append("the window stays closed over the cover range searched")
    if hi < lo:
        notes.append("window closed: no face pressure prevents both collapse and blow-out; change the alignment, "
                     "treat the ground or change the method")
    return {"collapse_kpa": lo, "blowout_kpa": hi, "window_kpa": hi - lo, "window_open": hi >= lo,
            "sigma_t_eff_kpa": eff, "pore_pressure_kpa": u, "closure_cover_m": closure, "notes": notes}
