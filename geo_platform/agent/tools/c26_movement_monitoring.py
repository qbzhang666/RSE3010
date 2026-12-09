"""Chapter 26: ground movement, building damage assessment and the observational method.

Greenfield troughs come from geo_platform.settlement (the same code as the companion application and the book's
figures), superposed over one or more bores. The Gaussian trough of a single tunnel is the Chapter 17 tool; this
module covers what Chapter 26 does with it: the first-stage screen of a building footprint, the deflection ratio
in sagging and hogging, the damage category from deflection ratio and horizontal strain, the trough at depth,
volume loss back-calculated from a trough, settlement over legacy voids, and trigger levels and rates.
"""

from __future__ import annotations

import math

import numpy as np

from ... import settlement
from ..._lazy import lazy
from ..core import ToolError, tool

brentq = lazy("scipy.optimize", "brentq")
ndtr = lazy("scipy.special", "ndtr")      # standard normal CDF

# Limiting tensile strain at the category boundaries (per cent), Appendix E (sec:settlement-parameters-and-conversions)
_CATEGORIES = (("negligible", 0.0, 0.05), ("very slight", 0.05, 0.075), ("slight", 0.075, 0.15),
               ("moderate", 0.15, 0.3), ("severe to very severe", 0.3, math.inf))

BORE = {
    "type": "object",
    "properties": {
        "offset_m": {"type": "number",
                     "description": "horizontal position of the tunnel axis (m) on the same transverse axis as the "
                                    "building footprint"},
        "z0_m": {"type": "number", "exclusiveMinimum": 0,
                 "description": "depth from the surface to the tunnel AXIS z0 (m), not the cover to the crown"},
        "diameter_m": {"type": "number", "exclusiveMinimum": 0,
                       "description": "excavated DIAMETER D (m), not the radius"},
        "vl_pct": {"type": "number", "exclusiveMinimum": 0,
                   "description": "volume loss V_L in PER CENT (1.0 for 1 per cent, not 0.01)"},
        "k": {"type": "number", "exclusiveMinimum": 0, "maximum": 1.5,
              "description": "trough width parameter K, i = K z0 (0.5 in stiff clay)"},
    },
    "required": ["offset_m", "z0_m", "diameter_m", "vl_pct", "k"],
    "additionalProperties": False,
}
BORES = {"bores": {"type": "array", "items": BORE, "minItems": 1, "maxItems": 4,
                   "description": "the bores, each with its own volume loss (the second of twin drives is usually "
                                  "higher); troughs are superposed"}}
FOOTPRINT = {
    "y_left_m": {"type": "number", "description": "one edge of the building footprint on the transverse axis (m)"},
    "y_right_m": {"type": "number", "description": "the other edge of the building footprint (m)"},
}


def _bores(bores: list[dict]) -> tuple[list[settlement.Bore], list[str]]:
    out, notes = [], []
    for j, b in enumerate(bores):
        if b["z0_m"] <= b["diameter_m"] / 2:
            raise ToolError(f"bore {j + 1}: axis depth {b['z0_m']:g} m is not below the crown of a "
                            f"{b['diameter_m']:g} m bore; z0 is the depth to the axis and must exceed D/2")
        if b["z0_m"] - b["diameter_m"] / 2 < b["diameter_m"]:
            notes.append(f"bore {j + 1}: cover below one diameter; the empirical trough is least reliable there")
        if b["vl_pct"] < 0.1:
            notes.append(f"bore {j + 1}: V_L = {b['vl_pct']:g} per cent is far below tab:volume-loss (0.3 to 3.0 "
                         "per cent); check it was not given as a fraction (0.01 for 1 per cent)")
        elif b["vl_pct"] < 0.3:
            notes.append(f"bore {j + 1}: V_L = {b['vl_pct']:g} per cent is below the range of tab:volume-loss "
                         "(lowest 0.3 per cent)")
        if b["vl_pct"] > 3.0:
            notes.append(f"bore {j + 1}: V_L = {b['vl_pct']:g} per cent is above the range of tab:volume-loss")
        out.append(settlement.Bore(b["offset_m"], b["z0_m"], b["diameter_m"], b["vl_pct"], b["k"]))
    return out, notes


def _footprint(y_left_m, y_right_m) -> tuple[float, float]:
    a, b = sorted((float(y_left_m), float(y_right_m)))
    if b - a <= 0:
        raise ToolError("the building footprint has zero length; give two different edges")
    return a, b


def _curv(bores: list[settlement.Bore], y) -> np.ndarray:
    """d2S/dy2 of the superposed trough (mm/m2); negative where the ground sags."""
    y = np.asarray(y, float)
    out = np.zeros_like(y)
    for b in bores:
        dy = y - b.offset
        out += b.smax_mm * np.exp(-dy ** 2 / (2 * b.i ** 2)) * (dy ** 2 / b.i ** 4 - 1 / b.i ** 2)
    return out


@tool("building_greenfield_screen", chapters=["26", "F"], book_ref="sec:damage-assessment",
      summary="First-stage screen of a building on the superposed greenfield trough: settlement, slope, strain",
      params={**BORES, **FOOTPRINT,
              "s_limit_mm": {"type": "number", "exclusiveMinimum": 0, "default": 10.0,
                             "description": "settlement criterion of the screen (mm); the book uses about 10 mm"},
              "slope_limit": {"type": "number", "exclusiveMinimum": 0, "default": 0.002,
                              "description": "slope criterion as a ratio (1 in 500 = 0.002)"}},
      returns={"max_settlement_mm": "largest greenfield settlement over the footprint (mm)",
               "max_slope": "steepest ground slope over the footprint (-)",
               "max_tensile_strain_pct": "largest tensile horizontal strain over the footprint (%)",
               "outcome": "'screened out' or 'assess further'", "excluded": "true if screened out",
               "settlement_margin_mm": "s_limit - max settlement (mm, negative = exceeded)",
               "smax_per_bore_mm": "S_max of each bore alone (mm)", "i_per_bore_m": "trough width i of each bore (m)"})
def building_greenfield_screen(bores, y_left_m, y_right_m, s_limit_mm=10.0, slope_limit=0.002):
    """First stage of the staged building assessment (Chapter 26, Appendix F step 4). The Gaussian troughs of the
    bores, S = S_max exp(-y^2/2i^2) with i = K z0 and S_max = (V_L/100)(pi D^2/4)/(i sqrt(2 pi)), are superposed, and
    the building is screened out only where BOTH its maximum settlement is below about 10 mm AND its slope is
    below 1 in 500. The building is taken to follow the greenfield ground. Lengths in m, V_L in per cent."""
    bs, notes = _bores(bores)
    a, b = _footprint(y_left_m, y_right_m)
    r = settlement.screen_building(bs, a, b, s_limit_mm, slope_limit)
    excluded = bool(r["excluded"])
    return {"max_settlement_mm": r["max_settlement_mm"], "max_slope": r["max_slope"],
            "max_slope_one_in": (1 / r["max_slope"]) if r["max_slope"] > 0 else None,
            "max_tensile_strain_pct": r["max_tensile_strain_microstrain"] * 1e-4,
            "max_tensile_strain_microstrain": r["max_tensile_strain_microstrain"],
            "excluded": excluded, "outcome": "screened out" if excluded else "assess further",
            "settlement_margin_mm": s_limit_mm - r["max_settlement_mm"],
            "smax_per_bore_mm": [x.smax_mm for x in bs], "i_per_bore_m": [x.i for x in bs], "notes": notes}


def _segment(bores, a, b, n=4001):
    y = np.linspace(a, b, n)
    s = settlement.transverse(bores, y)
    chord = s[0] + (s[-1] - s[0]) * (y - a) / (b - a)
    dev = s - chord
    k = int(np.argmax(np.abs(dev)))
    return float(abs(dev[k])), float(y[k])


@tool("building_deflection_ratio", chapters=["26", "F"], book_ref="fig:deflection-ratio",
      summary="Sagging and hogging lengths of a building on the greenfield trough, their deflections and ratios",
      params={**BORES, **FOOTPRINT},
      returns={"segments": "list of {mode, y_start_m, y_end_m, length_m, delta_mm, deflection_ratio}",
               "sag_length_m": "total sagging length (m)", "hog_length_m": "total hogging length (m)",
               "max_sag_delta_mm": "largest sagging relative deflection (mm)",
               "max_hog_delta_mm": "largest hogging relative deflection (mm)",
               "sag_deflection_ratio": "largest Delta/L in sagging (-)",
               "hog_deflection_ratio": "largest Delta/L in hogging (-)", "inflection_points_m": "split points (m)",
               "sag_max_tensile_eps_h_pct": "largest tensile horizontal strain within the sagging parts (%, 0 if "
                                            "all compressive), ready for damage_category_strain",
               "hog_max_tensile_eps_h_pct": "largest tensile horizontal strain within the hogging parts (%)"})
def building_deflection_ratio(bores, y_left_m, y_right_m):
    """Deflection ratio of a building that follows the greenfield trough (Burland and Wroth's deep beam, Chapter 26).
    The footprint is split at the points of inflection of the superposed trough (y = i for one bore); within each
    part the relative deflection Delta is the largest departure of the trough from the chord joining the part's
    ends, and the deflection ratio is Delta/L. Sagging lies between the points of inflection (|y| < i for one bore),
    hogging beyond them. Each part also carries its largest tensile horizontal strain, eps_h = (S_y/z0)(y^2/i^2 - 1)
    summed over the bores, in PER CENT. Lengths in m, Delta in mm, ratios dimensionless."""
    bs, notes = _bores(bores)
    a, b = _footprint(y_left_m, y_right_m)
    grid = np.linspace(a, b, 2001)
    c = _curv(bs, grid)
    cuts = []
    for j in range(len(grid) - 1):
        if c[j] == 0.0 or c[j] * c[j + 1] < 0:
            cuts.append(brentq(lambda t: float(_curv(bs, [t])[0]), grid[j], grid[j + 1]) if c[j] != 0 else grid[j])
    edges = [a] + [x for x in cuts if a + 1e-9 < x < b - 1e-9] + [b]
    segs = []
    for y0, y1 in zip(edges[:-1], edges[1:]):
        mode = "sagging" if float(_curv(bs, [(y0 + y1) / 2])[0]) < 0 else "hogging"
        dlt, _ = _segment(bs, y0, y1)
        L = y1 - y0
        _, eps_ue = settlement.horizontal(bs, np.linspace(y0, y1, 2001))
        segs.append({"mode": mode, "y_start_m": y0, "y_end_m": y1, "length_m": L, "delta_mm": dlt,
                     "deflection_ratio": dlt / (L * 1000.0),
                     "max_tensile_eps_h_pct": max(float(eps_ue.max()), 0.0) * 1e-4})
        if L < 2.0:
            notes.append(f"{mode} part of {L:.1f} m only; its deflection ratio is not meaningful")
    out = {"segments": segs, "inflection_points_m": edges[1:-1]}
    for mode, key in (("sagging", "sag"), ("hogging", "hog")):
        part = [s for s in segs if s["mode"] == mode]
        out[f"{key}_length_m"] = sum(s["length_m"] for s in part)
        out[f"max_{key}_delta_mm"] = max((s["delta_mm"] for s in part), default=0.0)
        out[f"{key}_deflection_ratio"] = max((s["deflection_ratio"] for s in part), default=0.0)
        out[f"{key}_max_tensile_eps_h_pct"] = max((s["max_tensile_eps_h_pct"] for s in part), default=0.0)
    out["notes"] = notes
    return out


@tool("damage_category_strain", chapters=["26", "E"], book_ref="fig:damage-interaction",
      summary="Damage category from deflection ratio and horizontal strain (deep beam with horizontal strain superposed)",
      params={"deflection_ratio": {"type": "number", "minimum": 0,
                                   "description": "deflection ratio Delta/L, dimensionless (1.8e-4, not 0.018 %)"},
              "eps_h_pct": {"type": "number", "default": 0.0,
                            "description": "horizontal ground strain in PER CENT, tension positive "
                                          "(1000 microstrain = 0.1 %); compression is taken as zero"},
              "mode": {"type": "string", "enum": ["hogging", "sagging"],
                       "description": "hogging (neutral axis at the bottom fibre; the book's chart) or sagging "
                                      "(neutral axis at mid-height; Burland and Wroth 1974, not printed in the book)"},
              "l_over_h": {"type": "number", "exclusiveMinimum": 0,
                           "description": "length of the hogging or sagging part over building height L/H (-)"},
              "e_over_g": {"type": "number", "exclusiveMinimum": 0, "default": 2.6,
                           "description": "ratio of Young's to shear modulus of the building E/G (2.6 isotropic, "
                                          "the book's chart; larger, e.g. 12.5, for framed buildings)"},
              "poisson_ratio": {"type": "number", "minimum": 0, "exclusiveMaximum": 0.5, "default": None,
                                "description": "Poisson's ratio for the Boscardin-Cording superposition (-); "
                                               "if omitted it is taken from isotropy, E/G = 2(1 + nu)"}},
      returns={"eps_bending_pct": "bending strain from Delta/L (%)", "eps_diagonal_pct": "diagonal strain from Delta/L (%)",
               "eps_bending_total_pct": "bending plus horizontal strain (%)",
               "eps_diagonal_total_pct": "diagonal strain combined with horizontal strain (%)",
               "max_tensile_strain_pct": "the larger of the two (%)", "category": "damage category",
               "category_lower_pct": "lower bound of its limiting tensile strain (%)",
               "category_upper_pct": "upper bound (%)"})
def damage_category_strain(deflection_ratio, mode, l_over_h, eps_h_pct=0.0, e_over_g=2.6, poisson_ratio=None):
    """Damage category of a hogging or sagging length (Chapter 26, fig:damage-interaction). Burland and Wroth's deep
    beam converts Delta/L into a maximum bending strain and a maximum diagonal strain; the horizontal strain is
    superposed as Boscardin and Cording proposed: eps_br = eps_b + eps_h and eps_dr = eps_h (1 - nu)/2 +
    sqrt((eps_h (1 + nu)/2)^2 + eps_d^2). The larger is compared with the limiting tensile strains of Appendix E:
    0.05, 0.075, 0.15, 0.3 per cent; severe and very severe are not separated by strain. The book's chart is for
    hogging; the sagging coefficients (neutral axis at mid-height) are Burland and Wroth's, not printed in the book."""
    notes = []
    if poisson_ratio is None:
        nu = e_over_g / 2 - 1
        if not 0.0 <= nu < 0.5:
            raise ToolError(f"E/G = {e_over_g:g} with Poisson's ratio taken from isotropy, E/G = 2(1 + nu), gives "
                            f"nu = {nu:.2f}, outside 0 to 0.5; give poisson_ratio explicitly for the "
                            "Boscardin-Cording superposition (the deep beam itself accepts any E/G)")
    else:
        nu = poisson_ratio
    lh = l_over_h
    if mode == "hogging":
        cb = lh / 12 + e_over_g / (2 * lh)
        cd = 1 + lh ** 2 / (6 * e_over_g)
    else:
        cb = lh / 6 + e_over_g / (4 * lh)
        cd = 1 + 2 * lh ** 2 / (3 * e_over_g)
    if eps_h_pct < 0:
        notes.append("compressive horizontal strain taken as zero")
    eh = max(eps_h_pct, 0.0)
    if eh > 1.0:
        notes.append(f"eps_h = {eps_h_pct:g} per cent is far beyond the chart; check it is in per cent")
    dl_pct = deflection_ratio * 100
    eb, ed = dl_pct / cb, dl_pct / cd
    ebr = eb + eh
    edr = eh * (1 - nu) / 2 + math.sqrt((eh * (1 + nu) / 2) ** 2 + ed ** 2)
    et = max(ebr, edr)
    name, lo, hi = next(c for c in _CATEGORIES if c[1] <= et < c[2])
    if mode == "sagging":
        notes.append("sagging: neutral axis at mid-height (Burland and Wroth 1974); these coefficients are not "
                     "printed in the book, whose chart is drawn for hogging")
    return {"eps_bending_pct": eb, "eps_diagonal_pct": ed, "eps_bending_total_pct": ebr,
            "eps_diagonal_total_pct": edr, "max_tensile_strain_pct": et,
            "governing": "bending" if ebr >= edr else "diagonal", "category": name,
            "category_lower_pct": lo, "category_upper_pct": hi if math.isfinite(hi) else None,
            "deflection_ratio_per_unit_bending_strain": cb, "deflection_ratio_per_unit_diagonal_strain": cd,
            "notes": notes}


@tool("subsurface_trough_width", chapters="26", book_ref="sec:movement-field",
      summary="Trough width and maximum settlement at a depth above a tunnel in clay (Mair et al. 1993)",
      params={"z0_m": BORE["properties"]["z0_m"], "z_m": {"type": "number", "minimum": 0,
              "description": "DEPTH below the ground surface of the level considered (m), e.g. a pile toe; "
                             "not the height above the axis"},
              "diameter_m": BORE["properties"]["diameter_m"], "vl_pct": BORE["properties"]["vl_pct"],
              "ground": {"type": "string", "enum": ["clay", "granular"],
                         "description": "ground type; the expression is for clays"},
              "y_m": {"type": "number", "default": 0.0, "description": "offset from the tunnel axis (m)"}},
      returns={"i_m": "trough width at depth z (m)", "i_surface_m": "trough width at the surface (m)",
               "s_max_mm": "maximum settlement at depth z (mm)", "s_max_surface_mm": "at the surface (mm)",
               "s_mm": "settlement at depth z and offset y (mm)", "width_ratio": "i(z)/i(0) (-)",
               "depth_ratio": "S_max(z)/S_max(0) (-)", "vs_m3_per_m": "trough volume per metre (m3/m)"})
def subsurface_trough_width(z0_m, z_m, diameter_m, vl_pct, ground, y_m=0.0):
    """Subsurface settlement trough in clay (Chapter 26): i = 0.175 z0 + 0.325 (z0 - z), which gives 0.5 z0 at the
    surface. The trough volume V_s = (V_L/100) pi D^2/4 is taken as unchanged with depth (undrained clay), so
    S_max(z) = V_s/(i sqrt(2 pi)). Use for piled foundations, at the pile toe. Valid in clay above the crown only."""
    if ground != "clay":
        raise ToolError("the trough width at depth i = 0.175 z0 + 0.325 (z0 - z) and the constant-volume assumption "
                        "are for clays (undrained); they do not apply in granular ground")
    crown = z0_m - diameter_m / 2
    if crown <= 0:
        raise ToolError("the axis depth is less than the radius: the tunnel is not below the surface")
    if z_m >= crown:
        raise ToolError(f"depth z = {z_m:g} m is at or below the tunnel crown ({crown:g} m): the subsurface trough "
                        "applies only to ground above the crown")
    vs = vl_pct / 100 * math.pi * diameter_m ** 2 / 4
    i0 = 0.5 * z0_m
    i = 0.175 * z0_m + 0.325 * (z0_m - z_m)
    smax = vs / (i * math.sqrt(2 * math.pi)) * 1000
    smax0 = vs / (i0 * math.sqrt(2 * math.pi)) * 1000
    notes = []
    if crown - z_m < 0.5 * diameter_m:
        notes.append("level within half a diameter of the crown; the empirical expression is least reliable there")
    return {"i_m": i, "i_surface_m": i0, "s_max_mm": smax, "s_max_surface_mm": smax0,
            "s_mm": smax * math.exp(-y_m ** 2 / (2 * i ** 2)), "width_ratio": i / i0, "depth_ratio": smax / smax0,
            "vs_m3_per_m": vs, "notes": notes}


@tool("volume_loss_from_trough", chapters=["26", "28"], book_ref="sec:movement-field",
      summary="Volume loss back-calculated from a trough's S_max and width, or the V_L a settlement limit admits",
      params={"s_max_mm": {"type": "number", "exclusiveMinimum": 0,
                           "description": "maximum settlement of the trough (mm), measured or a limit"},
              "diameter_m": BORE["properties"]["diameter_m"],
              "i_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                      "description": "trough width i (m), distance from the centreline to the inflection point"},
              "k": {"type": "number", "exclusiveMinimum": 0, "maximum": 1.5, "default": None,
                    "description": "trough width parameter K (give with z0_m instead of i_m)"},
              "z0_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                       "description": "depth to the tunnel AXIS (m), with k"}},
      returns={"vl_pct": "volume loss (per cent)", "vs_m3_per_m": "trough volume per metre (m3/m)",
               "i_m": "trough width (m)", "max_slope": "steepest slope of the trough, at y = i (-)",
               "s_max_per_1pct_mm": "S_max per 1 per cent volume loss (mm)"})
def volume_loss_from_trough(s_max_mm, diameter_m, i_m=None, k=None, z0_m=None):
    """Inverse of the Gaussian trough (Chapters 26 and 28): V_s = sqrt(2 pi) i S_max and V_L = 100 V_s/(pi D^2/4).
    Back-calculates the volume loss from a measured trough, or the largest volume loss a settlement limit admits.
    Give the trough width i directly, or K and the depth to axis z0 (i = K z0). Also returns the steepest slope,
    S_max exp(-1/2)/i at y = i, for the 1 in 500 check."""
    if i_m is None:
        if k is None or z0_m is None:
            raise ToolError("give the trough width i_m, or both k and z0_m")
        i_m = k * z0_m
    elif k is not None and z0_m is not None and abs(k * z0_m - i_m) > 0.05 * i_m:
        raise ToolError(f"i = {i_m:g} m contradicts K z0 = {k * z0_m:g} m")
    if z0_m is not None and z0_m <= diameter_m / 2:
        raise ToolError("the axis depth must exceed the radius")
    vs = math.sqrt(2 * math.pi) * i_m * s_max_mm / 1000
    vl = 100 * vs / (math.pi * diameter_m ** 2 / 4)
    notes = []
    if vl > 3.0:
        notes.append(f"V_L = {vl:.1f} per cent is above the range of tab:volume-loss; check the inputs")
    return {"vl_pct": vl, "vs_m3_per_m": vs, "i_m": i_m, "max_slope": s_max_mm / 1000 * math.exp(-0.5) / i_m,
            "s_max_per_1pct_mm": s_max_mm / vl, "notes": notes}


@tool("subsidence_void_migration", chapters="26", book_ref="sec:void-subsidence",
      summary="Height a void migrates upward before the bulked collapse fills it, and whether it reaches the surface",
      params={"void_height_m": {"type": "number", "exclusiveMinimum": 0, "description": "void height H_v (m)"},
              "bulking_factor": {"type": "number", "exclusiveMinimum": 0,
                                 "description": "bulking factor B of the collapsed material (-), e.g. 1.15 to 1.30"},
              "cover_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "rock and soil above the void roof (m), optional"}},
      returns={"migration_height_m": "h = H_v/(B - 1) (m)", "reaches_surface": "true if h exceeds the cover",
               "margin_m": "cover - h (m)"})
def subsidence_void_migration(void_height_m, bulking_factor, cover_m=None):
    """Void migration over legacy workings (Chapter 26): a roof thickness h collapsing into a void of height H_v
    bulks to fill it when (B - 1) h = H_v, so h = H_v/(B - 1). If h exceeds the cover a sinkhole reaches the
    surface. The result is acutely sensitive to B, which is poorly known; requires B > 1."""
    if bulking_factor <= 1.0:
        raise ToolError(f"bulking factor {bulking_factor:g}: migration arrests only if the collapsed material bulks "
                        "(B > 1); without bulking nothing stops the void working upward")
    h = void_height_m / (bulking_factor - 1)
    out = {"migration_height_m": h, "notes": []}
    if cover_m is not None:
        out.update(reaches_surface=h >= cover_m, margin_m=cover_m - h)
    if bulking_factor > 1.6:
        out["notes"].append("B above 1.6 is unusually high")
    return out


@tool("building_settlement_development", chapters="26", book_ref="fig:settlement-development",
      summary="Share of the final settlement developed at a section as the face approaches and passes",
      params={"x_behind_face_m": {"type": "number",
                                  "description": "distance of the section BEHIND the face (m); negative ahead of it"},
              "i_m": {"type": "number", "exclusiveMinimum": 0, "description": "trough width i = K z0 (m)"},
              "s_final_mm": {"type": "number", "minimum": 0, "default": None,
                             "description": "final settlement at the section (mm), optional"}},
      returns={"fraction": "S/S_final (-)", "s_mm": "settlement developed (mm), if s_final_mm is given",
               "x_over_i": "distance behind the face over i (-)"})
def building_settlement_development(x_behind_face_m, i_m, s_final_mm=None):
    """Longitudinal development of settlement (Chapter 26): cumulative normal form, S/S_final = Phi(x/i) with x the
    distance behind the face. Half the final value occurs as the face passes and nearly all of it two trough widths
    behind; ahead of the face a structure hogs, and sags once the trough deepens beneath it."""
    f = float(ndtr(x_behind_face_m / i_m))
    out = {"fraction": f, "x_over_i": x_behind_face_m / i_m}
    if s_final_mm is not None:
        out["s_mm"] = f * s_final_mm
    return out


@tool("trigger_level_status", chapters="26", book_ref="sec:triggers-interpretation",
      summary="Green, amber or red status of a reading against trigger levels set between prediction and limit",
      params={"reading_mm": {"type": "number", "description": "measured movement (mm)"},
              "predicted_mm": {"type": "number", "minimum": 0, "description": "design prediction (mm)"},
              "amber_mm": {"type": "number", "exclusiveMinimum": 0, "description": "amber trigger (mm)"},
              "red_mm": {"type": "number", "exclusiveMinimum": 0, "description": "red trigger (mm)"},
              "limit_mm": {"type": "number", "exclusiveMinimum": 0,
                           "description": "limit the design can tolerate (mm)"}},
      returns={"level": "green, amber, red or beyond limit", "to_amber_mm": "amber - reading (mm)",
               "to_red_mm": "red - reading (mm)", "to_limit_mm": "limit - reading (mm)"})
def trigger_level_status(reading_mm, predicted_mm, amber_mm, red_mm, limit_mm):
    """Trigger levels (Chapter 26, fig:trigger-levels): amber marks behaviour departing from the prediction while
    still acceptable (more monitoring and review), red marks the approach to the limit (contingency measure). The
    levels must lie in order prediction < amber < red <= limit, or they fire on predicted behaviour or never fire.
    Each level still needs an owner, an escalation path and a prepared action."""
    if not predicted_mm < amber_mm:
        raise ToolError("amber at or below the prediction would fire on the predicted behaviour itself; amber must "
                        "lie above the design prediction")
    if not amber_mm < red_mm:
        raise ToolError("amber must lie below red")
    if not red_mm <= limit_mm:
        raise ToolError("red above the limit would fire only after the limit is exceeded")
    level = ("green" if reading_mm < amber_mm else "amber" if reading_mm < red_mm
             else "red" if reading_mm < limit_mm else "beyond limit")
    return {"level": level, "to_amber_mm": amber_mm - reading_mm, "to_red_mm": red_mm - reading_mm,
            "to_limit_mm": limit_mm - reading_mm, "notes": []}


@tool("trigger_rate_trend", chapters="26", book_ref="sec:triggers-interpretation",
      summary="Rate of a displacement record and whether it is decelerating, steady or accelerating",
      params={"times_d": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 60,
                          "description": "reading times (days), increasing"},
              "readings_mm": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 60,
                              "description": "displacements at those times (mm)"}},
      returns={"rate_first_mm_per_d": "rate over the first interval (mm/day)",
               "rate_last_mm_per_d": "rate over the last interval (mm/day)", "rate_ratio": "last/first rate (-)",
               "trend": "decelerating, steady or accelerating (screening label, see notes)",
               "interval_rates_mm_per_d": "rate over every interval (mm/day), to judge the trend as a whole",
               "total_mm": "movement over the record (mm)"})
def trigger_rate_trend(times_d, readings_mm):
    """The rate rather than the magnitude (Chapter 26): displacement that grows and decelerates indicates a system
    approaching equilibrium; one growing at a constant or increasing rate does not, and a smaller convergence at a
    steady rate is the more serious observation. The book gives no numerical criterion: the trend label here is this
    tool's own screening convention (last/first interval rate below 0.8 decelerating, above 1.25 accelerating,
    otherwise steady). Judge the record from all the interval rates, since one noisy reading can flip the label."""
    t, u = np.asarray(times_d, float), np.asarray(readings_mm, float)
    if len(t) != len(u):
        raise ToolError("times_d and readings_mm must have the same length")
    if np.any(np.diff(t) <= 0):
        raise ToolError("times must increase")
    r = np.diff(u) / np.diff(t)
    r0, r1 = float(r[0]), float(r[-1])
    notes = ["trend label: the tool's screening convention (0.8 and 1.25 on last/first interval rate), not a "
             "criterion printed in the book"]
    if abs(r0) < 1e-12:
        if abs(r1) < 1e-12:
            ratio, trend = 1.0, "steady"
        else:
            ratio, trend = None, "accelerating"
    else:
        ratio = r1 / r0
        trend = "decelerating" if ratio < 0.8 else "accelerating" if ratio > 1.25 else "steady"
    if r0 < 0 or r1 < 0:
        notes.append("negative rate: check the sign convention or for instrument drift")
    return {"rate_first_mm_per_d": r0, "rate_last_mm_per_d": r1, "rate_ratio": ratio, "trend": trend,
            "interval_rates_mm_per_d": [float(x) for x in r], "total_mm": float(u[-1] - u[0]), "notes": notes}
