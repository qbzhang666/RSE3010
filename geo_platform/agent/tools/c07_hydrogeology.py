"""Chapter 7: groundwater and hydrogeology.

Steady inflow per metre (Goodman et al. 1965), the same total concentrated at discrete features, the drawdown
settlement trough against the volume-loss trough, the water pressure on a drained and a tanked lining, the Lugeon
conversion of Appendix E, and the control measures of Table tab:groundwater-control. The methods exist only in the
figure script tools/figs/f2.py (goodman_q, inflow_discrete, drained_tanked, drawdown_trough), so they are
reimplemented here. The golden tests check values the book prints (captions of Chapter 7, the q/k_w of Chapter 28,
the constants of Appendix E) or, where it prints only the equation, values derived by hand from that equation.
"""

from __future__ import annotations

import math

from ..._lazy import lazy
from ..core import ToolError, tool

erfc = lazy("scipy.special", "erfc")
erfcinv = lazy("scipy.special", "erfcinv")

TO_LMIN = 1000.0 * 60.0          # m3/s per m -> L/min per m
LUGEON_M_S = 1.3e-7              # Appendix E (app:constants): 1 Lu ~ 1.3e-7 m/s
GAMMA_W = 9.81                   # Appendix E: a head of 1 m of water = 9.81 kPa
DAY_S = 86400.0
ERFCINV_HALF = 0.4769362762044699     # erfcinv(0.5), written out so loading the module needs no scipy
ERFCINV_TENTH = 1.1630871536766743    # erfcinv(0.1)

GOODMAN = {
    "k_w_m_s": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e-2,
                "description": "hydraulic conductivity k_w of the ground (m/s); NOT Lugeon units (convert first: "
                               "1 Lu ~ 1.3e-7 m/s). The book's plotted range is 1e-9 to 1e-4 m/s"},
    "h_m": {"type": "number", "exclusiveMinimum": 0,
            "description": "H: depth of the tunnel AXIS below the water table (m); not the depth below the ground "
                           "surface, not the cover to the crown"},
    "r0_m": {"type": "number", "exclusiveMinimum": 0,
             "description": "tunnel RADIUS r_0 (m), not the diameter"},
}


def _goodman(k_w_m_s: float, h_m: float, r0_m: float) -> tuple[float, list[str]]:
    """q (m3/s per m) from q = 2 pi k H / ln(2H/r0), with the chapter's validity checks."""
    if h_m <= r0_m:
        raise ToolError(f"H = {h_m:g} m is not greater than r0 = {r0_m:g} m: the water table is at or below the "
                        "crown, so the tunnel is not below a water table and the Goodman solution (axis at depth H "
                        "below a water table, H large compared with r0) does not apply")
    notes = []
    if h_m < 5 * r0_m:
        notes.append(f"H/r0 = {h_m / r0_m:.1f}: the book requires H large compared with r0; below H = 5 r0 (this "
                     "tool's own rule of thumb, not a limit the book gives) treat the result as approximate")
    if k_w_m_s > 1e-4:
        notes.append(f"k_w = {k_w_m_s:g} m/s is above the book's plotted range (1e-9 to 1e-4 m/s): check that it is "
                     "in m/s and not in Lugeon units")
    return 2 * math.pi * k_w_m_s * h_m / math.log(2 * h_m / r0_m), notes


@tool("inflow_goodman_steady", chapters="7", book_ref="sec:inflow-prediction",
      summary="Steady groundwater inflow per metre of tunnel, q = 2 pi k_w H / ln(2H/r0) (Goodman et al. 1965)",
      params={**GOODMAN,
              "length_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                           "description": "length of drive (m) for a total inflow; optional"},
              "flow_regime": {"type": "string", "enum": ["porous", "fracture_controlled"], "default": "porous",
                              "description": "porous-medium or fracture-controlled flow (diagnose before using)"}},
      returns={"q_m2_s": "inflow per metre of tunnel (m3/s per m)", "q_l_min_per_m": "inflow (L/min per m)",
               "q_m3_d_per_m": "inflow (m3/day per m)", "total_l_min": "total over length_m (L/min)",
               "total_m3_d": "total over length_m (m3/day)", "h_over_r0": "H/r0 (-)",
               "q_over_k_w_m": "q / k_w = 2 pi H / ln(2H/r0) (m), the geometric factor"})
def inflow_goodman_steady(k_w_m_s, h_m, r0_m, length_m=None, flow_regime="porous"):
    """Steady inflow per unit length of a tunnel of radius r0 whose axis lies H below a water table held at
    constant level (Chapter 7): q = 2 pi k_w H / ln(2H/r0). Units: k_w in m/s, H and r0 in m; q in m3/s per m and
    L/min per m. It gives the eventual steady rate, not the transient peak on first intersecting a feature, and in
    fracture-controlled ground only the average along the drive, not its distribution. Requires H > r0."""
    q, notes = _goodman(k_w_m_s, h_m, r0_m)
    notes.append("steady rate; the inflow on first intersecting a water-bearing feature is higher while storage "
                 "drains")
    if flow_regime == "fracture_controlled":
        notes.append("fracture-controlled flow: this is the average along the drive; the inflow concentrates at "
                     "discrete features (see inflow_discrete_features)")
    out = {"q_m2_s": q, "q_l_min_per_m": q * TO_LMIN, "q_m3_d_per_m": q * DAY_S, "h_over_r0": h_m / r0_m,
           "q_over_k_w_m": q / k_w_m_s, "notes": notes}
    if length_m is not None:
        out.update(total_l_min=q * TO_LMIN * length_m, total_m3_d=q * DAY_S * length_m)
    return out


@tool("inflow_discrete_features", chapters="7", book_ref="fig:inflow-discrete",
      summary="Equivalent-continuum inflow redistributed to discrete features: mean and peak feature inflow",
      params={**GOODMAN,
              "drive_length_m": {"type": "number", "exclusiveMinimum": 0, "description": "length of the drive (m)"},
              "n_features": {"type": "integer", "minimum": 1, "description": "number of water-bearing features"},
              "feature_share_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 100,
                                    "description": "share of the total inflow carried by the features (%)"},
              "largest_feature_l_min": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                        "description": "inflow of the largest feature (L/min), delivered within "
                                                       "one metre of drive; optional"}},
      returns={"q_uniform_l_min_per_m": "equivalent-continuum inflow (L/min per m)",
               "total_l_min": "total inflow over the drive (L/min)",
               "features_total_l_min": "inflow carried by the features (L/min)",
               "mean_feature_l_min": "mean inflow per feature (L/min)",
               "matrix_l_min_per_m": "inflow from the matrix, spread evenly (L/min per m)",
               "peak_l_min_per_m": "inflow in the metre holding the largest feature (L/min per m)",
               "peak_ratio": "peak metre against the uniform rate (-)"})
def inflow_discrete_features(k_w_m_s, h_m, r0_m, drive_length_m, n_features, feature_share_pct,
                             largest_feature_l_min=None):
    """Fracture-controlled inflow (Chapter 7): the total may be right while the peak, which sizes pumping, is far
    above the average. This reproduces the synthetic illustration of fig:inflow-discrete, not a design method the
    book prints: the Goodman total q L is split into a share carried by n features and the rest spread evenly over
    the matrix. The peak ratio is essentially the largest feature's inflow over the Goodman uniform rate (plus the
    matrix share in that metre); n_features changes only the mean feature inflow. Units: m/s, m, L/min."""
    q, notes = _goodman(k_w_m_s, h_m, r0_m)
    q_u = q * TO_LMIN
    total = q_u * drive_length_m
    feat = total * feature_share_pct / 100.0
    matrix = (total - feat) / drive_length_m
    mean_f = feat / n_features
    out = {"q_uniform_l_min_per_m": q_u, "total_l_min": total, "features_total_l_min": feat,
           "mean_feature_l_min": mean_f, "matrix_l_min_per_m": matrix, "notes": notes}
    if largest_feature_l_min is not None:
        if largest_feature_l_min > feat * (1 + 1e-9):
            raise ToolError(f"the largest feature ({largest_feature_l_min:g} L/min) cannot carry more than all the "
                            f"features together ({feat:.3g} L/min)")
        if largest_feature_l_min < mean_f * (1 - 1e-9):
            raise ToolError(f"the largest feature ({largest_feature_l_min:g} L/min) cannot be below the mean "
                            f"feature inflow ({mean_f:.3g} L/min)")
        peak = largest_feature_l_min + matrix
        out.update(peak_l_min_per_m=peak, peak_ratio=peak / q_u)
    return out


@tool("drawdown_settlement_trough", chapters="7", book_ref="sec:drawdown",
      summary="Width of a drawdown settlement trough, erfc(x/2 sqrt(Dt)), against the volume-loss trough",
      params={"time_d": {"type": "number", "exclusiveMinimum": 0, "description": "time since drainage began (days)"},
              "diffusivity_m2_s": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                   "description": "hydraulic diffusivity D = T/S (m2/s); or give T and S"},
              "transmissivity_m2_s": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                      "description": "aquifer transmissivity T (m2/s)"},
              "storativity": {"type": "number", "exclusiveMinimum": 0, "maximum": 1, "default": None,
                              "description": "aquifer storativity S (-)"},
              "z0_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                       "description": "depth of the tunnel axis below ground (m), for the volume-loss trough"},
              "k_trough": {"type": "number", "exclusiveMinimum": 0, "default": 0.5,
                           "description": "trough width parameter K, i = K z0 (the figure uses 0.5)"},
              "x_m": {"type": "number", "minimum": 0, "default": None,
                      "description": "distance from the tunnel axis at which to evaluate S/S_max (m); optional"},
              "recharge_boundary_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                      "description": "distance to a recharge boundary (m), if one is known"}},
      returns={"diffusivity_m2_s": "D = T/S (m2/s)", "half_width_m": "distance where S/S_max = 0.5 (m)",
               "width_10pct_m": "distance where S/S_max = 0.1 (m)",
               "volume_loss_half_width_m": "distance where the Gaussian trough is at 0.5 (m)",
               "width_ratio": "drawdown half-width / volume-loss half-width, compared at S/S_max = 0.5 (-)",
               "width_ratio_10pct": "the same ratio compared at S/S_max = 0.1 (-)",
               "s_ratio_at_x": "drawdown settlement S/S_max at x (-)",
               "volume_loss_s_ratio_at_x": "volume-loss settlement S/S_max at x (-)"})
def drawdown_settlement_trough(time_d, diffusivity_m2_s=None, transmissivity_m2_s=None, storativity=None,
                               z0_m=None, k_trough=0.5, x_m=None, recharge_boundary_m=None):
    """Settlement taken proportional to drawdown from a drained tunnel (Chapter 7, fig:drawdown-trough):
    S/S_max = erfc(x / (2 sqrt(D t))) with D = T/S, set against the volume-loss trough exp(-x^2/2i^2), i = K z0.
    Widths are compared at S/S_max = 0.5: the caption's "six times wider" does not state the level, and this
    tool's choice (the half-width, as in the figure script) reproduces it; at S/S_max = 0.1 the ratio is larger.
    Units: D in m2/s, t in days, distances in m. One-dimensional diffusion in a homogeneous aquifer of constant T
    and S with no recharge boundary; the trough keeps widening with time."""
    if diffusivity_m2_s is None:
        if transmissivity_m2_s is None or storativity is None:
            raise ToolError("the diffusivity needs D, or both the transmissivity T and the storativity S")
        d = transmissivity_m2_s / storativity
    else:
        d = diffusivity_m2_s
        if transmissivity_m2_s is not None and storativity is not None:
            if abs(transmissivity_m2_s / storativity - d) > 0.02 * d:
                raise ToolError(f"D = {d:g} m2/s contradicts T/S = {transmissivity_m2_s / storativity:g} m2/s")
    L = 2 * math.sqrt(d * time_d * DAY_S)
    half = L * ERFCINV_HALF
    out = {"diffusivity_m2_s": d, "half_width_m": half, "width_10pct_m": L * ERFCINV_TENTH,
           "notes": ["settlement taken proportional to drawdown (compressible strata of uniform properties)"]}
    if z0_m is not None:
        i = k_trough * z0_m
        vl = i * math.sqrt(2 * math.log(2))
        out.update(i_m=i, volume_loss_half_width_m=vl, width_ratio=half / vl,
                   width_ratio_10pct=L * ERFCINV_TENTH / (i * math.sqrt(2 * math.log(10))))
    if x_m is not None:
        out["s_ratio_at_x"] = float(erfc(x_m / L))
        if z0_m is not None:
            out["volume_loss_s_ratio_at_x"] = math.exp(-x_m ** 2 / (2 * (k_trough * z0_m) ** 2))
    if recharge_boundary_m is not None and L * ERFCINV_TENTH > recharge_boundary_m:
        out["notes"].append("the trough reaches the recharge boundary: the infinite-aquifer solution overstates "
                            "the drawdown beyond it")
    return out


@tool("groundwater_lining_pressure", chapters=["7", "E"], book_ref="sec:drained-vs-tanked",
      summary="Water pressure on a drained or a tanked lining at crown, springline and invert",
      params={"lining": {"type": "string", "enum": ["drained", "tanked"],
                         "description": "drained (drainage layer to a sump) or tanked (membrane, full head)"},
              "water_table_above_axis_m": {"type": "number",
                                           "description": "design water table ABOVE the tunnel axis (m); not its "
                                                          "depth below the ground surface"},
              "extrados_radius_m": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "OUTER radius of the lining (m): internal radius plus thickness"},
              "gamma_w_kn_m3": {"type": "number", "exclusiveMinimum": 0, "default": GAMMA_W,
                                "description": "unit weight of water (kN/m3)"}},
      returns={"crown_head_m": "head at the crown (m)", "springline_head_m": "head at the springline (m)",
               "invert_head_m": "head at the invert (m)", "crown_kpa": "pressure at the crown (kPa)",
               "springline_kpa": "pressure at the springline (kPa)", "invert_kpa": "pressure at the invert (kPa)",
               "full_head_invert_kpa": "drained only: the full hydrostatic pressure at the invert if the drains "
                                       "fail (kPa); not a design value the book gives",
               "design_basis": "drained only: what the book says about the water load"})
def groundwater_lining_pressure(lining, water_table_above_axis_m, extrados_radius_m, gamma_w_kn_m3=GAMMA_W):
    """Water pressure on the extrados of a circular lining (Chapter 7, fig:drained-tanked-lining). A tanked lining
    carries the full hydrostatic head, rising from crown to invert: p = gamma_w (h_w - r_e sin theta), with h_w the
    water table above the axis and r_e the extrados radius. A drained lining carries little or no water pressure
    only while its drains work; the book gives no design value, so no pressures are returned for it (only the
    full-head bound if the drains fail). Units: m, kN/m3, kPa. Use the recovered design water table."""
    hw, re_ = water_table_above_axis_m, extrados_radius_m
    heads = {"crown": hw - re_, "springline": hw, "invert": hw + re_}
    notes = ["design head: use the recovered water table, not the head measured during construction"]
    if lining == "drained":
        notes.append("drained lining: the drainage system will scale with calcite and needs access for flushing "
                     "over the design life; a blocked drain lets the head build up towards the full hydrostatic "
                     "value")
        return {"design_basis": "little or no water pressure while the drains work (not a design value)",
                "full_head_invert_kpa": gamma_w_kn_m3 * max(heads["invert"], 0.0), "notes": notes}
    if heads["invert"] <= 0:
        notes.append("the water table is below the invert: no water pressure on the lining")
    elif heads["crown"] < 0:
        notes.append("the water table is below the crown: no pressure above it")
    if heads["crown"] >= 0:
        notes.append("shallow sections need an uplift check against the recovered water table with the structure empty")
    out = {}
    for k, h in heads.items():
        h = max(h, 0.0)
        out[f"{k}_head_m"] = h
        out[f"{k}_kpa"] = gamma_w_kn_m3 * h
    out["notes"] = notes
    return out


@tool("groundwater_lugeon_conductivity", chapters=["7", "E"], book_ref="sec:permeability",
      summary="Convert a Lugeon value to hydraulic conductivity, 1 Lu ~ 1.3e-7 m/s (Appendix E)",
      params={"lugeon": {"type": "number", "minimum": 0, "description": "packer test result in Lugeon units (Lu)"}},
      returns={"k_w_m_s": "hydraulic conductivity (m/s)"})
def groundwater_lugeon_conductivity(lugeon):
    """Lugeon value of a packer test to hydraulic conductivity with the factor of Appendix E, 1 Lu ~ 1.3e-7 m/s.
    A packer test measures a few metres of rock around the borehole; measured permeability tends to rise with the
    scale of the test, so a single-borehole value can underestimate inflow in fractured rock."""
    return {"k_w_m_s": lugeon * LUGEON_M_S,
            "notes": ["borehole support volume: a pumping test integrates over the scale of the problem"]}


_CONTROL = [
    ("dewatering", "Permeable ground where drawdown is acceptable",
     "Lowers the water table, with the settlement and environmental effects of drawdown"),
    ("cut_off_walls", "Where drawdown is not acceptable", "Reduce inflow"),
    ("pre_excavation_grouting", "Where drawdown is not acceptable",
     "Reduces inflow; does not work where the flow regime has been misdiagnosed"),
    ("ground_freezing", "High heads and fine soils", "High cost"),
    ("compressed_air", "Soft ground; now used sparingly", "Decompression risk to the workforce"),
    ("pressurised_closed_face_machine", "Soft ground under water pressure",
     "Have largely taken over the role of compressed air"),
]


@tool("groundwater_control_table", chapters="7", book_ref="tab:groundwater-control",
      summary="Groundwater control measures of Table tab:groundwater-control that suit stated conditions",
      params={"drawdown_acceptable": {"type": "boolean",
                                      "description": "is lasting drawdown acceptable (environment, bores, settlement)?"},
              "permeable_ground": {"type": "boolean", "default": False, "description": "permeable ground"},
              "fine_soil": {"type": "boolean", "default": False, "description": "fine-grained soil (silts, clays)"},
              "high_head": {"type": "boolean", "default": False, "description": "high water head"},
              "soft_ground": {"type": "boolean", "default": False,
                              "description": "soft ground (soil), as against rock"},
              "under_water_pressure": {"type": "boolean", "default": False,
                                       "description": "the face is below the water table, under water pressure"}},
      returns={"suited": "measures whose conditions are met, with the table's remark",
               "not_suited": "the other measures, with the condition that is not met"})
def groundwater_control_table(drawdown_acceptable, permeable_ground=False, fine_soil=False, high_head=False,
                              soft_ground=False, under_water_pressure=False):
    """Screens the six measures of Table tab:groundwater-control (Chapter 7) against stated conditions: dewatering
    suits permeable ground where drawdown is acceptable; cut-off walls and pre-excavation grouting are used where it
    is not; ground freezing handles high heads and fine soils at high cost; compressed air working is for soft
    ground but now used sparingly; pressurised closed-face machines are for soft ground under water pressure.
    Returns the table rows; selection is Chapter 25's and the engineer's."""
    why = {
        "dewatering": None if (permeable_ground and drawdown_acceptable) else
        "needs permeable ground and acceptable drawdown",
        "cut_off_walls": None if not drawdown_acceptable else "used where drawdown is not acceptable",
        "pre_excavation_grouting": None if not drawdown_acceptable else "used where drawdown is not acceptable",
        "ground_freezing": None if (high_head and fine_soil) else "for high heads and fine soils",
        "compressed_air": None if soft_ground else "for soft ground",
        "pressurised_closed_face_machine": None if (soft_ground and under_water_pressure) else
        "for soft ground under water pressure",
    }
    suited = [{"measure": m, "where": w, "remark": r} for m, w, r in _CONTROL if why[m] is None]
    not_suited = [{"measure": m, "reason": why[m]} for m, _, _ in _CONTROL if why[m] is not None]
    notes = ["control measures are chosen against the hydrogeological model; selection in Chapter 25"]
    if why["compressed_air"] is None:
        notes.append("compressed air working is now used sparingly because of the decompression risk to the "
                     "workforce; pressurised closed-face machines have largely taken over its role")
    return {"suited": suited, "not_suited": not_suited, "notes": notes}
