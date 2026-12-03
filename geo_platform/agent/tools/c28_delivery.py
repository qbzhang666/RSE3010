"""Chapter 28: risk, contracts and project delivery.

A judgement chapter with a few calculations. The calculations translate a performance requirement into a design
quantity (Section sec:requirement-to-design: the settlement condition as a limit on volume loss, the inflow
condition as a limit on rock mass permeability), apply a testable geotechnical baseline (fig:baseline-mechanism),
read the P50 and P90 of a risk analysis as the estimate, the funded figure and the risk allowance
(fig:cost-distribution; the book prints no parametric form of the distribution, so none is used),
and aggregate third-party exposure by zone (fig:exposure-by-zone). The judgement tools return what the chapter's
tables state: where ground risk sits under each contract model (tab:contract-models), what each published
requirement constrains (tab:requirements-design), and whether a risk register entry can be owned.

The Gaussian trough is geo_platform.settlement (the same code as the figure script). The steady inflow equation is
Chapter 7's; Chapter 7 owns the inflow tool (inflow_goodman_steady). The tool here inverts the equation for the
permeability that meets a requirement, which is the Chapter 28 method.
"""

from __future__ import annotations

import math

from ... import settlement
from ..core import ToolError, tool

E_HALF = math.exp(-0.5)


# ---------------------------------------------------------------------------
# Requirement to design quantity: inflow and settlement
# ---------------------------------------------------------------------------


@tool("delivery_inflow_permeability_limit", chapters="28", book_ref="sec:requirement-to-design",
      summary="Rock mass permeability below which a drained tunnel meets an inflow requirement in L/s per km",
      params={"inflow_limit_l_s_per_km": {"type": "number", "exclusiveMinimum": 0,
                                          "description": "inflow requirement in L/s per kilometre of tunnel (the "
                                                         "published condition is 1 L/s in any kilometre); not L/min, "
                                                         "not m3/s"},
              "h_m": {"type": "number", "exclusiveMinimum": 0,
                      "description": "head of water above the tunnel AXIS (m), not the depth of the axis below the "
                                     "ground surface; a pore pressure p at the axis gives H = p / 9.81 kPa per m"},
              "r0_m": {"type": "number", "exclusiveMinimum": 0,
                       "description": "tunnel RADIUS r0 (m), not the diameter"},
              "k_w_m_s": {"type": "number", "exclusiveMinimum": 0, "default": None,
                          "description": "rock mass permeability (m/s) to check against the requirement; optional"}},
      returns={"q_over_k_m": "steady inflow per metre over permeability, 2 pi H / ln(2H/r0) (m)",
               "k_limit_m_s": "largest permeability that meets the requirement without a membrane (m/s)",
               "inflow_l_s_per_km": "steady inflow at k_w_m_s (L/s per km), if k_w_m_s is given",
               "complies": "true if the inflow at k_w_m_s meets the requirement, if k_w_m_s is given",
               "h_over_r0": "H/r0 (-)"})
def delivery_inflow_permeability_limit(inflow_limit_l_s_per_km, h_m, r0_m, k_w_m_s=None):
    """Translate an operational inflow requirement into a limit on rock mass permeability (Chapter 28): with the
    steady inflow of Chapter 7, q = 2 pi k_w H / ln(2H/r0), a drained tunnel meets q_lim without a membrane only
    where k_w < q_lim / (2 pi H / ln(2H/r0)). 1 L/s per km = 1e-6 m3/s per m. Above the limit the requirement
    decides for a tanked lining or systematic grouting. Requires the axis below the water table with H > r0."""
    if h_m <= r0_m:
        raise ToolError(f"H = {h_m:g} m is not greater than r0 = {r0_m:g} m: the water table is at or below the "
                        "crown, so the steady inflow equation (axis at depth H below a water table, H large compared "
                        "with r0) does not apply")
    q_over_k = 2 * math.pi * h_m / math.log(2 * h_m / r0_m)
    q_lim = inflow_limit_l_s_per_km * 1e-6                 # L/s per km -> m3/s per m
    notes = ["the requirement applies in any kilometre, not averaged over the drive: in fracture-controlled ground "
             "compare the worst kilometre, where inflow concentrates at discrete features",
             "above k_limit the requirement decides for a tanked lining or systematic grouting"]
    if h_m < 5 * r0_m:
        notes.append(f"H/r0 = {h_m / r0_m:.1f}: the inflow equation assumes H large compared with r0; approximate")
    out = {"q_over_k_m": q_over_k, "k_limit_m_s": q_lim / q_over_k, "h_over_r0": h_m / r0_m, "notes": notes}
    if k_w_m_s is not None:
        q = q_over_k * k_w_m_s * 1e6
        out.update(inflow_l_s_per_km=q, complies=q <= inflow_limit_l_s_per_km)
    return out


@tool("delivery_settlement_volume_loss_limit", chapters="28", book_ref="sec:requirement-to-design",
      summary="Settlement and distortion limits of a building as a limit on tunnel volume loss (Gaussian trough)",
      params={"settlement_limit_mm": {"type": "number", "exclusiveMinimum": 0,
                                      "description": "settlement limit of the building (mm)"},
              "diameter_m": {"type": "number", "exclusiveMinimum": 0,
                             "description": "excavated DIAMETER of the tunnel (m), not the radius"},
              "z0_m": {"type": "number", "exclusiveMinimum": 0,
                       "description": "depth from the surface to the tunnel AXIS (m); cover above the crown plus "
                                      "half the diameter, not the cover"},
              "k_trough": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1.5,
                           "description": "trough width parameter K, i = K z0 (-); about 0.5 in clay"},
              "distortion_limit_one_in": {"type": "number", "exclusiveMinimum": 1, "default": None,
                                          "description": "angular distortion limit as the N of '1 in N' (500 for "
                                                         "1 in 500); optional"},
              "vl_pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 20, "default": None,
                         "description": "a volume loss to check (per cent of the excavated area); optional"}},
      returns={"i_m": "trough width parameter i = K z0 (m)",
               "smax_per_pct_mm": "S_max for a volume loss of 1 per cent (mm)",
               "vl_limit_settlement_pct": "volume loss at which S_max reaches the settlement limit (%)",
               "vl_limit_distortion_pct": "volume loss at which the steepest slope reaches the distortion limit (%)",
               "vl_limit_pct": "governing volume loss limit (%)",
               "governs": "settlement or distortion",
               "slope_at_settlement_limit": "steepest trough slope S_max e^-1/2 / i when S_max is at the limit (-)",
               "slope_one_in_at_settlement_limit": "the same as '1 in N' (N)",
               "smax_mm": "S_max at vl_pct (mm), if given", "complies": "true if vl_pct is within the limit"})
def delivery_settlement_volume_loss_limit(settlement_limit_mm, diameter_m, z0_m, k_trough,
                                          distortion_limit_one_in=None, vl_pct=None):
    """Translate a building settlement condition into a limit on volume loss (Chapter 28): S_max = (V_L/100)
    (pi D^2/4) / (sqrt(2 pi) i) with V_L in per cent and i = K z0, so V_L <= S_lim / S_max(V_L = 1 %), in per cent.
    The steepest slope of the trough, S_max e^-1/2 / i,
    is compared with an angular distortion limit, and the smaller volume loss governs. Greenfield trough; the
    tensile strain criterion is checked by the damage assessment of Chapter 26, not here."""
    if z0_m <= diameter_m / 2:
        raise ToolError(f"axis depth z0 = {z0_m:g} m is not greater than the radius {diameter_m / 2:g} m: the tunnel "
                        "is not buried and the Gaussian trough does not apply")
    per = settlement.Bore(0.0, z0_m, diameter_m, 1.0, k_trough).smax_mm
    i = k_trough * z0_m
    vl_s = settlement_limit_mm / per
    slope = settlement_limit_mm / 1000.0 * E_HALF / i
    notes = ["greenfield Gaussian trough; the steepest slope stands in for the angular distortion of the building",
             "a requirement is a limit on the outcome: set the design target and trigger levels below it by the "
             "margin the prediction uncertainty requires"]
    cover = z0_m - diameter_m / 2
    if cover < diameter_m:
        notes.append(f"cover {cover:.1f} m is less than one diameter: the trough is approximate")
    if not 0.25 <= k_trough <= 0.7:
        notes.append(f"K = {k_trough:g} is outside the customary range 0.25 to 0.7 (Table tab:k_values, Ch 17)")
    out = {"i_m": i, "smax_per_pct_mm": per, "vl_limit_settlement_pct": vl_s, "slope_at_settlement_limit": slope,
           "slope_one_in_at_settlement_limit": 1.0 / slope}
    vl_lim, governs = vl_s, "settlement"
    if distortion_limit_one_in is not None:
        smax_d = i / (distortion_limit_one_in * E_HALF) * 1000.0      # mm at which the slope reaches 1/N
        vl_d = smax_d / per
        out["vl_limit_distortion_pct"] = vl_d
        if vl_d < vl_s:
            vl_lim, governs = vl_d, "distortion"
    else:
        notes.append("no distortion limit given: only the settlement limit is applied")
    out.update(vl_limit_pct=vl_lim, governs=governs)
    if vl_pct is not None:
        out.update(smax_mm=per * vl_pct, complies=vl_pct <= vl_lim)
    out["notes"] = notes
    return out


# ---------------------------------------------------------------------------
# Published requirements and contract models (tables)
# ---------------------------------------------------------------------------

_REQ = {
    "settlement_building": {
        "requirement": "settlement of a sensitive building <= 20 mm, angular distortion <= 1 in 500, tensile strain "
                       "<= 0.1 per cent (NSW conditions of approval)",
        "form": "numerical", "form_detail": "fixed in the approval (New South Wales)",
        "settlement_limit_mm": 20.0, "distortion_limit_one_in": 500.0,
        "tensile_strain_limit_pct": 0.1,
        "design_quantity": "volume loss, hence face pressure and annulus grouting",
        "method": "Gaussian trough (sec:gaussian-trough) and damage assessment (sec:damage-assessment)"},
    "settlement_owner_agreed": {
        "requirement": "settlement criteria agreed with each owner after a condition survey (Victorian environmental "
                       "performance requirement)",
        "form": "process", "form_detail": "the numerical criterion is set and justified in design, by the designer "
                                          "(Victoria)",
        "design_quantity": "the criterion itself, set and justified in design",
        "method": "damage assessment (sec:damage-assessment)"},
    "operational_inflow": {
        "requirement": "operational inflow <= 1 L/s in any kilometre, not averaged over the drive (NSW)",
        "form": "numerical", "form_detail": "fixed in the approval (New South Wales)", "inflow_limit_l_s_per_km": 1.0,
        "design_quantity": "drained or tanked lining; extent of grouting",
        "method": "steady inflow (sec:inflow-prediction) and drained against tanked (sec:drained-vs-tanked)"},
    "vibration_dose_value": {
        "requirement": "vibration dose value at a residence, BS 6472-1: 0.2 to 0.4 m/s^1.75 by day, 0.1 to 0.2 at "
                       "night (Victoria)",
        "form": "numerical", "form_detail": "target referenced to a standard",
        "vdv_day_low_m_s175": 0.2, "vdv_day_high_m_s175": 0.4, "vdv_night_low_m_s175": 0.1,
        "vdv_night_high_m_s175": 0.2, "design_quantity": "stand-off distance and machine operation",
        "method": "sec:vibration-environment"},
    "ground_borne_noise": {
        "requirement": "ground-borne noise L_Aeq,15min internal: 40 dB(A) evening, 35 dB(A) night (Victoria and NSW)",
        "form": "numerical", "form_detail": "target referenced to a standard", "noise_evening_db": 40.0, "noise_night_db": 35.0,
        "design_quantity": "night working; respite and mitigation", "method": "sec:vibration-environment"},
    "blast_vibration": {
        "requirement": "blast vibration, AS 2187.2: 5 mm/s for 95 per cent of blasts, 10 mm/s at most, sensitive site "
                       "(Victoria)",
        "form": "numerical", "form_detail": "target referenced to a standard", "ppv_95pct_mm_s": 5.0, "ppv_max_mm_s": 10.0,
        "design_quantity": "charge per delay at each distance", "method": "sec:vibration-environment"},
}


@tool("delivery_performance_requirement", chapters="28", book_ref="tab:requirements-design",
      summary="A published performance requirement, the design quantity it constrains and the method that checks it",
      params={"requirement": {"type": "string", "enum": list(_REQ),
                              "description": "which requirement of Table tab:requirements-design"}},
      returns={"requirement": "the requirement as published", "form": "numerical or process",
               "form_detail": "how the requirement is fixed (approval, design, standard)",
               "design_quantity": "the design quantity it constrains", "method": "the book's method",
               "*_mm, *_db, *_mm_s, *_m_s175, *_pct, *_one_in": "the published limits (unit in the key; _m_s175 is "
                                                                "m/s^1.75, _one_in is the N of 1 in N)"})
def delivery_performance_requirement(requirement):
    """Table tab:requirements-design (Chapter 28): a published performance requirement, whether it is numerical or
    a process, the design quantity it constrains and the section that evaluates it. The values belong to the
    instruments cited; a new project takes its own."""
    out = dict(_REQ[requirement])
    out["notes"] = ["a requirement is a limit on the outcome, not a design value: the design target and trigger "
                    "levels sit below it by the margin the prediction uncertainty requires",
                    "values from another project are evidence of what regulators accepted, not criteria that "
                    "transfer"]
    return out


_CONTRACTS = {
    "design_bid_build": ("client carries design risk and contractor carries construction risk",
                         "ground risk lands at the interface between the two"),
    "design_and_construct": ("more is transferred to the contractor",
                             "the contractor prices the uncertainty and, where it cannot be quantified, prices it "
                             "high or declines to bid"),
    "early_contractor_involvement": ("addressed earlier, with construction expertise brought into design",
                                     "influences the decisions that determine constructability"),
    "alliance": ("shared explicitly, with commercial interests aligned",
                 "requires a client organisation able to participate rather than only administer"),
}


@tool("contract_model_ground_risk", chapters="28", book_ref="tab:contract-models",
      summary="Where ground risk sits under a contract model, and its consequence or condition",
      params={"model": {"type": "string", "enum": list(_CONTRACTS),
                        "description": "contract model: design_bid_build, design_and_construct, "
                                       "early_contractor_involvement, alliance (alliance and other collaborative "
                                       "models)"}},
      returns={"model": "the contract model", "ground_risk_sits": "where ground risk sits",
               "consequence": "consequence or condition"})
def contract_model_ground_risk(model):
    """Table tab:contract-models (Chapter 28): where ground risk sits under each contract model and the consequence
    or condition. No model eliminates ground risk; each decides who is paid to carry it."""
    sits, cons = _CONTRACTS[model]
    return {"model": model, "ground_risk_sits": sits, "consequence": cons,
            "notes": ["no model eliminates ground risk; each decides who is paid to carry it",
                      "the failure mode common to all: transferring unquantifiable risk to a party without the "
                      "information to price it"]}


# ---------------------------------------------------------------------------
# Baseline, cost distribution, exposure and the register
# ---------------------------------------------------------------------------


@tool("contract_baseline_excess", chapters="28", book_ref="fig:baseline-mechanism",
      summary="Apply a testable geotechnical baseline: ground priced by the contractor and the changed condition",
      params={"baseline_m": {"type": "number", "minimum": 0,
                             "description": "baselined LENGTH of the ground class along the drive (m), e.g. 'not "
                                            "more than 200 m of Class V'; a percentage of the drive must be "
                                            "converted to metres"},
              "encountered_lengths_m": {"type": "array", "minItems": 1, "maxItems": 60,
                                        "items": {"type": "number", "minimum": 0},
                                        "description": "lengths of that class encountered, zone by zone in drive "
                                                       "order (m), not km"},
              "agreed_method_stated": {"type": "boolean",
                                       "description": "true if the baseline states the agreed method by which "
                                                      "encountered ground is classified; without it the statement "
                                                      "is not testable"},
              "chainages_km": {"type": "array", "maxItems": 60, "items": {"type": "number"}, "default": None,
                               "description": "chainage of each zone (km), same order; optional"}},
      returns={"total_encountered_m": "length of the class encountered (m)",
               "priced_by_contractor_m": "length allowed for in the price, up to the baseline (m)",
               "changed_condition_m": "length beyond the baseline, a changed condition (m)",
               "exceeded": "true if the baseline is exceeded",
               "exceeded_in_zone": "1-based zone in which the baseline is passed, or null",
               "exceeded_zone_chainage_km": "the chainage the caller supplied for that zone (km), if chainages are "
                                            "given; not the point where the cumulative length crosses the baseline"})
def contract_baseline_excess(baseline_m, encountered_lengths_m, agreed_method_stated, chainages_km=None):
    """A testable baseline applied (Chapter 28, fig:baseline-mechanism): the cumulative length of a ground class
    encountered is compared with the baselined length. Ground up to the baseline is priced by the contractor; the
    excess is a changed condition the client carries. Applies only to a baseline stated as a quantity with an
    agreed method of classification; 'occasional fault zones' is not a baseline."""
    if not agreed_method_stated:
        raise ToolError("the baseline states no agreed method of comparison, so it is not testable: the "
                        "changed-condition mechanism does not apply and the parties fall back on what a "
                        "reasonable contractor should have anticipated")
    if chainages_km is not None and len(chainages_km) != len(encountered_lengths_m):
        raise ToolError(f"{len(chainages_km)} chainages for {len(encountered_lengths_m)} zones")
    total, zone = 0.0, None
    for n, length in enumerate(encountered_lengths_m, 1):
        total += length
        if zone is None and total > baseline_m:
            zone = n
    out = {"total_encountered_m": total, "priced_by_contractor_m": min(total, baseline_m),
           "changed_condition_m": max(total - baseline_m, 0.0), "exceeded": total > baseline_m,
           "exceeded_in_zone": zone,
           "notes": ["the comparison is made by the agreed method stated in the baseline, not argued from first "
                     "principles"]}
    if chainages_km is not None:
        out["exceeded_zone_chainage_km"] = chainages_km[zone - 1] if zone else None
    return out


@tool("risk_cost_allowance", chapters="28", book_ref="fig:cost-distribution",
      summary="Estimate (P50), funded figure (P90) and risk allowance from the cost distribution of a risk analysis",
      params={"p50_cost": {"type": "number", "exclusiveMinimum": 0,
                           "description": "median outturn cost P50 from the risk analysis (any one currency unit)"},
              "p90_cost": {"type": "number", "exclusiveMinimum": 0,
                           "description": "P90 outturn cost from the same risk analysis (same unit); not the P50 "
                                          "plus a percentage uplift"}},
      returns={"estimate_cost": "the estimate, the P50 (currency)", "p90_cost": "P90 (currency)",
               "funded_cost": "the funded figure, the P90 (currency)",
               "risk_allowance_cost": "funded figure minus the estimate (currency)",
               "risk_allowance_pct": "risk allowance as a percentage of the estimate (%)"})
def risk_cost_allowance(p50_cost, p90_cost):
    """Read the cost distribution of a risk analysis as Chapter 28 does: the central value (P50) is the estimate,
    an upper percentile is the figure funded, and the difference is the risk allowance. The text of
    sec:contracts-cost-delivery says 'an upper percentile'; fig:cost-distribution uses the P90, which this tool takes.
    A project funding another upper percentile (e.g. P80) passes it as p90_cost and reads the note. Both percentiles
    come from the risk analysis built from the register; a percentage uplift on the P50 is not a substitute. The
    book gives no parametric form of the distribution, so no other percentile is computed here."""
    if p90_cost <= p50_cost:
        raise ToolError(f"P90 = {p90_cost:g} is not above P50 = {p50_cost:g}: a percentile cannot fall as the "
                        "probability rises, so the request is self-contradictory")
    notes = ["contingency is set from the risk analysis, not as a percentage: a percentage uplift is not derived "
             "from the risks it is meant to cover",
             "the book's text funds 'an upper percentile' and its figure uses the P90; if the project funds another "
             "upper percentile, the funded figure and allowance refer to that percentile"]
    return {"estimate_cost": p50_cost, "p90_cost": p90_cost, "funded_cost": p90_cost,
            "risk_allowance_cost": p90_cost - p50_cost,
            "risk_allowance_pct": (p90_cost - p50_cost) / p50_cost * 100.0, "notes": notes}


@tool("risk_exposure_by_zone", chapters="28", book_ref="fig:exposure-by-zone",
      summary="Third-party exposure aggregated by zone: share of buildings affected per zone against the corridor",
      params={"zones": {"type": "array", "minItems": 1, "maxItems": 60,
                        "items": {"type": "object", "additionalProperties": False, "required": ["name", "affected",
                                                                                                "assessed"],
                                  "properties": {"name": {"type": "string"},
                                                 "affected": {"type": "integer", "minimum": 0},
                                                 "assessed": {"type": "integer", "minimum": 1}}},
                        "description": "zones with the number of buildings predicted to exceed the criterion "
                                       "(affected) and the number assessed, as counts, not percentages"}},
      returns={"shares_pct": "list of {name, share_pct} per zone (%)", "worst_zone": "zone with the largest share",
               "worst_share_pct": "its share (%)",
               "corridor_share_pct": "summed affected over summed assessed (%); NOT a quantity the book defines: it "
                                     "is the corridor-wide average the book says a register entry cannot use, and "
                                     "zones may overlap and count a building twice",
               "zones_with_exposure": "number of zones with any building affected"})
def risk_exposure_by_zone(zones):
    """Aggregate predicted third-party exposure by zone (Chapter 28, fig:exposure-by-zone): the share of buildings
    in each zone predicted to exceed a criterion (e.g. settle more than 10 mm). Exposure concentrates at particular
    zones; a register entry needs that location, and a corridor-wide average hides it."""
    rows, aff, tot = [], 0, 0
    for z in zones:
        if z["affected"] > z["assessed"]:
            raise ToolError(f"zone {z['name']}: {z['affected']} buildings affected out of {z['assessed']} assessed")
        rows.append({"name": z["name"], "share_pct": z["affected"] / z["assessed"] * 100.0})
        aff += z["affected"]
        tot += z["assessed"]
    worst = max(rows, key=lambda r: r["share_pct"])
    corridor = aff / tot * 100.0
    return {"shares_pct": rows, "worst_zone": worst["name"], "worst_share_pct": worst["share_pct"],
            "corridor_share_pct": corridor,
            "zones_with_exposure": sum(1 for z in zones if z["affected"] > 0),
            "notes": ["enter each exposed zone in the register with its location, a responsible party and a "
                      "mitigation; the corridor-wide share provides none of them",
                      "zones counted within a radius of each zone centre (800 m in fig:exposure-by-zone) may "
                      "overlap, so the summed corridor share may count a building twice and is indicative only"]}


@tool("risk_register_entry_check", chapters="28", book_ref="sec:nature-ground-risk",
      summary="Check that a risk register entry has a location, a responsible party and a mitigation",
      params={"hazard": {"type": "string", "description": "the hazard"},
              "location": {"type": "string", "default": None,
                           "description": "where it applies (zone, chainage); a corridor-wide average is not a "
                                          "location"},
              "location_is_corridor_wide": {"type": "boolean",
                                            "description": "true if the stated location is a corridor-wide or "
                                                           "alignment-wide figure (e.g. an average share of buildings "
                                                           "along the whole alignment) rather than a zone or "
                                                           "chainage; the book: 'a corridor-wide average provides "
                                                           "none of them'. The caller judges this from the entry; "
                                                           "the tool does not read the wording"},
              "responsible_party": {"type": "string", "default": None, "description": "the owner of the risk"},
              "mitigation": {"type": "string", "default": None, "description": "the mitigation"}},
      returns={"complete": "true if the entry has a specific location, a responsible party and a mitigation",
               "missing": "list of what is missing",
               "location_specific": "true if a location is given and the caller did not flag it as corridor-wide"})
def risk_register_entry_check(hazard, location_is_corridor_wide, location=None, responsible_party=None,
                              mitigation=None):
    """Chapter 28 (sec:nature-ground-risk): a register entry can be owned only if it has a location, a responsible
    party and a mitigation; a corridor-wide average provides none of them. Whether the location is corridor-wide is
    the caller's flag, not read from the text. Returns what is missing. The chapter prints no likelihood x
    consequence matrix, so only completeness is checked."""
    missing = []
    loc = (location or "").strip()
    specific = bool(loc) and not location_is_corridor_wide
    if not loc:
        missing.append("location")
    elif not specific:
        missing.append("location (corridor-wide, not a location)")
    if not (responsible_party or "").strip():
        missing.append("responsible party")
    if not (mitigation or "").strip():
        missing.append("mitigation")
    return {"hazard": hazard, "complete": not missing, "missing": missing, "location_specific": specific,
            "notes": ["review the entry as the ground is revealed; a register never revisited records compliance "
                      "only"]}
