"""Chapter 27: operation and asset management.

Discounting and whole-life cost comparison (fig:discounting), the clearance lost to relining
(fig:relining-clearance), the illustrative condition index with its inspection rhythm (fig:deterioration-inspection),
and the chapter's judgements: handover contents, inspection intervals and techniques, repair method by cause and restoration
counted with lost service. The calculations are reimplemented from the figure script f9.py (handover_record,
deterioration_inspection, relining_clearance, discounting); no geo_platform module implements them.
"""

from __future__ import annotations

import math

import numpy as np

from ..._lazy import lazy
from ..core import ToolError, tool

brentq = lazy("scipy.optimize", "brentq")

# ---------------------------------------------------------------------------
# Book constants
# ---------------------------------------------------------------------------

# sec:repair-strengthening: radial clearance consumed by relining (mm)
SPRAYED_RANGE_MM = (50.0, 150.0)
SEGMENTAL_RANGE_MM = (200.0, 400.0)

# sec:inspection-condition: default intervals (years)
GENERAL_DEFAULT_YEARS = (1.0, 2.0)
PRINCIPAL_DEFAULT_YEARS = 6.0

# fig:deterioration-inspection: the parameters of the figure's illustrative curve. The chapter prints no
# deterioration equation; these values are those of the plotted curve (figure script f9.py, plotted data
# figures/ch27/deterioration-inspection.csv), not values the text teaches.
MODEL = {
    "loss_at_reference": {"type": "number", "exclusiveMinimum": 0, "default": 0.6,
                          "description": "loss of condition index reached reference_years after a restoration "
                                         "(-); the illustrative curve plotted in fig:deterioration-inspection "
                                         "uses 0.6 (not a value the text prints)"},
    "reference_years": {"type": "number", "exclusiveMinimum": 0, "default": 40.0,
                        "description": "reference time of the loss law (years); the figure's illustrative curve "
                                       "uses 40 (not printed in the text)"},
    "exponent": {"type": "number", "exclusiveMinimum": 0, "default": 2.0,
                 "description": "exponent m of the loss law d = loss (tau/T)^m (-); the figure's illustrative "
                                "curve uses 2 (not printed in the text)"},
    "restoration_shortfall": {"type": "number", "minimum": 0, "maximum": 0.5, "default": 0.025,
                              "description": "condition index NOT recovered by each planned maintenance (-), "
                                             "cumulative; the figure's illustrative curve uses 0.025 (not printed "
                                             "in the text)"},
}
LEVEL = {"intervention_level": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1, "default": 0.5,
                                "description": "condition index at which intervention is due (-), on the 0 to 1 "
                                               "scale; the line labelled 'Intervention level' in "
                                               "fig:deterioration-inspection is at 0.5"}}


def _loss(tau, a, T, m):
    return a * (max(tau, 0.0) / T) ** m


# ---------------------------------------------------------------------------
# Discounting
# ---------------------------------------------------------------------------

RATE = {"rate_pct": {"type": "number", "exclusiveMinimum": -100, "maximum": 100,
                     "description": "discount rate r in PER CENT per year (4 for 4 per cent, not 0.04)"}}


def _rate_notes(rate_pct: float) -> list[str]:
    notes = []
    if 0 < rate_pct < 0.5:
        notes.append(f"rate {rate_pct:g} per cent is very low; if a fraction was meant (0.04 = 4 per cent), "
                     "multiply by 100")
    if rate_pct > 15:
        notes.append(f"rate {rate_pct:g} per cent is high for infrastructure; check the value")
    if rate_pct < 0:
        notes.append("negative discount rate: future costs weigh more than present ones")
    return notes


OPTION = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "description": "label of the option, e.g. 'repair' or 'relining'"},
        "one_off_costs": {"type": "array", "items": {"type": "number"}, "maxItems": 60, "default": [],
                          "description": "single costs, in one consistent currency unit"},
        "one_off_years": {"type": "array", "items": {"type": "number", "minimum": 0}, "maxItems": 60,
                          "default": [], "description": "year of each single cost, from now (years), same order"},
        "periodic_cost": {"type": "number", "description": "cost of a repeated intervention, same currency unit"},
        "periodic_interval_years": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "interval between repeated interventions (years)"},
        "periodic_first_year": {"type": "number", "minimum": 0, "default": 0,
                                "description": "year of the first repeated intervention; 0 = now"},
    },
}


def _flows(opt: dict, horizon: float) -> list[tuple[float, float]]:
    costs = list(opt.get("one_off_costs") or [])
    years = list(opt.get("one_off_years") or [])
    if len(costs) != len(years):
        raise ToolError(f"option {opt.get('name', '')!r}: {len(costs)} one-off costs but {len(years)} years; "
                        "give one year per cost")
    for y in years:
        if y > horizon:
            raise ToolError(f"option {opt.get('name', '')!r}: a cost at year {y:g} lies beyond the stated horizon "
                            f"of {horizon:g} years; extend the horizon or remove the cost")
    flows = list(zip(years, costs))
    pc, pi = opt.get("periodic_cost"), opt.get("periodic_interval_years")
    if (pc is None) != (pi is None):
        raise ToolError(f"option {opt.get('name', '')!r}: a repeated cost needs both periodic_cost and "
                        "periodic_interval_years")
    if pc is not None:
        # one convention for single and repeated costs: a cost at t <= horizon is counted, beyond it is not
        t = float(opt.get("periodic_first_year", 0) or 0)
        if t > horizon + 1e-9:
            raise ToolError(f"option {opt.get('name', '')!r}: the first repeated cost (year {t:g}) is not within "
                            f"the {horizon:g} year horizon")
        while t <= horizon + 1e-9:
            flows.append((t, pc))
            t += pi
    if not flows:
        raise ToolError(f"option {opt.get('name', '')!r} has no costs")
    return flows


def _pv(flows, r):
    return sum(c * (1.0 + r) ** (-t) for t, c in flows)


@tool("discount_factor", chapters="27", book_ref="fig:discounting",
      summary="Discount factor (1+r)^-t: the weight given today to a cost t years ahead",
      params={**RATE,
              "t_years": {"type": "number", "minimum": 0, "description": "time ahead of the cost (years)"},
              "cost": {"type": "number", "default": 1.0,
                       "description": "cost at year t, any currency unit (default 1 = one unit)"}},
      returns={"factor": "discount factor (1+r)^-t (-)", "present_value": "cost x factor (same unit as cost)"})
def discount_factor(rate_pct, t_years, cost=1.0):
    """Discount factor of Chapter 27 (fig:discounting): DF = (1 + r)^-t, r as a fraction per year, t in years.
    Multiplies a cost at year t to give its present value. The rate is an input the analyst declares with the
    result (sec:operational-whole-life); there is no default."""
    f = (1.0 + rate_pct / 100.0) ** (-t_years)
    return {"factor": f, "present_value": cost * f, "notes": _rate_notes(rate_pct)}


@tool("discount_present_value", chapters="27", book_ref="sec:operational-whole-life",
      summary="Present value of an intervention plan (single costs plus a repeated cost) over a stated horizon",
      params={**RATE,
              "horizon_years": {"type": "number", "exclusiveMinimum": 0,
                                "description": "horizon of the analysis (years), e.g. 100 for a century"},
              "option": {**OPTION, "description": "the plan: single costs at given years and/or a cost repeated "
                                                  "every interval from periodic_first_year while before the horizon"}},
      returns={"present_value": "discounted total (currency unit of the costs)",
               "undiscounted_total": "sum of costs without discounting", "n_costs": "number of cost events (-)",
               "event_years": "years of the cost events"})
def discount_present_value(rate_pct, horizon_years, option):
    """Whole-life present cost (Chapter 27): PV = sum C_i (1 + r)^-t_i over the horizon. One convention for both
    kinds of cost: a cost at or before the horizon (t <= horizon) is counted. A repeated cost falls at first_year,
    first_year + interval, ... up to the horizon (a repair every 15 years for a century from now: years 0, 15, ...,
    90). A single cost beyond the horizon is refused. Rate in per cent."""
    flows = _flows(option, horizon_years)
    r = rate_pct / 100.0
    return {"present_value": _pv(flows, r), "undiscounted_total": sum(c for _, c in flows), "n_costs": len(flows),
            "event_years": sorted(t for t, _ in flows)[:60], "notes": _rate_notes(rate_pct)}


@tool("discount_compare_options", chapters="27", book_ref="fig:discounting",
      summary="Rank two intervention options by present cost at a declared rate, and the rate at which the ranking flips",
      params={**RATE,
              "horizon_years": {"type": "number", "exclusiveMinimum": 0, "description": "horizon (years)"},
              "option_a": {**OPTION, "description": "first option (single and/or repeated costs)"},
              "option_b": {**OPTION, "description": "second option (single and/or repeated costs)"}},
      returns={"pv_a": "present cost of option A", "pv_b": "present cost of option B",
               "cheaper": "name of the option with the lower present cost; 'equal' on a tie",
               "crossover_rate_pct": "discount rate at which the two present costs are equal (per cent), "
                                     "searched over 0 to 20; null if none",
               "cheaper_below_crossover": "name of the cheaper option at rates below the crossover"})
def discount_compare_options(rate_pct, horizon_years, option_a, option_b):
    """Whole-life comparison of Chapter 27 (fig:discounting, right): both options are discounted at r over the same
    horizon. Because the ranking is sensitive to r, the rate at which it reverses is returned so that it can be
    declared with the result; low rates favour capital spent now (relining), high rates favour deferred, repeated
    spending (repair). Rate in per cent; costs in one consistent unit."""
    na, nb = option_a.get("name") or "a", option_b.get("name") or "b"
    if na == nb:
        nb = nb + "_b"
    fa, fb = _flows(option_a, horizon_years), _flows(option_b, horizon_years)
    r = rate_pct / 100.0
    pa, pb = _pv(fa, r), _pv(fb, r)
    diff = lambda x: _pv(fa, x) - _pv(fb, x)          # noqa: E731
    grid = np.linspace(0.0, 0.20, 2001)
    vals = [diff(x) for x in grid]
    cross, below = None, None
    for i in range(len(grid) - 1):
        if vals[i] == 0 or vals[i] * vals[i + 1] < 0:
            x = grid[i] if vals[i] == 0 else brentq(diff, grid[i], grid[i + 1])
            cross = x * 100.0
            below = na if diff(max(x - 0.005, 0.0)) < 0 else nb
            break
    notes = _rate_notes(rate_pct)
    if cross is None:
        notes.append("no reversal of the ranking between 0 and 20 per cent")
    else:
        notes.append(f"ranking reverses at r = {cross:.2f} per cent; declare the rate with the result")
    if abs(pa - pb) <= 0.02 * max(abs(pa), abs(pb)):
        notes.append("present costs within 2 per cent: the ranking is not robust")
    cheaper = "equal" if pa == pb else (na if pa < pb else nb)
    return {"pv_a": pa, "pv_b": pb, "cheaper": cheaper, "difference": pa - pb,
            "crossover_rate_pct": cross, "cheaper_below_crossover": below, "notes": notes}


# ---------------------------------------------------------------------------
# Relining
# ---------------------------------------------------------------------------

def _range_label(t_mm: float) -> str:
    if SPRAYED_RANGE_MM[0] <= t_mm <= SPRAYED_RANGE_MM[1]:
        return "sprayed"
    if SEGMENTAL_RANGE_MM[0] <= t_mm <= SEGMENTAL_RANGE_MM[1]:
        return "segmental"
    return "outside"


@tool("relining_clearance_loss", chapters="27", book_ref="fig:relining-clearance",
      summary="Share of internal area lost to a relining of thickness t in a bore of internal radius R",
      params={"internal_radius_m": {"type": "number", "exclusiveMinimum": 0,
                                    "description": "internal RADIUS R of the existing bore (m), not the diameter"},
              "thickness_mm": {"type": "number", "exclusiveMinimum": 0,
                               "description": "radial thickness t taken by the relining (mm), including any "
                                              "grouted annulus"}},
      returns={"area_lost_pct": "Delta A/A (%)", "new_internal_radius_m": "R - t (m)",
               "new_internal_diameter_m": "2(R - t) (m)", "diameter_lost_mm": "2t (mm)",
               "typical_range": "sprayed (50-150 mm), segmental (200-400 mm) or outside"})
def relining_clearance_loss(internal_radius_m, thickness_mm):
    """Clearance consumed by relining (Chapter 27, fig:relining-clearance): Delta A/A = 1 - (1 - t/R)^2 for a
    uniform layer of thickness t inside a circular bore of internal radius R. The text gives 50-150 mm for sprayed
    relining and 200-400 mm for a segmental or sleeve insert with its grouted annulus. Circular bore only."""
    t = thickness_mm / 1000.0
    if t >= internal_radius_m:
        raise ToolError(f"relining thickness {thickness_mm:g} mm is not less than the internal radius "
                        f"{internal_radius_m:g} m: the relining would close the bore")
    loss = 1.0 - (1.0 - t / internal_radius_m) ** 2
    notes = []
    lab = _range_label(thickness_mm)
    if lab == "outside":
        notes.append(f"{thickness_mm:g} mm lies outside the typical ranges of the text (sprayed 50-150 mm, "
                     "segmental or sleeve 200-400 mm)")
    if t > 0.25 * internal_radius_m:
        notes.append("relining takes more than a quarter of the radius: check the clearance envelope")
    return {"area_lost_pct": loss * 100.0, "new_internal_radius_m": internal_radius_m - t,
            "new_internal_diameter_m": 2 * (internal_radius_m - t), "diameter_lost_mm": 2 * thickness_mm,
            "typical_range": lab, "notes": notes}


@tool("relining_method_screen", chapters="27", book_ref="sec:repair-strengthening",
      summary="Which relining methods the available radial clearance admits (sprayed 50-150 mm, segmental 200-400 mm)",
      params={"available_clearance_mm": {"type": "number", "minimum": 0,
                                         "description": "radial clearance available between the existing lining "
                                                        "and the required clearance envelope (mm), per side, not "
                                                        "on the diameter"}},
      returns={"outcome": "sprayed_or_segmental, sprayed_only or none",
               "sprayed_fits": "true if at least the 50 mm minimum of sprayed relining fits",
               "sprayed_full_range_fits": "true if the 150 mm upper end fits",
               "segmental_fits": "true if at least the 200 mm minimum of a segmental or sleeve insert fits",
               "margin_sprayed_mm": "clearance minus 50 mm", "margin_segmental_mm": "clearance minus 200 mm"})
def relining_method_screen(available_clearance_mm):
    """Clearance screen of Chapter 27 (sec:repair-strengthening): in an operating tunnel the clearance envelope
    usually decides the relining method. Sprayed concrete relining consumes typically 50-150 mm of radius, a
    segmental or sleeve insert 200-400 mm with its grouted annulus. The screen reports which fit; the structural
    thickness needed is a separate check."""
    c = available_clearance_mm
    sp, sg = c >= SPRAYED_RANGE_MM[0], c >= SEGMENTAL_RANGE_MM[0]
    outcome = "sprayed_or_segmental" if sg else ("sprayed_only" if sp else "none")
    notes = []
    if outcome == "none":
        notes.append("no relining fits the clearance envelope; the structural deficiency needs another solution "
                     "(for upgrading legacy tunnels the text notes a lower service standard with compensating "
                     "measures, or a new tunnel)")
    elif outcome == "sprayed_only" and c < SPRAYED_RANGE_MM[1]:
        notes.append("only the thinner part of the sprayed range fits; confirm the structural thickness needed")
    return {"outcome": outcome, "sprayed_fits": sp, "sprayed_full_range_fits": c >= SPRAYED_RANGE_MM[1],
            "segmental_fits": sg, "margin_sprayed_mm": c - SPRAYED_RANGE_MM[0],
            "margin_segmental_mm": c - SEGMENTAL_RANGE_MM[0], "notes": notes}


# ---------------------------------------------------------------------------
# Condition and inspection
# ---------------------------------------------------------------------------

@tool("asset_condition_index", chapters="27", book_ref="fig:deterioration-inspection",
      summary="Illustrative condition index at time t under planned maintenance or with maintenance deferred",
      params={"t_years": {"type": "number", "minimum": 0, "description": "time in service (years)"},
              "regime": {"type": "string", "enum": ["planned", "deferred"],
                         "description": "planned maintenance at a fixed interval, or maintenance deferred"},
              "maintenance_interval_years": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                             "description": "interval of planned maintenance (years); needed for "
                                                            "'planned' (the book's figure uses 12)"},
              **MODEL, **LEVEL},
      returns={"condition_index": "C (-), 1 = as new", "restorations": "planned maintenances done by t (-)",
               "years_since_restoration": "time since the last restoration (years)",
               "below_intervention": "true if C is below the intervention level"})
def asset_condition_index(t_years, regime, maintenance_interval_years=None, loss_at_reference=0.6,
                          reference_years=40.0, exponent=2.0, restoration_shortfall=0.025, intervention_level=0.5):
    """Illustrative condition curve of fig:deterioration-inspection (Chapter 27). The chapter prints no
    deterioration equation; this reproduces the plotted curve (defaults 0.6, 40 years, m = 2, shortfall 0.025 are the
    figure's, not the text's). Loss since the last restoration d(tau) = loss (tau/T)^m. Deferred: C = 1 - d(t).
    Planned every P years: after n = floor(t/P) restorations C = 1 - n s - d(t - nP). Illustrative only: calibrate
    against the deterioration observed on the asset. C is defined on 0 to 1."""
    a, T, m, s = loss_at_reference, reference_years, exponent, restoration_shortfall
    if regime == "planned":
        if maintenance_interval_years is None:
            raise ToolError("planned maintenance needs maintenance_interval_years")
        P = maintenance_interval_years
        n = int(math.floor(t_years / P + 1e-12))
        tau = t_years - n * P
        c = 1.0 - n * s - _loss(tau, a, T, m)
    else:
        if maintenance_interval_years is not None:
            raise ToolError("a maintenance interval was given with regime 'deferred'; choose one regime")
        n, tau = 0, t_years
        c = 1.0 - _loss(tau, a, T, m)
    if c < 0:
        raise ToolError(f"the model gives C = {c:.2f} < 0 at {t_years:g} years: the condition index is defined on 0 "
                        "to 1 and the illustrative model is outside its range (the intervention level was crossed "
                        "long before)")
    notes = ["illustrative model; calibrate against the deterioration observed on the asset"]
    if c < intervention_level:
        notes.append(f"below the intervention level {intervention_level:g}")
    return {"condition_index": c, "restorations": n, "years_since_restoration": tau,
            "below_intervention": c < intervention_level, "notes": notes}


@tool("asset_time_to_intervention", chapters="27", book_ref="fig:deterioration-inspection",
      summary="When the condition index crosses the intervention level, and which inspection first sees it",
      params={"regime": {"type": "string", "enum": ["planned", "deferred"], "default": "deferred",
                         "description": "maintenance deferred, or planned at maintenance_interval_years"},
              "maintenance_interval_years": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                             "description": "interval of planned maintenance (years)"},
              "general_interval_years": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                         "description": "interval of general inspections (years)"},
              "principal_interval_years": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                           "description": "interval of principal inspections (years)"},
              **MODEL, **LEVEL},
      returns={"t_cross_years": "time at which C reaches the intervention level (years)",
               "first_general_after_years": "first general inspection at or after the crossing (years)",
               "first_principal_after_years": "first principal inspection at or after the crossing (years)",
               "principal_lag_years": "time from crossing to that principal inspection (years)"})
def asset_time_to_intervention(regime="deferred", maintenance_interval_years=None, general_interval_years=None,
                               principal_interval_years=None, loss_at_reference=0.6, reference_years=40.0,
                               exponent=2.0, restoration_shortfall=0.025, intervention_level=0.5):
    """Crossing of the intervention level on the illustrative curve of fig:deterioration-inspection (the chapter
    prints no deterioration equation; the defaults are the plotted curve's). Deferred: t* = T ((1 - L)/loss)^(1/m). Planned every P years: the first cycle n in which 1 - n s - d(P) falls below L, then
    t* = nP + T ((1 - n s - L)/loss)^(1/m). Inspections fall at whole multiples of their interval from handover; the
    lag to the first one after t* is the time the deterioration goes unseen."""
    a, T, m, s, L = loss_at_reference, reference_years, exponent, restoration_shortfall, intervention_level
    notes = ["illustrative model; calibrate against the deterioration observed on the asset"]
    if regime == "deferred":
        if maintenance_interval_years is not None:
            raise ToolError("a maintenance interval was given with regime 'deferred'; choose one regime")
        tc = T * ((1 - L) / a) ** (1 / m)
    else:
        if maintenance_interval_years is None:
            raise ToolError("planned maintenance needs maintenance_interval_years")
        P = maintenance_interval_years
        dP = _loss(P, a, T, m)
        n = 0
        while 1 - n * s - dP >= L:
            if s == 0 or n > 10000:
                raise ToolError("under this planned regime the condition never reaches the intervention level")
            n += 1
        rem = 1 - n * s - L
        if rem <= 0:
            tc = n * P
        else:
            tc = n * P + T * (rem / a) ** (1 / m)
        notes.append(f"crossing in maintenance cycle {n + 1}")
    out = {"t_cross_years": tc, "first_general_after_years": None, "first_principal_after_years": None,
           "general_lag_years": None, "principal_lag_years": None}
    if general_interval_years and principal_interval_years and principal_interval_years < general_interval_years:
        raise ToolError("principal inspections are the less frequent, detailed ones: their interval cannot be "
                        "shorter than the general inspection interval")
    for key, g in (("general", general_interval_years), ("principal", principal_interval_years)):
        if g:
            t1 = math.ceil(tc / g - 1e-9) * g
            out[f"first_{key}_after_years"] = t1
            out[f"{key}_lag_years"] = t1 - tc
    out["notes"] = notes
    return out


@tool("asset_inspection_schedule", chapters="27", book_ref="sec:inspection-condition",
      summary="Number and dates of general and principal inspections over a service period",
      params={"horizon_years": {"type": "number", "exclusiveMinimum": 0, "maximum": 200,
                                "description": "service period considered (years)"},
              "general_interval_years": {"type": "number", "exclusiveMinimum": 0,
                                         "description": "interval of general (visual) inspections (years)"},
              "principal_interval_years": {"type": "number", "exclusiveMinimum": 0,
                                           "description": "interval of principal (close-up, instrumented) "
                                                          "inspections (years)"}},
      returns={"n_general": "general inspection dates before the horizon (-)",
               "n_principal": "principal inspection dates before the horizon (-)",
               "n_general_only": "general dates not coinciding with a principal inspection (-)",
               "principal_years": "years of the principal inspections"})
def asset_inspection_schedule(horizon_years, general_interval_years, principal_interval_years):
    """Inspection rhythm of Chapter 27 (sec:inspection-condition, fig:deterioration-inspection): frequent general
    inspections (a common default every one to two years) and less frequent principal inspections (about every six).
    Inspections fall at whole multiples of the interval after handover and strictly before the horizon (one due at
    the horizon belongs to the next period), as in the figure. The defaults are a starting point only."""
    g, p, H = general_interval_years, principal_interval_years, horizon_years
    if p < g:
        raise ToolError("principal inspections are the less frequent, detailed ones: their interval cannot be "
                        "shorter than the general inspection interval")
    gen = [k * g for k in range(1, int(math.ceil(H / g)) + 1) if k * g < H - 1e-9]
    pri = [k * p for k in range(1, int(math.ceil(H / p)) + 1) if k * p < H - 1e-9]
    only = [t for t in gen if not any(abs(t - q) < 1e-9 for q in pri)]
    notes = []
    if not GENERAL_DEFAULT_YEARS[0] <= g <= GENERAL_DEFAULT_YEARS[1]:
        notes.append(f"general interval {g:g} years differs from the common starting point of one to two years")
    if abs(p - PRINCIPAL_DEFAULT_YEARS) > 1.0:
        notes.append(f"principal interval {p:g} years differs from the common starting point of about six")
    notes.append("intervals are set by consequence and observed deterioration rate, not by convention")
    return {"n_general": len(gen), "n_principal": len(pri), "n_general_only": len(only),
            "principal_years": pri[:60], "notes": notes}


@tool("asset_inspection_interval_rule", chapters="27", book_ref="sec:inspection-condition",
      summary="Direction the book's rule sets for an inspection interval: shorten, keep the default, or may lengthen",
      params={"consequence": {"type": "string", "enum": ["high", "normal", "low"],
                              "description": "consequence of failure of the asset"},
              "deterioration_rate": {"type": "string", "enum": ["high", "normal", "low", "unknown"],
                                     "description": "deterioration rate observed on the asset"},
              "stable_record": {"type": "boolean", "default": False,
                                "description": "a record of stable condition from past inspections exists"}},
      returns={"direction": "shorten, keep_default or may_lengthen (a stable record permits, not requires, it)",
               "general_default_years": "common starting interval of general inspections (range, years)",
               "principal_default_years": "common starting interval of principal inspections (years)"})
def asset_inspection_interval_rule(consequence, deterioration_rate, stable_record=False):
    """Interval rule of Chapter 27 (sec:inspection-condition): intervals are set by consequence and observed
    deterioration rate rather than by convention, shortened where either is high and lengthened only where a record
    of stable condition supports it. Defaults: general inspections every one to two years, principal about six."""
    if consequence == "high" or deterioration_rate == "high":
        d = "shorten"
        why = "consequence or observed deterioration rate is high"
    elif stable_record and deterioration_rate != "unknown":
        d = "may_lengthen"
        why = ("a record of stable condition permits, but does not require, a longer interval (it is the necessary "
               "condition for lengthening)")
    else:
        d = "keep_default"
        why = "no high consequence or rate, and no record of stable condition to justify lengthening"
    notes = [why]
    if stable_record and d == "shorten":
        notes.append("a stable record does not override a high consequence or rate")
    return {"direction": d, "general_default_years": list(GENERAL_DEFAULT_YEARS),
            "principal_default_years": PRINCIPAL_DEFAULT_YEARS, "notes": notes}


# ---------------------------------------------------------------------------
# Handover, repair and restoration (judgement)
# ---------------------------------------------------------------------------

_CORE = {
    "ground_model": "the ground model",
    "as_built_record": "the as-built record against the baseline",
    "residual_risks": "the residual risks with their intended management",
    "monitoring_baseline": "the monitoring baseline with its underlying data",
    "maintenance_assumptions": "the maintenance assumptions the durability design relies on",
    "named_custodian": "a named party responsible for keeping the record current",
}
_LONGEVITY = {
    "open_formats": "information in open, documented formats",
    "underlying_data": "the underlying data as well as the model",
    "context_record": "the context: units, coordinate system, parameter meanings, assumptions",
    "migration_plan": "deliberate migration at defined intervals, verified complete",
}
_OTHER = ["drawings", "operating_manual", "design_report", "photographs"]


@tool("asset_handover_check", chapters="27", book_ref="sec:transition-deterioration",
      summary="Check a handover package against the book's list (ground model, as-built, risks, baseline, "
              "maintenance assumptions, custodian) and the data-longevity measures",
      params={"items": {"type": "array", "maxItems": 20, "uniqueItems": True,
                        "items": {"type": "string", "enum": list(_CORE) + list(_LONGEVITY) + _OTHER},
                        "description": "what the package contains; drawings and the operating manual are accepted "
                                       "but are not among the required records"}},
      returns={"complete": "true if the five records and a named custodian are all present",
               "missing_records": "records missing, of the five (custodian not counted)",
               "n_missing_records": "number of the five records missing (-)",
               "custodian_named": "true if a named custodian is part of the package",
               "missing": "all required elements missing (records and custodian)",
               "n_missing": "number of the six required elements missing, records plus custodian (-)",
               "longevity_missing": "data-longevity measures missing (sec:data-longevity)"})
def asset_handover_check(items):
    """Handover package of Chapter 27 (sec:transition-deterioration, fig:handover-record): five records (the ground
    model, the as-built record against the baseline, the residual risks with their management, the monitoring
    baseline with its data, the maintenance assumptions of the durability design) passed as one package with a named
    custodian. The custodian is reported apart from the records, as in the figure. Drawings and an operating manual
    alone are the common omission. Also lists the data-longevity measures of sec:data-longevity."""
    have = set(items)
    miss = [k for k in _CORE if k not in have]
    rmiss = [k for k in miss if k != "named_custodian"]
    lmiss = [k for k in _LONGEVITY if k not in have]
    notes = [f"missing: {_CORE[k]}" for k in miss]
    if have and have <= set(_OTHER):
        notes.append("drawings and an operating manual only: the most common failure at handover")
    return {"complete": not miss, "missing_records": rmiss, "n_missing_records": len(rmiss),
            "custodian_named": "named_custodian" in have, "missing": miss, "n_missing": len(miss),
            "longevity_missing": lmiss, "notes": notes}


_REPAIR = {
    "leaking_cracks": ("injection_grouting",
                       "seal the cracks and restore the drainage that should carry the water; sealing alone "
                       "relocates the leak"),
    "voids_behind_lining": ("injection_grouting", "grout the voids; they change the load path"),
    "spalled_concrete": ("patch_repair", "reinstate the concrete and treat the cause of the spalling, usually water"),
    "clogged_drainage": ("drainage_rehabilitation", "restore the drainage system"),
    "widespread_chloride_corrosion": ("cathodic_protection",
                                      "arrests reinforcement corrosion where chloride contamination is widespread"),
    "deficient_capacity": ("strengthening_relining",
                           "sprayed concrete relining (50-150 mm) or a segmental or sleeve insert (200-400 mm); the "
                           "clearance envelope usually decides"),
}


@tool("asset_repair_method", chapters="27", book_ref="sec:repair-strengthening",
      summary="Repair or strengthening method the book pairs with a defect, addressing the cause (usually water)",
      params={"problem": {"type": "string", "enum": list(_REPAIR),
                          "description": "the defect or deficiency found by inspection or assessment"}},
      returns={"method": "injection_grouting, patch_repair, drainage_rehabilitation, cathodic_protection or "
                         "strengthening_relining",
               "also_required": "what must accompany it"})
def asset_repair_method(problem):
    """Repair and strengthening of Chapter 27 (sec:repair-strengthening): repair addresses the cause rather than the
    symptom, usually water. Injection grouting seals cracks and voids, patch repair reinstates spalled concrete,
    drainage rehabilitation restores a clogged system, cathodic protection arrests widespread chloride corrosion;
    deficient capacity calls for strengthening by relining."""
    m, also = _REPAIR[problem]
    return {"method": m, "also_required": also, "notes": ["address the cause, usually water, not the symptom"]}


@tool("asset_restoration_compare", chapters="27", book_ref="sec:repair-strengthening",
      summary="Compare two restoration options on repair cost plus the cost of lost service during closure",
      params={"repair_cost_a": {"type": "number", "minimum": 0, "description": "repair cost of option A (currency unit)"},
              "closure_months_a": {"type": "number", "minimum": 0,
                                   "description": "closure of option A in MONTHS (convert weeks or days first)"},
              "repair_cost_b": {"type": "number", "minimum": 0, "description": "repair cost of option B (same unit)"},
              "closure_months_b": {"type": "number", "minimum": 0, "description": "closure of option B in MONTHS"},
              "lost_service_per_month": {"type": "number", "minimum": 0,
                                         "description": "cost of lost service per month of closure (same currency "
                                                        "unit)"}},
      returns={"total_a": "repair cost + closure x lost service, option A", "total_b": "same for option B",
               "cheaper": "a or b on total cost; 'equal' on a tie", "cheaper_on_repair_cost": "a or b on repair cost alone; 'equal' on a tie"})
def asset_restoration_compare(repair_cost_a, closure_months_a, repair_cost_b, closure_months_b,
                              lost_service_per_month):
    """Restoration as a design decision (Chapter 27, sec:repair-strengthening): a cheaper repair needing more closure
    may be the more expensive option once lost service is counted. Total = repair cost + closure months x cost of
    lost service per month. Undiscounted (both within the same short period); time, constructability, risk and
    carbon are weighed alongside, not in this number."""
    ta = repair_cost_a + closure_months_a * lost_service_per_month
    tb = repair_cost_b + closure_months_b * lost_service_per_month
    notes = []
    ch = "equal" if ta == tb else ("a" if ta < tb else "b")
    cr = "equal" if repair_cost_a == repair_cost_b else ("a" if repair_cost_a < repair_cost_b else "b")
    if "equal" not in (ch, cr) and ch != cr:
        notes.append("the cheaper repair is the more expensive option once lost service is counted")
    if ch == "equal":
        notes.append("equal totals")
    return {"total_a": ta, "total_b": tb, "cheaper": ch, "cheaper_on_repair_cost": cr, "notes": notes}


_TECHNIQUE = {
    # sec:inspection-condition (lines on beyond-visual survey) and sec:assessment-in-service (investigation)
    "voids_behind_lining": (["ground_penetrating_radar", "thermography", "probe_drilling"],
                            "radar locates voids behind the lining; thermography also reveals voids; probe drilling "
                            "confirms contact with the ground in an assessment"),
    "lining_thickness": (["ground_penetrating_radar", "coring"],
                         "radar measures thickness along the tunnel; coring confirms it locally"),
    "delamination": (["impact_echo_or_ultrasonic"], "impact echo and ultrasonic methods detect delamination"),
    "moisture": (["thermography"], "thermography reveals moisture"),
    "cracking_and_spalling": (["automated_image_detection", "visual_survey"],
                              "automated detection from imagery classifies cracking and spalling consistently, "
                              "provided the classifier is validated at the unit of application and reports its "
                              "error by class"),
    "whole_tunnel_survey": (["mobile_laser_scanning_and_imaging"],
                            "surveys a whole tunnel at line speed in a single pass, easing the access constraint"),
    "material_properties": (["testing_recovered_samples"],
                            "material properties of an existing lining by testing recovered samples (cores)"),
}


@tool("asset_inspection_technique", chapters="27", book_ref="sec:inspection-condition",
      summary="Inspection or investigation technique the book pairs with what is to be found (voids, thickness, "
              "delamination, moisture, cracking)",
      params={"target": {"type": "string", "enum": list(_TECHNIQUE),
                         "description": "what the inspection must find or measure"}},
      returns={"primary": "first technique the book names for the target",
               "techniques": "all techniques the chapter names for it", "basis": "what the text says"})
def asset_inspection_technique(target):
    """Inspection techniques of Chapter 27 (sec:inspection-condition, sec:assessment-in-service): ground penetrating
    radar locates voids behind the lining and measures its thickness; impact echo and ultrasonic methods detect
    delamination; thermography reveals moisture and voids; imagery with automated defect detection classifies
    cracking and spalling; mobile laser scanning surveys a whole tunnel in one pass. In an assessment, thickness is
    established by radar and coring, properties by testing recovered samples, ground contact by radar and probing."""
    tech, basis = _TECHNIQUE[target]
    return {"primary": tech[0], "techniques": tech, "basis": basis,
            "notes": ["access is the binding constraint on any inspection (possessions, closures, dewatering)"]}
