"""Chapter 3: sustainability, carbon and resilience.

The chapter's calculations exist only in the figure script (Underground Design and Construction Book/tools/figs/f1.py:
sus_carbon_elements, sus_carbon_boundary, sus_lining_carbon, sus_support_timing, sus_functionality), so they are
reimplemented here. The tools cover the carbon accounting logic of sec:carbon-formula, the declared module boundaries
of sec:carbon-modules, the product-stage carbon of a segmental lining against D_i/t (fig:sus-lining-carbon and
tab:sus-emission-factors), the support-timing lever of fig:sus-support-timing, and the resilience index R of
sec:resilience-assessment (fig:sus-functionality).
"""

from __future__ import annotations

import math

from ..core import ToolError, tool

_MODULES = ["A1-A3", "A4", "A5", "B", "C", "D"]
_DECLARED = ["A1", "A2", "A3", "A1-A3", "A4", "A5", "B", "C", "D"]
_UNITS = ["m3", "t", "kg", "m2", "m", "item"]

FACTOR = {
    "factor_kgco2e_m3": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "combined A1-A3 factor of the reinforced lining concrete, kgCO2e per m3 of "
                                        "lining (Table tab:sus-emission-factors: 811); give this OR the three components"},
    "concrete_factor_kgco2e_m3": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                  "description": "A1-A3 factor of the lining concrete, kgCO2e per m3 of concrete "
                                                 "(not per kg or per tonne)"},
    "rebar_content_kg_m3": {"type": "number", "minimum": 0, "default": None,
                            "description": "reinforcement content, kg of steel per m3 of concrete"},
    "steel_factor_kgco2e_kg": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "A1-A3 factor of the reinforcement, kgCO2e per kg of steel (not per "
                                              "tonne, not per m3 of steel)"},
}


def _combined(concrete, rebar, steel) -> tuple[float, list[str]]:
    if concrete < 30 or concrete > 1500:
        raise ToolError(f"concrete factor {concrete:g} kgCO2e/m3 is not a factor per m3 of concrete (expected "
                        "about 30 to 1500); a factor per kg must be multiplied by the density first")
    if steel > 20:
        raise ToolError(f"steel factor {steel:g} kgCO2e/kg is not a factor per kg of steel (expected about 0.3 to "
                        "5); a factor per tonne must be divided by 1000, one per m3 of steel by its density")
    notes = []
    if rebar > 300:
        notes.append(f"reinforcement content {rebar:g} kg/m3 is high for a segmental lining")
    if rebar == 0:
        notes.append("unreinforced: no steel term (fibres, if any, are not included)")
    return concrete + rebar * steel, notes


def _factor(factor, concrete, rebar, steel) -> tuple[float, list[str]]:
    comps = [concrete, rebar, steel]
    if factor is not None:
        if any(v is not None for v in comps):
            raise ToolError("give either the combined factor factor_kgco2e_m3 or its components, not both")
        if factor < 30 or factor > 2000:
            raise ToolError(f"combined factor {factor:g} kgCO2e/m3 is not a factor per m3 of lining")
        return factor, []
    if not all(v is not None for v in comps):
        raise ToolError("the lining needs a carbon factor: factor_kgco2e_m3, or concrete_factor_kgco2e_m3, "
                        "rebar_content_kg_m3 and steel_factor_kgco2e_kg together")
    return _combined(concrete, rebar, steel)


@tool("carbon_lining_factor", chapters="3", book_ref="tab:sus-emission-factors",
      summary="Combined A1-A3 carbon factor of reinforced lining concrete per m3: concrete + rebar content x steel factor",
      params={k: {kk: vv for kk, vv in FACTOR[k].items() if kk != "default"}
              for k in ("concrete_factor_kgco2e_m3", "rebar_content_kg_m3", "steel_factor_kgco2e_kg")},
      returns={"factor_kgco2e_m3": "combined factor (kgCO2e per m3 of reinforced lining)",
               "steel_term_kgco2e_m3": "reinforcement share of the factor (kgCO2e/m3)",
               "steel_share_pct": "reinforcement share of the combined factor (%)"})
def carbon_lining_factor(concrete_factor_kgco2e_m3, rebar_content_kg_m3, steel_factor_kgco2e_kg):
    """Product-stage (A1-A3) factor of a reinforced lining per m3 (Chapter 3, Table tab:sus-emission-factors): the
    concrete factor plus the reinforcement content times the steel factor. Units: concrete kgCO2e/m3, content kg/m3,
    steel kgCO2e per kg (divide a per-tonne factor by 1000; divide a per-m3-of-steel factor by the steel density).
    The factor is meaningful only with its provenance (grade, SCM content, steel route, grid)."""
    f, notes = _combined(concrete_factor_kgco2e_m3, rebar_content_kg_m3, steel_factor_kgco2e_kg)
    st = rebar_content_kg_m3 * steel_factor_kgco2e_kg
    return {"factor_kgco2e_m3": f, "steel_term_kgco2e_m3": st, "steel_share_pct": 100 * st / f, "notes": notes}


@tool("carbon_lining_per_metre", chapters="3", book_ref="fig:sus-lining-carbon",
      summary="Product-stage carbon per metre of a segmental lining: ring area x combined factor, from D_i and t or D_i/t",
      params={"di_m": {"type": "number", "exclusiveMinimum": 0,
                       "description": "INTERNAL DIAMETER D_i of the lining (m), not the radius and not the excavated diameter"},
              "t_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                      "description": "lining thickness t (m, not mm); give t_m OR di_over_t"},
              "di_over_t": {"type": "number", "exclusiveMinimum": 0, "default": None,
                            "description": "ratio of internal diameter to thickness D_i/t (-)"},
              **FACTOR},
      returns={"ring_area_m2": "lining cross-section area (m2)", "volume_m3": "lining volume per metre of tunnel (m3)",
               "outer_diameter_m": "extrados diameter D_i + 2t (m)", "di_over_t": "D_i/t (-)",
               "factor_kgco2e_m3": "combined factor used (kgCO2e/m3)",
               "gwp_kgco2e_per_m": "A1-A3 carbon of the lining per metre (kgCO2e/m)",
               "gwp_tco2e_per_m": "A1-A3 carbon of the lining per metre (tCO2e/m)"})
def carbon_lining_per_metre(di_m, t_m=None, di_over_t=None, factor_kgco2e_m3=None, concrete_factor_kgco2e_m3=None,
                            rebar_content_kg_m3=None, steel_factor_kgco2e_kg=None):
    """Product-stage (A1-A3) carbon of a segmental lining per metre of tunnel (Chapter 3, fig:sus-lining-carbon):
    ring area pi/4[(D_i + 2t)^2 - D_i^2] = pi t (D_i + t) times the combined factor per m3. D_i is the INTERNAL
    diameter. Give the thickness or D_i/t, and the combined factor or its components (concrete kgCO2e/m3, rebar kg/m3,
    steel kgCO2e/kg). Lining only: grout, backfill, transport (A4) and construction (A5) are not included."""
    if (t_m is None) == (di_over_t is None):
        raise ToolError("give exactly one of t_m and di_over_t")
    t = t_m if t_m is not None else di_m / di_over_t
    if t > di_m / 2:
        raise ToolError(f"thickness {t:g} m exceeds the internal radius {di_m / 2:g} m: not a tunnel lining "
                        "(is the thickness in mm, or a radius given as the diameter?)")
    f, notes = _factor(factor_kgco2e_m3, concrete_factor_kgco2e_m3, rebar_content_kg_m3, steel_factor_kgco2e_kg)
    area = math.pi * t * (di_m + t)
    r = di_m / t
    if r < 15 or r > 30:
        notes.append(f"D_i/t = {r:.1f} lies outside 15 to 30 (a typical range assumed here, not printed in the book; "
                     "fig:sus-lining-carbon plots 18 to 25): is D_i the internal diameter and t in metres?")
    g = area * f
    return {"ring_area_m2": area, "volume_m3": area * 1.0, "outer_diameter_m": di_m + 2 * t, "di_over_t": r,
            "factor_kgco2e_m3": f, "gwp_kgco2e_per_m": g, "gwp_tco2e_per_m": g / 1000, "notes": notes}


@tool("carbon_lining_compare", chapters="3", book_ref="fig:sus-lining-carbon",
      summary="Relative lining carbon of two designs from D_i and D_i/t (same factor): ratio and percentage increase",
      params={"di_a_m": {"type": "number", "exclusiveMinimum": 0, "description": "internal diameter of design A (m)"},
              "di_over_t_a": {"type": "number", "exclusiveMinimum": 2, "description": "D_i/t of design A (-)"},
              "di_over_t_b": {"type": "number", "exclusiveMinimum": 2, "description": "D_i/t of design B (-)"},
              "di_b_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "internal diameter of design B (m); default: the same as design A"}},
      returns={"ratio_b_over_a": "carbon of B divided by carbon of A (-)",
               "increase_pct": "how much more carbon B carries than A (%), negative if less"})
def carbon_lining_compare(di_a_m, di_over_t_a, di_over_t_b, di_b_m=None):
    """Ratio of the lining carbon of design B to design A at the same combined factor (Chapter 3,
    fig:sus-lining-carbon). With t = D_i/r the ring area is pi D_i^2 (1 + 1/r)/r, so carbon grows with the square of
    the diameter at fixed D_i/t, and a thicker lining (smaller D_i/t) costs more. Product stage (A1-A3) only."""
    db = di_a_m if di_b_m is None else di_b_m

    def area(d, r):
        return math.pi * d ** 2 * (1 + 1 / r) / r

    ratio = area(db, di_over_t_b) / area(di_a_m, di_over_t_a)
    return {"ratio_b_over_a": ratio, "increase_pct": 100 * (ratio - 1), "notes": []}


@tool("carbon_boundary_totals", chapters="3", book_ref="sec:carbon-modules",
      summary="Carbon per metre by declared boundary (A1-A3, A1-A4, A1-A5, whole life) from an element inventory",
      params={"elements": {"type": "array", "minItems": 1, "maxItems": 60,
                           "description": "inventory, one entry per element: name, EN 15978/17472 module and carbon "
                                          "in kgCO2e PER METRE of tunnel (not tonnes, not the whole drive)",
                           "items": {"type": "object", "additionalProperties": False,
                                     "required": ["name", "module", "kgco2e_per_m"],
                                     "properties": {"name": {"type": "string"},
                                                    "module": {"type": "string", "enum": _MODULES},
                                                    "kgco2e_per_m": {"type": "number"}}}}},
      returns={"a1_a3_tco2e_per_m": "product stage (tCO2e/m)", "a1_a4_tco2e_per_m": "with transport (tCO2e/m)",
               "a1_a5_tco2e_per_m": "with the construction process (tCO2e/m)",
               "a1_a5_kgco2e_per_m": "the A1-A5 total in kgCO2e/m (the unit of the inventory)",
               "whole_life_tco2e_per_m": "A1-A5 plus B and C, if given (tCO2e/m)",
               "module_d_tco2e_per_m": "benefits beyond the boundary, reported separately (tCO2e/m)",
               "a1_a3_below_a1_a5_pct": "how much lower the A1-A3 figure is than the A1-A5 figure (%)",
               "largest_element": "element with the largest A1-A5 term",
               "largest_share_pct": "its share of the A1-A5 total (%)"})
def carbon_boundary_totals(elements):
    """Totals of an element inventory under each declared boundary (Chapter 3, sec:carbon-modules): A1-A3 product,
    A4 transport, A5 construction process, B use, C end of life; module D lies beyond the system boundary and is
    reported separately, never netted off. Values in kgCO2e per metre of tunnel. A figure is comparable only with its
    boundary: the tool returns every boundary so the declared one can be quoted."""
    s = {m: 0.0 for m in _MODULES}
    for e in elements:
        if e["module"] != "D" and e["kgco2e_per_m"] < 0:
            raise ToolError(f"{e['name']}: a negative term belongs in module D (benefits beyond the boundary), "
                            f"not in {e['module']}")
        s[e["module"]] += e["kgco2e_per_m"]
    if not any(e["module"] == "A1-A3" for e in elements):
        raise ToolError("the inventory has no product-stage (A1-A3) term: no declared boundary can be formed "
                        "without the materials")
    a13, a14 = s["A1-A3"], s["A1-A3"] + s["A4"]
    a15 = a14 + s["A5"]
    has_bc = any(e["module"] in ("B", "C") for e in elements)
    a_el = [e for e in elements if e["module"] in ("A1-A3", "A4", "A5")]
    big = max(a_el, key=lambda e: e["kgco2e_per_m"])
    notes = []
    if not any(e["module"] == "A5" for e in elements):
        notes.append("no A5 term: the A1-A5 figure equals A1-A4")
    if s["D"]:
        notes.append("module D reported separately, not deducted")
    if 0 < a15 < 100:
        notes.append(f"A1-A5 total {a15 / 1000:.4g} tCO2e/m is below 0.1 tCO2e/m: are the element values in tonnes "
                     "rather than kgCO2e per metre? (the bored tunnel of Chapter 3 is 7.0 to 10.6 tCO2e/m)")
    return {"a1_a3_tco2e_per_m": a13 / 1000, "a1_a4_tco2e_per_m": a14 / 1000, "a1_a5_tco2e_per_m": a15 / 1000,
            "a1_a5_kgco2e_per_m": a15,
            "whole_life_tco2e_per_m": (a15 + s["B"] + s["C"]) / 1000 if has_bc else None,
            "module_d_tco2e_per_m": s["D"] / 1000,
            "a1_a3_below_a1_a5_pct": 100 * (a15 - a13) / a15 if a15 > 0 else None,
            "largest_element": big["name"], "largest_share_pct": 100 * big["kgco2e_per_m"] / a15 if a15 > 0 else None,
            "notes": notes}


@tool("carbon_gwp_stages", chapters="3", book_ref="sec:carbon-formula",
      summary="GWP_A = sum V_i (GWP_A1-A3 + GWP_A4) + sum E_j EF_j: product, transport and construction-energy carbon",
      params={"materials": {"type": "array", "maxItems": 60, "default": None,
                            "description": "material inventory: quantity V_i in the SAME unit as its factors "
                                           "(quantity_unit must equal factor_unit; any density conversion belongs "
                                           "in the factor)",
                            "items": {"type": "object", "additionalProperties": False,
                                      "required": ["name", "quantity", "quantity_unit", "a1a3_kgco2e_per_unit",
                                                   "factor_unit"],
                                      "properties": {"name": {"type": "string"},
                                                     "quantity": {"type": "number", "minimum": 0},
                                                     "quantity_unit": {"type": "string", "enum": _UNITS},
                                                     "a1a3_kgco2e_per_unit": {"type": "number", "minimum": 0},
                                                     "a4_kgco2e_per_unit": {"type": "number", "minimum": 0,
                                                                            "default": 0},
                                                     "factor_unit": {"type": "string", "enum": _UNITS}}}},
              "carriers": {"type": "array", "maxItems": 20, "default": None,
                           "description": "construction energy by carrier j: energy in kWh (diesel converted from "
                                          "litres at its net calorific value first) and emission factor in kgCO2e/kWh "
                                          "including upstream supply",
                           "items": {"type": "object", "additionalProperties": False,
                                     "required": ["name", "energy_kwh", "ef_kgco2e_per_kwh"],
                                     "properties": {"name": {"type": "string"},
                                                    "energy_kwh": {"type": "number", "minimum": 0},
                                                    "ef_kgco2e_per_kwh": {"type": "number", "minimum": 0}}}},
              "a5_other_kgco2e": {"type": "number", "minimum": 0, "default": 0.0,
                                  "description": "other construction-process carbon not drawn as machine energy, "
                                                 "e.g. spoil haulage (kgCO2e); an extension of the printed "
                                                 "GWP_A5 = sum E_j EF_j"}},
      returns={"gwp_a1a3_kgco2e": "product stage (kgCO2e)", "gwp_a4_kgco2e": "transport to site (kgCO2e)",
               "gwp_a5_kgco2e": "construction process (kgCO2e)", "gwp_a_kgco2e": "GWP_A = A1-A5 (kgCO2e)",
               "gwp_a_tco2e": "GWP_A (tCO2e)", "e_tbm_kwh": "total excavation energy E_TBM (kWh)"})
def carbon_gwp_stages(materials=None, carriers=None, a5_other_kgco2e=0.0):
    """Accounting logic of Chapter 3 (sec:carbon-formula): GWP_A = sum_i V_i (GWP_i,A1-A3 + GWP_i,A4) + GWP_A5, with
    GWP_A5 = sum_j E_j EF_j over energy carriers and E_TBM = sum_j E_j. V_i is in the unit in which its factors are
    declared (m3 of concrete, t of steel); a quantity in another unit is refused, so convert it (or the factor) first.
    Energy is taken in kWh (the book prints no calorific value for diesel). a5_other_kgco2e extends the printed
    GWP_A5 with non-energy A5 terms such as spoil haulage (as in fig:sus-carbon-elements). Accounting, not
    prediction: the result is as good as the quantities, factors and boundary declared."""
    materials = materials or []
    carriers = carriers or []
    if not materials and not carriers and not a5_other_kgco2e:
        raise ToolError("nothing to account: give materials, energy carriers or another A5 term")
    a13 = a4 = 0.0
    for m in materials:
        if m["quantity_unit"] != m["factor_unit"]:
            raise ToolError(f"{m['name']}: quantity in {m['quantity_unit']} but factor per {m['factor_unit']}; "
                            "state V_i in the factor's declared unit (a density conversion, if needed, needs the "
                            "density and is carried in the factor)")
        a13 += m["quantity"] * m["a1a3_kgco2e_per_unit"]
        a4 += m["quantity"] * m.get("a4_kgco2e_per_unit", 0.0)
    e = sum(c["energy_kwh"] for c in carriers)
    a5 = sum(c["energy_kwh"] * c["ef_kgco2e_per_kwh"] for c in carriers) + a5_other_kgco2e
    notes = []
    if not materials:
        notes.append("no materials: the result is the construction-process term only, not an A1-A5 figure")
    tot = a13 + a4 + a5
    return {"gwp_a1a3_kgco2e": a13, "gwp_a4_kgco2e": a4, "gwp_a5_kgco2e": a5, "gwp_a_kgco2e": tot,
            "gwp_a_tco2e": tot / 1000, "e_tbm_kwh": e, "notes": notes}


@tool("carbon_declaration_check", chapters="3", book_ref="sec:carbon-modules",
      summary="Whether two carbon figures declare the same boundary (necessary, not sufficient, for comparing them) "
              "and whether an assessment is auditable",
      params={"modules_a": {"type": "array", "items": {"type": "string", "enum": _DECLARED}, "maxItems": 12,
                            "description": "modules declared for figure A; empty if none were stated"},
              "modules_b": {"type": "array", "items": {"type": "string", "enum": _DECLARED}, "maxItems": 12,
                            "default": None, "description": "modules declared for figure B, to compare against A"},
              "quantities_source_stated": {"type": "boolean", "default": None,
                                           "description": "figure A states its quantities and their source"},
              "factors_source_stated": {"type": "boolean", "default": None,
                                        "description": "figure A states its carbon factors and their source"},
              "process_assumptions_stated": {"type": "boolean", "default": None,
                                             "description": "figure A states the process assumptions behind A5"}},
      returns={"same_boundary": "true if both figures declare the same modules (None without B): the boundary "
                                "condition for comparing them is met; necessary, not sufficient",
               "only_in_a": "modules in A but not in B", "only_in_b": "modules in B but not in A",
               "boundary_a": "modules of A, sorted", "auditable": "true if all four items are stated (None if not asked)",
               "missing": "items of the four-part declaration that are missing"})
def carbon_declaration_check(modules_a, modules_b=None, quantities_source_stated=None, factors_source_stated=None,
                             process_assumptions_stated=None):
    """Declaration checks of Chapter 3 (sec:carbon-modules): carbon figures are comparable only when their declared
    modules are the same (a necessary condition; the factors' provenance, sec:model-based-carbon, must also match
    before ranking), and an assessment can be audited only when it states four things together: quantities and
    source, factors and source, modules included, and the process assumptions behind the construction-stage term.
    Use it before comparing two published figures. It does not rank designs."""
    def expand(ms):
        out = set()
        for m in ms or []:
            out |= {"A1", "A2", "A3"} if m == "A1-A3" else {m}
        return out

    def key(m):
        return (m[0], int(m[1:]) if m[1:].isdigit() else 0)

    a = expand(modules_a)
    notes = []
    if "D" in a:
        notes.append("module D lies beyond the system boundary and is reported separately")
    out = {"boundary_a": sorted(a, key=key), "same_boundary": None, "only_in_a": [], "only_in_b": []}
    if modules_b is not None:
        b = expand(modules_b)
        same = bool(a) and a == b
        out.update(same_boundary=same, only_in_a=sorted(a - b, key=key), only_in_b=sorted(b - a, key=key))
        if not a or not b:
            notes.append("a figure without declared modules cannot be compared")
        elif same:
            notes.append("same boundary: necessary, not sufficient; the factors' provenance (grade, SCM content, "
                         "steel route, grid) must also match before the figures can be ranked")
        else:
            notes.append("different boundaries: the figures cannot be compared as they stand")
    items = {"quantities and their source": quantities_source_stated, "factors and their source": factors_source_stated,
             "modules included": bool(a), "process assumptions": process_assumptions_stated}
    asked = any(v is not None for v in (quantities_source_stated, factors_source_stated, process_assumptions_stated))
    missing = [k for k, v in items.items() if not v] if asked else ([] if a else ["modules included"])
    out.update(auditable=(not missing) if asked else None, missing=missing, notes=notes)
    return out


@tool("carbon_support_timing_branch", chapters=["3", "16"], book_ref="fig:sus-support-timing",
      summary="Branch of the required-pressure curve at a planned convergence: does delaying support lower demand?",
      params={"u_mm": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 60,
                       "description": "convergence before support at the curve points (mm), increasing"},
              "p_mpa": {"type": "array", "items": {"type": "number", "minimum": 0}, "minItems": 3, "maxItems": 60,
                        "description": "support pressure required at each point (MPa)"},
              "planned_u_mm": {"type": "number", "minimum": 0,
                               "description": "convergence allowed before the support is installed (mm)"}},
      returns={"branch": "falling, rising or minimum at the planned convergence",
               "delay_lowers_demand": "true on the falling branch: more delay, less lining and carbon",
               "critical_u_mm": "convergence at the minimum required pressure (mm)",
               "p_min_mpa": "minimum required pressure (MPa)", "p_planned_mpa": "pressure at the planned convergence (MPa)",
               "margin_to_critical_mm": "critical minus planned convergence (mm); negative past the minimum"})
def carbon_support_timing_branch(u_mm, p_mpa, planned_u_mm):
    """Support-timing lever of Chapter 3 (sec:carbon-hierarchy, fig:sus-support-timing). Allowing more convergence
    before support lowers the pressure the lining must carry, and so its thickness and carbon, only on the falling
    branch of the required-pressure curve; in squeezing or strain-softening ground the pressure rises again past a
    critical convergence. Give the curve for the ground in question (e.g. from Chapter 16) as points; no extrapolation."""
    if len(u_mm) != len(p_mpa):
        raise ToolError("u_mm and p_mpa must have the same number of points")
    if any(b <= a for a, b in zip(u_mm, u_mm[1:])):
        raise ToolError("u_mm must increase strictly along the curve")
    if planned_u_mm < u_mm[0] or planned_u_mm > u_mm[-1]:
        raise ToolError(f"planned convergence {planned_u_mm:g} mm lies outside the curve ({u_mm[0]:g} to "
                        f"{u_mm[-1]:g} mm); extend the curve, the branch cannot be extrapolated")
    i = min(range(len(p_mpa)), key=lambda k: p_mpa[k])
    uc, pmin = u_mm[i], p_mpa[i]
    j = max(k for k in range(len(u_mm) - 1) if u_mm[k] <= planned_u_mm) if planned_u_mm < u_mm[-1] else len(u_mm) - 2
    w = (planned_u_mm - u_mm[j]) / (u_mm[j + 1] - u_mm[j])
    pp = p_mpa[j] + w * (p_mpa[j + 1] - p_mpa[j])
    notes = []
    if i == len(u_mm) - 1:
        notes.append("no minimum within the curve: no loosening shown; the falling branch may continue beyond it")
    if planned_u_mm < uc:
        branch = "falling"
    elif planned_u_mm > uc:
        branch = "rising"
    else:
        branch = "minimum"
    if branch == "rising":
        notes.append("past the critical convergence: delay raises the demand on the support")
    return {"branch": branch, "delay_lowers_demand": branch == "falling", "critical_u_mm": uc, "p_min_mpa": pmin,
            "p_planned_mpa": pp, "margin_to_critical_mm": uc - planned_u_mm, "notes": notes}


# ---------------------------------------------------------------------------
# Resilience
# ---------------------------------------------------------------------------

def _area(T, res, delay, dur, fin):
    """Service-days delivered from the event (t = 0) to T for a piecewise-linear functionality curve."""
    a = res * min(T, delay)
    if T > delay:
        if dur > 0:
            t2 = min(T, delay + dur) - delay
            a += res * t2 + (fin - res) * t2 ** 2 / (2 * dur)
        if T > delay + dur:
            a += fin * (T - delay - dur)
    return a


def _check(res, fin, label=""):
    if fin < res:
        raise ToolError(f"{label}final functionality {fin:g} below the residual {res:g}: that is further loss, not "
                        "a restoration")


OPTION = {
    "residual": {"type": "number", "minimum": 0, "maximum": 1,
                 "description": "residual functionality just after the event, as a FRACTION of full service (0.35, "
                                "not 35)"},
    "delay_d": {"type": "number", "minimum": 0, "description": "delay from the event to the start of restoration (days)"},
    "duration_d": {"type": "number", "minimum": 0, "description": "duration of the restoration (days), linear recovery"},
    "final": {"type": "number", "minimum": 0, "maximum": 1, "default": 1.0,
              "description": "functionality after restoration as a fraction; 1 = full service"},
}


@tool("resilience_index", chapters="3", book_ref="sec:resilience-assessment",
      summary="Resilience index R over a recovery window: area under the functionality curve over full service",
      params={**OPTION,
              "window_d": {"type": "number", "exclusiveMinimum": 0,
                           "description": "recovery window T from the event (days); R depends on it"}},
      returns={"r_index": "resilience index R over the window (-), 0 to 1",
               "service_days_d": "area under the functionality curve over the window (days of full service)",
               "lost_service_days_d": "service lost over the window (days of full service)",
               "functionality_loss": "loss immediately after the event, 1 - residual (-)",
               "recovery_end_d": "time at which restoration ends (days)"})
def resilience_index(residual, delay_d, duration_d, window_d, final=1.0):
    """Resilience index of Chapter 3 (sec:resilience-assessment, fig:sus-functionality): the area under the
    functionality curve over the recovery window divided by the area full service would have delivered over the same
    window, from 0 to 1. The curve drops to the residual at the event, stays there for the delay, recovers linearly
    over the duration to the final level and stays there. Times in days; functionality as fractions. Quote R with T."""
    _check(residual, final)
    a = _area(window_d, residual, delay_d, duration_d, final)
    end = delay_d + duration_d
    notes = [f"R is for a window of {window_d:g} d; another window gives another R"]
    if window_d < end:
        notes.append("the window ends before the restoration is complete")
    if final < 1:
        notes.append(f"partial restoration to {final:g}: R tends to {final:g} for long windows")
    return {"r_index": a / window_d, "service_days_d": a, "lost_service_days_d": window_d - a,
            "functionality_loss": 1 - residual, "recovery_end_d": end, "notes": notes}


@tool("resilience_compare_options", chapters="3", book_ref="fig:sus-functionality",
      summary="Two restoration options: R of each over a window and the window beyond which the leader changes",
      params={"a_residual": OPTION["residual"], "a_delay_d": OPTION["delay_d"], "a_duration_d": OPTION["duration_d"],
              "a_final": {**OPTION["final"], "default": 1.0},
              "b_residual": OPTION["residual"], "b_delay_d": OPTION["delay_d"], "b_duration_d": OPTION["duration_d"],
              "b_final": {**OPTION["final"], "default": 1.0},
              "window_d": {"type": "number", "exclusiveMinimum": 0, "default": None,
                           "description": "recovery window T (days) at which to compare R; optional"}},
      returns={"r_a": "R of option A over the window (-)", "r_b": "R of option B over the window (-)",
               "higher": "a, b or equal: the option with the higher R over the window",
               "crossover_window_d": "window beyond which the option that led first is overtaken (days); None if never",
               "leader_short_windows": "a or b: the option with the higher R over short windows"})
def resilience_compare_options(a_residual, a_delay_d, a_duration_d, b_residual, b_delay_d, b_duration_d,
                               a_final=1.0, b_final=1.0, window_d=None):
    """Compares two restorations with the resilience index of Chapter 3 (fig:sus-functionality). A fast partial
    repair scores higher over short windows; a slower full restoration may overtake it over long ones. Returns R of
    both over the given window and the crossover window, found exactly from the piecewise-linear curves. Each option:
    residual fraction, delay (d), linear restoration duration (d), final fraction (1 = full)."""
    _check(a_residual, a_final, "option A: ")
    _check(b_residual, b_final, "option B: ")
    A = (a_residual, a_delay_d, a_duration_d, a_final)
    B = (b_residual, b_delay_d, b_duration_d, b_final)

    def diff(T):
        return _area(T, *B) - _area(T, *A)

    end = max(a_delay_d + a_duration_d, b_delay_d + b_duration_d, 1.0)
    n = 4000
    grid = [end * k / n for k in range(1, n + 1)]
    eps = 1e-9 * end
    first = None
    cross = None
    prev_t = None
    for t in grid:
        d = diff(t)
        if abs(d) <= eps:
            continue
        s = 1 if d > 0 else -1
        if first is None:
            first, prev_t = s, t
            continue
        if s != first:
            lo, hi = prev_t, t
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if (diff(mid) > 0) == (first > 0):
                    lo = mid
                else:
                    hi = mid
            cross = 0.5 * (lo + hi)
            break
        prev_t = t
    if first is not None and cross is None:
        slope = b_final - a_final
        dE = diff(end)
        if slope != 0 and (slope > 0) != (first > 0):
            cross = end - dE / slope
    notes = []
    leader = None if first is None else ("b" if first > 0 else "a")
    if leader is None:
        notes.append("the two options deliver the same service at every window")
    out = {"leader_short_windows": leader, "crossover_window_d": cross, "notes": notes}
    if window_d is not None:
        ra = _area(window_d, *A) / window_d
        rb = _area(window_d, *B) / window_d
        out.update(r_a=ra, r_b=rb, higher="equal" if abs(ra - rb) < 1e-12 else ("a" if ra > rb else "b"))
        notes.append(f"R compared over a window of {window_d:g} d")
    return out
