"""Chapter 3 tools of the book agent (sustainability, carbon and resilience) against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees. Where the
book prints no number, the value is derived by hand from an equation the book prints, and the comment says so.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

# Ch 3, Table tab:sus-emission-factors (C50 598 kgCO2e/m3, 135 kg/m3 rebar, 1.58 kgCO2e/kg, combined 811)
COMP = dict(concrete_factor_kgco2e_m3=598, rebar_content_kg_m3=135, steel_factor_kgco2e_kg=1.58)

# Ch 3, fig:sus-carbon-elements: the element inventory plotted in the figure (figures/ch03/sus-carbon-elements.csv),
# whose boundary totals the book prints in fig:sus-carbon-boundary and tab:sus-emission-factors
ELEMENTS = [("Lining concrete", "A1-A3", 3568.0), ("Lining steel", "A1-A3", 1336.0),
            ("Invert backfill", "A1-A3", 1127.0), ("Annulus grout", "A1-A3", 841.8),
            ("Track and deck", "A1-A3", 78.4), ("Fit-out", "A1-A3", 3.4),
            ("Material delivery", "A4", 173.8), ("TBM electricity", "A5", 2510.0), ("Spoil removal", "A5", 962.2)]
INV = [{"name": n, "module": m, "kgco2e_per_m": v} for n, m, v in ELEMENTS]

# Ch 3, fig:sus-functionality: 35 % residual service; partial repair to 85 %, full restoration to 100 %; delays and
# durations of the two restorations as plotted (figures/ch03/sus-functionality.csv, f1.py sus_functionality)
PARTIAL = dict(a_residual=0.35, a_delay_d=10, a_duration_d=30, a_final=0.85)
FULL = dict(b_residual=0.35, b_delay_d=45, b_duration_d=120, b_final=1.0)


def test_combined_lining_factor():
    # Ch 3, Table tab:sus-emission-factors: reinforced lining, combined 811 kgCO2e/m3 = 598 + 135 x 1.58
    r = core.call("carbon_lining_factor", COMP)
    assert r["factor_kgco2e_m3"] == pytest.approx(811, abs=0.5)


def test_lining_per_metre():
    # Ch 3, fig:sus-lining-carbon caption: carbon = ring area x 811 kgCO2e/m3; the circle is D_i = 6.3 m, t = 300 mm
    # (tab:sus-emission-factors). Derived by hand from the caption's equation: pi x 0.3 x 6.6 = 6.220 m2,
    # x 811 = 5045 kgCO2e/m = 5.04 tCO2e/m
    r = core.call("carbon_lining_per_metre", {"di_m": 6.3, "t_m": 0.3, "factor_kgco2e_m3": 811})
    assert r["ring_area_m2"] == pytest.approx(6.220, abs=0.001)
    assert r["gwp_tco2e_per_m"] == pytest.approx(5.04, abs=0.01)
    assert r["di_over_t"] == pytest.approx(21.0)
    # the same from the components of Table tab:sus-emission-factors and from D_i/t
    r2 = core.call("carbon_lining_per_metre", {"di_m": 6.3, "di_over_t": 21, **COMP})
    assert r2["gwp_tco2e_per_m"] == pytest.approx(5.04, abs=0.01)


def test_lining_thickness_and_diameter_effect():
    # Ch 3, fig:sus-lining-carbon caption: "D_i/t = 18 costs 40 % more than 25". The ring-area equation of the same
    # caption gives (19/18^2)/(26/25^2) - 1 = 41.0 % (printed 40 %, rounded; reported as a book issue for line 236); test the equation
    r = core.call("carbon_lining_compare", {"di_a_m": 6.3, "di_over_t_a": 25, "di_over_t_b": 18})
    assert r["increase_pct"] == pytest.approx(40.97, abs=0.05)
    assert r["increase_pct"] == pytest.approx(40, abs=1.5)
    # caption: "carbon grows with the square of diameter" (fixed D_i/t): doubling D_i gives 4x
    r = core.call("carbon_lining_compare", {"di_a_m": 6, "di_b_m": 12, "di_over_t_a": 20, "di_over_t_b": 20})
    assert r["ratio_b_over_a"] == pytest.approx(4.0)


def test_boundary_totals():
    # Ch 3, fig:sus-carbon-boundary caption and tab:sus-emission-factors: 7.0 (A1-A3), 7.1 (A1-A4), 10.6 (A1-A5)
    # tCO2e/m; "the A1-A3 figure is a third lower than the A1-A5 figure"; sec:embodied-carbon / caption of
    # fig:sus-carbon-elements: lining concrete is the largest term
    r = core.call("carbon_boundary_totals", {"elements": INV})
    assert r["a1_a3_tco2e_per_m"] == pytest.approx(7.0, abs=0.05)
    assert r["a1_a4_tco2e_per_m"] == pytest.approx(7.1, abs=0.05)
    assert r["a1_a5_tco2e_per_m"] == pytest.approx(10.6, abs=0.05)
    assert r["a1_a3_below_a1_a5_pct"] == pytest.approx(100 / 3, abs=1.5)
    assert r["largest_element"] == "Lining concrete"
    assert r["whole_life_tco2e_per_m"] is None


def test_gwp_stages_reproduces_combined_factor():
    # Ch 3, sec:carbon-formula applied to 1 m3 of lining: V_i in the factors' units (1 m3 of C50 at 598 kgCO2e/m3,
    # 0.135 t of steel at 1580 kgCO2e/t) gives the combined 811 kgCO2e/m3 of Table tab:sus-emission-factors
    mats = [{"name": "C50", "quantity": 1, "quantity_unit": "m3", "a1a3_kgco2e_per_unit": 598, "factor_unit": "m3"},
            {"name": "rebar", "quantity": 0.135, "quantity_unit": "t", "a1a3_kgco2e_per_unit": 1580,
             "factor_unit": "t"}]
    r = core.call("carbon_gwp_stages", {"materials": mats})
    assert r["gwp_a1a3_kgco2e"] == pytest.approx(811, abs=0.5)


def test_gwp_stages_per_kg_factor_with_density():
    # Ch 3, sec:carbon-formula: V_i in the unit of its factor, the density conversion carried outside the factor's
    # unit. Derived by hand from that equation (the book prints no concrete density): 6.22 m3 (ring area of the
    # fig:sus-lining-carbon circle) x 2400 kg/m3 = 14928 kg at 0.25 kgCO2e/kg = 3732 kgCO2e
    mats = [{"name": "C50", "quantity": 6.22 * 2400, "quantity_unit": "kg", "a1a3_kgco2e_per_unit": 0.25,
             "factor_unit": "kg"}]
    r = core.call("carbon_gwp_stages", {"materials": mats})
    assert r["gwp_a1a3_kgco2e"] == pytest.approx(3732, abs=0.5)


def test_unit_slip_notes():
    # Ch 3, tab:sus-emission-factors: the tunnel is 7.0 to 10.6 tCO2e/m; an inventory entered in tonnes is flagged
    inv_t = [{**e, "kgco2e_per_m": e["kgco2e_per_m"] / 1000} for e in INV]
    r = core.call("carbon_boundary_totals", {"elements": inv_t})
    assert any("tonnes" in n for n in r["notes"])
    assert not any("tonnes" in n for n in core.call("carbon_boundary_totals", {"elements": INV})["notes"])
    # a radius given as D_i (3.15 m for the 6.3 m tunnel, t = 0.3 m) gives D_i/t = 10.5 and is flagged
    r = core.call("carbon_lining_per_metre", {"di_m": 3.15, "t_m": 0.3, "factor_kgco2e_m3": 811})
    assert any("D_i/t = 10.5" in n for n in r["notes"])
    r = core.call("carbon_lining_per_metre", {"di_m": 6.3, "t_m": 0.3, "factor_kgco2e_m3": 811})
    assert not any("D_i/t" in n for n in r["notes"])


def test_gwp_stages_energy_term():
    # Derived by hand from the equations of sec:carbon-formula: GWP_A5 = sum E_j EF_j, E_TBM = sum E_j;
    # 10 m3 at (500 + 20) kgCO2e/m3, 4000 kWh at 0.6 and 1000 kWh at 0.27 kgCO2e/kWh
    mats = [{"name": "concrete", "quantity": 10, "quantity_unit": "m3", "a1a3_kgco2e_per_unit": 500,
             "a4_kgco2e_per_unit": 20, "factor_unit": "m3"}]
    car = [{"name": "grid", "energy_kwh": 4000, "ef_kgco2e_per_kwh": 0.6},
           {"name": "diesel", "energy_kwh": 1000, "ef_kgco2e_per_kwh": 0.27}]
    r = core.call("carbon_gwp_stages", {"materials": mats, "carriers": car})
    assert r["gwp_a4_kgco2e"] == pytest.approx(200)
    assert r["gwp_a5_kgco2e"] == pytest.approx(2670)
    assert r["e_tbm_kwh"] == pytest.approx(5000)
    assert r["gwp_a_kgco2e"] == pytest.approx(5000 + 200 + 2670)


def test_declaration_check():
    # Ch 3, fig:sus-carbon-boundary: 7.0 (A1-A3) and 10.6 (A1-A5) for an identical design are not comparable;
    # sec:carbon-modules: an assessment must state four things together to be auditable
    r = core.call("carbon_declaration_check", {"modules_a": ["A1-A3"], "modules_b": ["A1-A3", "A4", "A5"]})
    assert r["same_boundary"] is False and r["only_in_b"] == ["A4", "A5"]
    r = core.call("carbon_declaration_check", {"modules_a": ["A1", "A2", "A3", "A4", "A5"],
                                               "modules_b": ["A1-A3", "A4", "A5"]})
    assert r["same_boundary"] is True
    # sec:model-based-carbon: a matching boundary is necessary, not sufficient (factor provenance must match too)
    assert any("not sufficient" in n for n in r["notes"])
    r = core.call("carbon_declaration_check", {"modules_a": ["A1-A3", "A4", "A5"], "quantities_source_stated": True,
                                               "factors_source_stated": True, "process_assumptions_stated": False})
    assert r["auditable"] is False and r["missing"] == ["process assumptions"]
    r = core.call("carbon_declaration_check", {"modules_a": [], "modules_b": ["A1-A3"]})
    assert r["same_boundary"] is False


def test_support_timing_branch():
    # Ch 3, sec:carbon-hierarchy and fig:sus-support-timing caption: the required pressure falls, reaches a minimum at
    # a critical convergence and rises beyond it; delay saves lining only on the falling branch. Curve values are
    # hand-made (the figure is a schematic and prints no numbers)
    u, p = [0, 20, 40, 60, 80, 100], [2.0, 1.2, 0.8, 0.7, 0.9, 1.4]
    r = core.call("carbon_support_timing_branch", {"u_mm": u, "p_mpa": p, "planned_u_mm": 30})
    assert r["branch"] == "falling" and r["delay_lowers_demand"] is True
    assert r["critical_u_mm"] == 60 and r["p_planned_mpa"] == pytest.approx(1.0)
    r = core.call("carbon_support_timing_branch", {"u_mm": u, "p_mpa": p, "planned_u_mm": 80})
    assert r["branch"] == "rising" and r["delay_lowers_demand"] is False


def test_resilience_index():
    # Ch 3, sec:resilience-assessment: R = area under the functionality curve over the window / area of full service.
    # Derived by hand for the full restoration of fig:sus-functionality over T = 365 d:
    # 0.35 x 45 + 120 x (0.35 + 1)/2 + 200 = 296.75 service-days, R = 296.75/365 = 0.813
    r = core.call("resilience_index", {"residual": 0.35, "delay_d": 45, "duration_d": 120, "window_d": 365})
    assert r["r_index"] == pytest.approx(0.813, abs=0.0005)
    assert r["functionality_loss"] == pytest.approx(0.65)
    # caption: the index runs from 0 to 1 and depends on the window
    r1 = core.call("resilience_index", {"residual": 0.35, "delay_d": 45, "duration_d": 120, "window_d": 30})
    assert r1["r_index"] == pytest.approx(0.35)


def test_resilience_crossover():
    # Ch 3, fig:sus-functionality caption: the fast partial repair scores higher over short windows; the slower full
    # restoration overtakes it beyond about 370 days
    r = core.call("resilience_compare_options", {**PARTIAL, **FULL, "window_d": 180})
    assert r["crossover_window_d"] == pytest.approx(370, abs=5)
    assert r["leader_short_windows"] == "a" and r["higher"] == "a"
    r = core.call("resilience_compare_options", {**PARTIAL, **FULL, "window_d": 730})
    assert r["higher"] == "b"


def test_refusals():
    with pytest.raises(core.ToolError, match="per kg of steel"):
        core.call("carbon_lining_factor", {**COMP, "steel_factor_kgco2e_kg": 1580})
    with pytest.raises(core.ToolError, match="per m3 of concrete"):
        core.call("carbon_lining_factor", {**COMP, "concrete_factor_kgco2e_m3": 0.25})
    with pytest.raises(core.ToolError, match="exceeds the internal radius"):
        core.call("carbon_lining_per_metre", {"di_m": 6.3, "t_m": 300, "factor_kgco2e_m3": 811})
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("carbon_lining_per_metre", {"di_m": 6.3, "t_m": 0.3, "di_over_t": 21, "factor_kgco2e_m3": 811})
    with pytest.raises(core.ToolError, match="not both"):
        core.call("carbon_lining_per_metre", {"di_m": 6.3, "t_m": 0.3, "factor_kgco2e_m3": 811, **COMP})
    with pytest.raises(core.ToolError, match="needs a carbon factor"):
        core.call("carbon_lining_per_metre", {"di_m": 6.3, "t_m": 0.3})
    with pytest.raises(core.ToolError, match="not a factor per m3 of lining"):
        core.call("carbon_lining_per_metre", {"di_m": 6.3, "t_m": 0.3, "factor_kgco2e_m3": 0.811})
    with pytest.raises(core.ToolError, match="product-stage"):
        core.call("carbon_boundary_totals", {"elements": [e for e in INV if e["module"] != "A1-A3"]})
    with pytest.raises(core.ToolError, match="module D"):
        core.call("carbon_boundary_totals", {"elements": INV + [{"name": "reuse", "module": "A5",
                                                                  "kgco2e_per_m": -100}]})
    with pytest.raises(core.ToolError, match="factor's declared unit"):
        core.call("carbon_gwp_stages", {"materials": [{"name": "C50", "quantity": 6.22, "quantity_unit": "m3",
                                                       "a1a3_kgco2e_per_unit": 0.25, "factor_unit": "kg"}]})
    with pytest.raises(core.ToolError, match="nothing to account"):
        core.call("carbon_gwp_stages", {})
    u, p = [0, 20, 40, 60], [2.0, 1.2, 0.8, 0.7]
    with pytest.raises(core.ToolError, match="cannot be extrapolated"):
        core.call("carbon_support_timing_branch", {"u_mm": u, "p_mpa": p, "planned_u_mm": 90})
    with pytest.raises(core.ToolError, match="increase strictly"):
        core.call("carbon_support_timing_branch", {"u_mm": [0, 40, 20, 60], "p_mpa": p, "planned_u_mm": 30})
    with pytest.raises(core.ToolError, match="same number"):
        core.call("carbon_support_timing_branch", {"u_mm": u, "p_mpa": p[:3], "planned_u_mm": 30})
    with pytest.raises(core.ToolError, match="not\\s+a restoration"):
        core.call("resilience_index", {"residual": 0.6, "delay_d": 10, "duration_d": 30, "final": 0.4,
                                       "window_d": 365})
    with pytest.raises(core.ToolError, match="option B"):
        core.call("resilience_compare_options", {**PARTIAL, **FULL, "b_final": 0.2})
    with pytest.raises(core.ToolError, match="window_d"):        # R needs its window: no default
        core.call("resilience_index", {"residual": 0.35, "delay_d": 45, "duration_d": 120})
    with pytest.raises(core.ToolError, match="residual"):        # a percentage is refused by the schema
        core.call("resilience_index", {"residual": 35, "delay_d": 45, "duration_d": 120, "window_d": 365})
    assert math.isfinite(core.call("resilience_index", {"residual": 0.35, "delay_d": 0, "duration_d": 0,
                                                        "window_d": 1})["r_index"])
