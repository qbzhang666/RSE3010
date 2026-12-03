"""Chapter 27 tools of the book agent (operation and asset management) against the book's printed values.

Each golden value cites where the book prints it. The chapter prints its numbers in figure captions and in the
plotted data of its figures (figures/ch27/*.csv, written by f9.py); where it prints only an equation or a rule,
the comment says the value is derived from it by hand.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

REPAIR = {"name": "repair", "periodic_cost": 1.0, "periodic_interval_years": 15}
RELINE = {"name": "relining", "one_off_costs": [2.5, 0.5], "one_off_years": [0, 50]}


# ---------------------------------------------------------------- discounting

@pytest.mark.parametrize("r,t,df", [
    # Ch 27, fig:discounting left, plotted data discounting.csv: DF_r4 at t = 50 is 0.140713,
    # DF_r2 at t = 100 is 0.138033, DF_r7 at t = 25 is 0.184249
    (4, 50, 0.140713), (2, 100, 0.138033), (7, 25, 0.184249),
])
def test_discount_factor(r, t, df):
    out = core.call("discount_factor", {"rate_pct": r, "t_years": t})
    assert out["factor"] == pytest.approx(df, abs=1e-6)


def test_discount_factor_scales_cost():
    # derived from the caption's (1+r)^-t: 10 units at year 50 and 4 per cent -> 1.40713
    out = core.call("discount_factor", {"rate_pct": 4, "t_years": 50, "cost": 10})
    assert out["present_value"] == pytest.approx(1.40713, abs=1e-5)


@pytest.mark.parametrize("r,rep,rel", [
    # Ch 27, fig:discounting right, plotted data discounting.csv (PV_repair, PV_reline) at r = 0, 2, 4, 7 per cent
    (0, 7.0, 3.0), (2, 3.40478, 2.68576), (4, 2.21193, 2.57036), (7, 1.56721, 2.51697),
])
def test_present_value_of_the_two_options(r, rep, rel):
    a = core.call("discount_present_value", {"rate_pct": r, "horizon_years": 100, "option": REPAIR})
    b = core.call("discount_present_value", {"rate_pct": r, "horizon_years": 100, "option": RELINE})
    assert a["present_value"] == pytest.approx(rep, abs=1e-4)
    assert b["present_value"] == pytest.approx(rel, abs=1e-4)
    # caption: "a repair every 15 years for a century" -> years 0, 15, ..., 90 in the figure script
    assert a["n_costs"] == 7


def test_compare_ranking_reverses_near_three_per_cent():
    # Ch 27, fig:discounting caption: "the ranking reverses at about 3 per cent"
    out = core.call("discount_compare_options", {"rate_pct": 2, "horizon_years": 100,
                                                 "option_a": REPAIR, "option_b": RELINE})
    assert out["crossover_rate_pct"] == pytest.approx(3.0, abs=0.2)
    assert out["cheaper"] == "relining" and out["cheaper_below_crossover"] == "relining"
    # discounting.csv: at 4 per cent PV_repair 2.21193 < PV_reline 2.57036
    out = core.call("discount_compare_options", {"rate_pct": 4, "horizon_years": 100,
                                                 "option_a": REPAIR, "option_b": RELINE})
    assert out["cheaper"] == "repair"
    assert out["pv_a"] == pytest.approx(2.21193, abs=1e-4)


# ---------------------------------------------------------------- relining

@pytest.mark.parametrize("R,t,loss", [
    # Ch 27, fig:relining-clearance plotted data relining-clearance.csv, row t = 150.502 mm:
    # 11.6777 (R = 2.5 m), 8.41519 (R = 3.5 m), 5.92946 (R = 5 m)
    (2.5, 150.502, 11.6777), (3.5, 150.502, 8.41519), (5.0, 150.502, 5.92946),
    # derived from the caption's equation Delta A/A = 1 - (1 - t/R)^2: R 3.5 m, t 150 mm -> 8.3878 per cent
    (3.5, 150, 8.38776),
])
def test_relining_area_lost(R, t, loss):
    out = core.call("relining_clearance_loss", {"internal_radius_m": R, "thickness_mm": t})
    assert out["area_lost_pct"] == pytest.approx(loss, abs=1e-3)


def test_relining_ranges():
    # Ch 27, sec:repair-strengthening: sprayed 50-150 mm, segmental or sleeve 200-400 mm
    assert core.call("relining_clearance_loss", {"internal_radius_m": 3.5, "thickness_mm": 100})["typical_range"] == "sprayed"
    assert core.call("relining_clearance_loss", {"internal_radius_m": 3.5, "thickness_mm": 300})["typical_range"] == "segmental"
    assert core.call("relining_method_screen", {"available_clearance_mm": 120})["outcome"] == "sprayed_only"
    assert core.call("relining_method_screen", {"available_clearance_mm": 250})["outcome"] == "sprayed_or_segmental"
    assert core.call("relining_method_screen", {"available_clearance_mm": 30})["outcome"] == "none"


# ---------------------------------------------------------------- condition and inspection

@pytest.mark.parametrize("t,cm,cd", [
    # Ch 27, fig:deterioration-inspection plotted data deterioration-inspection.csv (C_maintained, C_deferred),
    # maintenance every 12 years (caption)
    (11.95, 0.946449, 0.946449), (12, 0.975, 0.946), (30, 0.9365, 0.6625), (36.5, 0.924906, 0.500406),
    (48, 0.9, 0.136), (59.95, 0.846449, None),
])
def test_condition_index(t, cm, cd):
    p = core.call("asset_condition_index", {"t_years": t, "regime": "planned", "maintenance_interval_years": 12})
    assert p["condition_index"] == pytest.approx(cm, abs=1e-5)
    if cd is not None:
        d = core.call("asset_condition_index", {"t_years": t, "regime": "deferred"})
        assert d["condition_index"] == pytest.approx(cd, abs=1e-5)


def test_time_to_intervention_deferred():
    # Ch 27, fig:deterioration-inspection, plotted data deterioration-inspection.csv: the deferred curve reaches the
    # intervention level 0.5 (the figure's labelled line) at about 36.5 years (C_deferred 0.500406 at 36.5; the
    # chapter prints no equation, the plotted curve gives 36.51); first general inspection (every 2 years, caption)
    # at 38, first principal (every 6, caption) at 42
    out = core.call("asset_time_to_intervention", {"general_interval_years": 2, "principal_interval_years": 6})
    assert out["t_cross_years"] == pytest.approx(36.515, abs=0.01)
    assert out["first_general_after_years"] == pytest.approx(38)
    assert out["first_principal_after_years"] == pytest.approx(42)


@pytest.mark.parametrize("t", [11.95, 23.95, 35.95, 47.95, 59.95])
def test_planned_maintenance_does_not_cross_in_sixty_years(t):
    # Ch 27, fig:deterioration-inspection (planned maintenance every twelve years, caption): the plotted curve stays
    # above the intervention level 0.5 over the sixty years shown; deterioration-inspection.csv, lowest point just
    # before each maintenance, the minimum being C_maintained 0.846449 at 59.95 years
    out = core.call("asset_condition_index", {"t_years": t, "regime": "planned", "maintenance_interval_years": 12})
    assert out["condition_index"] >= 0.846449 - 1e-5
    assert not out["below_intervention"]
    cross = core.call("asset_time_to_intervention", {"regime": "planned", "maintenance_interval_years": 12})
    assert cross["t_cross_years"] > 60


def test_inspection_schedule():
    # Ch 27, fig:deterioration-inspection: ticks for general inspections every 2 years (2 to 58: 29 marks) and
    # triangles for principal inspections every 6 (6 to 54: 9 marks) over sixty years
    out = core.call("asset_inspection_schedule", {"horizon_years": 60, "general_interval_years": 2,
                                                  "principal_interval_years": 6})
    assert (out["n_general"], out["n_principal"]) == (29, 9)
    assert out["principal_years"][0] == 6 and out["principal_years"][-1] == 54


def test_interval_rule():
    # Ch 27, sec:inspection-condition: shortened where consequence or rate is high, lengthened only where a record
    # of stable condition supports it
    f = lambda **k: core.call("asset_inspection_interval_rule", k)["direction"]  # noqa: E731
    assert f(consequence="high", deterioration_rate="normal", stable_record=True) == "shorten"
    assert f(consequence="normal", deterioration_rate="high") == "shorten"
    assert f(consequence="normal", deterioration_rate="low") == "keep_default"
    # a stable record is necessary for lengthening, and permits rather than requires it
    assert f(consequence="low", deterioration_rate="low", stable_record=True) == "may_lengthen"
    assert f(consequence="low", deterioration_rate="low", stable_record=False) == "keep_default"


def test_inspection_technique():
    # Ch 27, sec:inspection-condition: radar locates voids behind the lining and measures its thickness; impact echo
    # and ultrasonic methods detect delamination; thermography reveals moisture and voids
    f = lambda t: core.call("asset_inspection_technique", {"target": t})  # noqa: E731
    assert f("delamination")["primary"] == "impact_echo_or_ultrasonic"
    assert f("moisture")["primary"] == "thermography"
    assert f("lining_thickness")["primary"] == "ground_penetrating_radar"
    v = f("voids_behind_lining")
    assert v["primary"] == "ground_penetrating_radar" and "thermography" in v["techniques"]
    # sec:assessment-in-service: material properties by testing recovered samples
    assert f("material_properties")["primary"] == "testing_recovered_samples"


# ---------------------------------------------------------------- judgement

def test_handover_check():
    # Ch 27, sec:transition-deterioration: ground model, as-built record, residual risks, monitoring baseline,
    # maintenance assumptions, named custodian; drawings and an operating manual are not among them
    out = core.call("asset_handover_check", {"items": ["drawings", "operating_manual"]})
    assert out["n_missing"] == 6 and not out["complete"]
    out = core.call("asset_handover_check", {"items": ["drawings", "ground_model", "as_built_record",
                                                       "monitoring_baseline"]})
    assert set(out["missing"]) == {"residual_risks", "maintenance_assumptions", "named_custodian"}
    # fig:handover-record caption: "The five records ... pass as one package with a named custodian": the
    # custodian is not one of the records
    assert set(out["missing_records"]) == {"residual_risks", "maintenance_assumptions"}
    assert out["n_missing_records"] == 2 and out["custodian_named"] is False
    full = ["ground_model", "as_built_record", "residual_risks", "monitoring_baseline", "maintenance_assumptions",
            "named_custodian"]
    assert core.call("asset_handover_check", {"items": full})["complete"]


def test_repair_method():
    # Ch 27, sec:repair-strengthening: cathodic protection where chloride contamination is widespread; patch repair
    # for spalled concrete; relining where capacity is deficient
    assert core.call("asset_repair_method", {"problem": "widespread_chloride_corrosion"})["method"] == "cathodic_protection"
    assert core.call("asset_repair_method", {"problem": "spalled_concrete"})["method"] == "patch_repair"
    assert core.call("asset_repair_method", {"problem": "deficient_capacity"})["method"] == "strengthening_relining"
    assert "drainage" in core.call("asset_repair_method", {"problem": "leaking_cracks"})["also_required"]


def test_restoration_compare():
    # derived from the rule in sec:repair-strengthening ("a cheaper repair requiring three months more closure may
    # be the more expensive option once lost service is counted"): total = repair cost + closure months x lost
    # service per month; no printed number, the scenario is illustrative: 2.0 + 6 x 0.3 = 3.8 against
    # 2.6 + 3 x 0.3 = 3.5
    out = core.call("asset_restoration_compare", {"repair_cost_a": 2.0, "closure_months_a": 6, "repair_cost_b": 2.6,
                                                  "closure_months_b": 3, "lost_service_per_month": 0.3})
    assert out["total_a"] == pytest.approx(3.8) and out["total_b"] == pytest.approx(3.5)
    assert out["cheaper"] == "b" and out["cheaper_on_repair_cost"] == "a"
    # a tie is reported as such, without the reversal note
    tie = core.call("asset_restoration_compare", {"repair_cost_a": 2.0, "closure_months_a": 3, "repair_cost_b": 2.0,
                                                  "closure_months_b": 3, "lost_service_per_month": 0.3})
    assert tie["cheaper"] == "equal" and tie["cheaper_on_repair_cost"] == "equal"
    assert not any("more expensive" in n for n in tie["notes"])


def test_horizon_convention():
    # one convention for single and repeated costs: a cost at the horizon is counted. Derived from the caption's
    # (1+r)^-t at r = 0: 1 unit every 50 years over 100 years -> years 0, 50, 100 -> 3 units; a single cost at
    # year 100 also counts
    out = core.call("discount_present_value", {"rate_pct": 0, "horizon_years": 100,
                                               "option": {"periodic_cost": 1, "periodic_interval_years": 50}})
    assert out["n_costs"] == 3 and out["present_value"] == pytest.approx(3.0)
    one = core.call("discount_present_value", {"rate_pct": 0, "horizon_years": 100,
                                               "option": {"one_off_costs": [1], "one_off_years": [100]}})
    assert one["present_value"] == pytest.approx(1.0)
    tie = core.call("discount_compare_options", {"rate_pct": 0, "horizon_years": 100,
                                                 "option_a": {"name": "x", "one_off_costs": [3], "one_off_years": [0]},
                                                 "option_b": {"name": "y", "periodic_cost": 1,
                                                              "periodic_interval_years": 50}})
    assert tie["cheaper"] == "equal"


# ---------------------------------------------------------------- refusals

def test_refusals():
    with pytest.raises(core.ToolError, match="close the bore"):
        core.call("relining_clearance_loss", {"internal_radius_m": 0.3, "thickness_mm": 400})
    with pytest.raises(core.ToolError, match="beyond the stated horizon"):
        core.call("discount_present_value", {"rate_pct": 4, "horizon_years": 40, "option": RELINE})
    with pytest.raises(core.ToolError, match="one year per cost"):
        core.call("discount_present_value", {"rate_pct": 4, "horizon_years": 100,
                                             "option": {"one_off_costs": [2.5, 0.5], "one_off_years": [0]}})
    with pytest.raises(core.ToolError, match="both periodic_cost"):
        core.call("discount_present_value", {"rate_pct": 4, "horizon_years": 100, "option": {"periodic_cost": 1}})
    with pytest.raises(core.ToolError, match="no costs"):
        core.call("discount_compare_options", {"rate_pct": 4, "horizon_years": 100, "option_a": {},
                                               "option_b": RELINE})
    with pytest.raises(core.ToolError, match="rate_pct"):
        core.call("discount_factor", {"t_years": 50})
    with pytest.raises(core.ToolError, match="outside its range"):
        core.call("asset_condition_index", {"t_years": 60, "regime": "deferred"})
    with pytest.raises(core.ToolError, match="needs maintenance_interval_years"):
        core.call("asset_condition_index", {"t_years": 30, "regime": "planned"})
    with pytest.raises(core.ToolError, match="choose one regime"):
        core.call("asset_time_to_intervention", {"regime": "deferred", "maintenance_interval_years": 12})
    with pytest.raises(core.ToolError, match="less frequent"):
        core.call("asset_inspection_schedule", {"horizon_years": 60, "general_interval_years": 8,
                                                "principal_interval_years": 4})
    with pytest.raises(core.ToolError, match="less frequent"):
        core.call("asset_time_to_intervention", {"general_interval_years": 8, "principal_interval_years": 4})
    with pytest.raises(core.ToolError, match="never reaches"):
        core.call("asset_time_to_intervention", {"regime": "planned", "maintenance_interval_years": 12,
                                                 "restoration_shortfall": 0})
