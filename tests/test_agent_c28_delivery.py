"""Chapter 28 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

SETTLE = dict(settlement_limit_mm=20, diameter_m=6, z0_m=20, k_trough=0.5)
# Ch 28, fig:exposure-by-zone (ch28/receptor-risk.svg): buildings affected / assessed beside each bar
ZONES = [{"name": "A", "affected": 9, "assessed": 164}, {"name": "B", "affected": 15, "assessed": 323},
         {"name": "C", "affected": 29, "assessed": 338}, {"name": "D", "affected": 0, "assessed": 345},
         {"name": "E", "affected": 0, "assessed": 319}, {"name": "F", "affected": 0, "assessed": 162}]


def test_inflow_permeability_limit():
    # Ch 28, sec:requirement-to-design: H = 20 m, r0 = 3 m, q/k_w = 2 pi 20/ln(13.3) = 48.5 m;
    # limit 10^-6/48.5 ~ 2 x 10^-8 m/s (also fig:inflow-permeability caption: 2 x 10^-8 m/s at H = 20 m)
    r = core.call("delivery_inflow_permeability_limit", {"inflow_limit_l_s_per_km": 1, "h_m": 20, "r0_m": 3})
    assert r["q_over_k_m"] == pytest.approx(48.5, abs=0.05)
    assert r["k_limit_m_s"] == pytest.approx(1e-6 / 48.5, rel=0.002)
    assert r["k_limit_m_s"] == pytest.approx(2e-8, rel=0.05)


def test_inflow_check_at_a_permeability():
    # derived from the printed q/k_w = 48.5 m (sec:requirement-to-design): k_w = 1e-7 m/s gives 4.85 L/s per km
    r = core.call("delivery_inflow_permeability_limit",
                  {"inflow_limit_l_s_per_km": 1, "h_m": 20, "r0_m": 3, "k_w_m_s": 1e-7})
    assert r["inflow_l_s_per_km"] == pytest.approx(4.85, abs=0.01)
    assert r["complies"] is False


def test_settlement_volume_loss_limit():
    # Ch 28, sec:requirement-to-design and fig:settlement-volume-loss: 6 m tunnel, 20 m depth, K = 0.5, i = 10 m;
    # S_max 11.3 mm at V_L 1 %, V_L <= 20/11.3 = 1.8 %, steepest slope 1.2e-3 (1 in 820), inside 1 in 500
    r = core.call("delivery_settlement_volume_loss_limit", {**SETTLE, "distortion_limit_one_in": 500})
    assert r["i_m"] == pytest.approx(10.0)
    assert r["smax_per_pct_mm"] == pytest.approx(11.3, abs=0.05)
    assert r["vl_limit_pct"] == pytest.approx(1.8, abs=0.05)
    assert r["slope_at_settlement_limit"] == pytest.approx(1.2e-3, abs=0.05e-3)
    assert r["slope_one_in_at_settlement_limit"] == pytest.approx(820, rel=0.01)
    assert r["governs"] == "settlement"


def test_settlement_distortion_governs():
    # derived from eq. in sec:requirement-to-design (steepest slope S_max e^-1/2 / i, i = 10 m, S_max = 11.3 mm
    # per 1 % V_L as printed): a 1 in 1000 limit gives S_max = i e^1/2 / 1000 = 10 x 1.6487 / 1000 m = 16.49 mm,
    # below the 20 mm limit, so distortion governs, with V_L = 16.49 / 11.3 = 1.46 %
    r = core.call("delivery_settlement_volume_loss_limit", {**SETTLE, "distortion_limit_one_in": 1000})
    assert r["governs"] == "distortion"
    assert r["vl_limit_distortion_pct"] == pytest.approx(1.46, abs=0.01)
    assert r["vl_limit_pct"] == pytest.approx(1.46, abs=0.01)


def test_performance_requirements_table():
    # Ch 28, Table tab:requirements-design
    r = core.call("delivery_performance_requirement", {"requirement": "ground_borne_noise"})
    assert (r["noise_evening_db"], r["noise_night_db"]) == (40, 35)
    r = core.call("delivery_performance_requirement", {"requirement": "blast_vibration"})
    assert (r["ppv_95pct_mm_s"], r["ppv_max_mm_s"]) == (5, 10)
    r = core.call("delivery_performance_requirement", {"requirement": "settlement_building"})
    assert (r["settlement_limit_mm"], r["distortion_limit_one_in"], r["tensile_strain_limit_pct"]) == (20, 500, 0.1)
    r = core.call("delivery_performance_requirement", {"requirement": "operational_inflow"})
    assert r["inflow_limit_l_s_per_km"] == 1
    assert "tanked" in r["design_quantity"]
    r = core.call("delivery_performance_requirement", {"requirement": "vibration_dose_value"})
    assert (r["vdv_day_low_m_s175"], r["vdv_day_high_m_s175"], r["vdv_night_low_m_s175"],
            r["vdv_night_high_m_s175"]) == (0.2, 0.4, 0.1, 0.2)
    # sec:requirements-arise: a Victorian ground movement requirement prescribes a process; a NSW condition is
    # numerical and fixed in the approval; vibration and ground-borne noise are numerical in both
    assert core.call("delivery_performance_requirement", {"requirement": "settlement_owner_agreed"})["form"] == "process"
    for req in ("settlement_building", "operational_inflow", "vibration_dose_value", "ground_borne_noise",
                "blast_vibration"):
        assert core.call("delivery_performance_requirement", {"requirement": req})["form"] == "numerical"


@pytest.mark.parametrize("model,word", [
    # Ch 28, Table tab:contract-models
    ("design_bid_build", "interface"), ("design_and_construct", "declines to bid"),
    ("early_contractor_involvement", "constructability"), ("alliance", "participate"),
])
def test_contract_models(model, word):
    assert word in core.call("contract_model_ground_risk", {"model": model})["consequence"]


def test_baseline_mechanism():
    # Ch 28, fig:baseline-mechanism: baseline 200 m of Class V (printed in the caption). The zone lengths 60, 90,
    # 80, 70 m are plotted data, not printed values (figures/ch28/baseline-mechanism.csv, f9.py baseline_mechanism):
    # they reach 300 m at the end of the drive and pass 200 m at x = 3.11 km, in the third zone (centre 3.1 km).
    # The tool reports the zone and echoes the chainage supplied for it, not the interpolated crossing point.
    r = core.call("contract_baseline_excess", {"baseline_m": 200, "encountered_lengths_m": [60, 90, 80, 70],
                                               "agreed_method_stated": True, "chainages_km": [0.8, 1.9, 3.1, 4.2]})
    assert r["total_encountered_m"] == pytest.approx(300)
    assert r["priced_by_contractor_m"] == pytest.approx(200)
    assert r["changed_condition_m"] == pytest.approx(100)
    assert r["exceeded_in_zone"] == 3
    assert r["exceeded_zone_chainage_km"] == pytest.approx(3.1)


def test_cost_distribution():
    # fig:cost-distribution: axis C/C50, so the P50 is 1 by construction; the P90 read off the plotted cumulative
    # curve (ch28/cost-distribution.csv, cdf = 0.9) is 1.2315. The caption calls the distribution illustrative and
    # the book prints no parametric form, so the tool takes both percentiles as read and computes none.
    r = core.call("risk_cost_allowance", {"p50_cost": 1.0, "p90_cost": 1.2315})
    assert r["estimate_cost"] == 1.0
    assert r["funded_cost"] == pytest.approx(1.2315)
    assert r["risk_allowance_cost"] == pytest.approx(0.2315)
    assert r["risk_allowance_pct"] == pytest.approx(23.15)


def test_cost_allowance_from_percentiles():
    # definition in sec:contracts-cost-delivery: risk allowance = funded figure (P90) - estimate (P50)
    r = core.call("risk_cost_allowance", {"p50_cost": 1.20, "p90_cost": 1.48})
    assert r["risk_allowance_cost"] == pytest.approx(0.28)
    assert r["funded_cost"] == pytest.approx(1.48)


def test_exposure_by_zone():
    # fig:exposure-by-zone: the counts are printed beside the bars; the shares are derived from the printed counts
    # (the book prints neither): zone C 29/338 = 8.58 %, summed 53/1651 = 3.21 %
    r = core.call("risk_exposure_by_zone", {"zones": ZONES})
    assert r["worst_zone"] == "C"
    assert r["worst_share_pct"] == pytest.approx(29 / 338 * 100, rel=1e-9)
    assert r["corridor_share_pct"] == pytest.approx(53 / 1651 * 100, rel=1e-9)
    assert r["zones_with_exposure"] == 3


def test_register_entry():
    # sec:nature-ground-risk: a register entry needs a location, a responsible party and a mitigation, and a
    # corridor-wide average provides none of them
    r = core.call("risk_register_entry_check", {"hazard": "building settlement over 10 mm",
                                                "location": "corridor-wide average 3.2 per cent",
                                                "location_is_corridor_wide": True,
                                                "responsible_party": "contractor", "mitigation": "monitoring"})
    assert r["complete"] is False and r["location_specific"] is False
    assert r["missing"] == ["location (corridor-wide, not a location)"]
    r = core.call("risk_register_entry_check", {"hazard": "building settlement over 10 mm", "location": "zone C",
                                                "location_is_corridor_wide": False,
                                                "responsible_party": "contractor",
                                                "mitigation": "face pressure and compensation grouting"})
    assert r["complete"] is True
    # a specific location whose wording contains 'corridor' is still specific: the tool takes the flag, not words
    r = core.call("risk_register_entry_check", {"hazard": "building settlement over 10 mm",
                                                "location": "zone C, ch 3.0-3.2 km of the northern corridor",
                                                "location_is_corridor_wide": False,
                                                "responsible_party": "contractor", "mitigation": "monitoring"})
    assert r["complete"] is True and r["location_specific"] is True
    r = core.call("risk_register_entry_check", {"hazard": "fault zone inflow", "location": "zone C",
                                                "location_is_corridor_wide": False})
    assert r["missing"] == ["responsible party", "mitigation"]
    with pytest.raises(core.ToolError, match="location_is_corridor_wide"):
        core.call("risk_register_entry_check", {"hazard": "fault zone inflow", "location": "zone C"})


def test_refusals():
    with pytest.raises(core.ToolError, match="crown"):
        core.call("delivery_inflow_permeability_limit", {"inflow_limit_l_s_per_km": 1, "h_m": 1.5, "r0_m": 3})
    with pytest.raises(core.ToolError, match="not buried"):
        core.call("delivery_settlement_volume_loss_limit", {**SETTLE, "z0_m": 2.5})
    with pytest.raises(core.ToolError, match="not testable"):
        core.call("contract_baseline_excess", {"baseline_m": 0, "encountered_lengths_m": [60, 90, 80, 70],
                                               "agreed_method_stated": False})
    with pytest.raises(core.ToolError, match="chainages"):
        core.call("contract_baseline_excess", {"baseline_m": 200, "encountered_lengths_m": [60, 90],
                                               "agreed_method_stated": True, "chainages_km": [0.8]})
    with pytest.raises(core.ToolError, match="percentile cannot fall"):
        core.call("risk_cost_allowance", {"p50_cost": 1.4, "p90_cost": 1.25})
    with pytest.raises(core.ToolError, match="p90_cost"):
        core.call("risk_cost_allowance", {"p50_cost": 1.0})
    # no parametric distribution: a P90 cannot be generated from a lower bound and a spread the book never prints
    with pytest.raises(core.ToolError, match="Additional properties"):
        core.call("risk_cost_allowance", {"p50_cost": 1.0, "p90_cost": 1.2315, "lower_bound_cost": 0.8, "sigma_ln": 0.6})
    with pytest.raises(core.ToolError, match="affected"):
        core.call("risk_exposure_by_zone", {"zones": [{"name": "A", "affected": 20, "assessed": 10}]})
