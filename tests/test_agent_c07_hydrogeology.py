"""Chapter 7 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees. Where the
chapter prints only the equation, the value is derived by hand from it and the comment says so.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402


def test_goodman_equation():
    # derived from eq. in sec:inflow-prediction, q = 2 pi k_w H / ln(2H/r0): k_w 1e-7 m/s, H 30 m, r0 3 m
    # 2 pi 1e-7 30 / ln 20 = 6.292e-6 m3/s per m = 0.3775 L/min per m (the H = 30 m curve of fig:inflow-goodman)
    r = core.call("inflow_goodman_steady", {"k_w_m_s": 1e-7, "h_m": 30, "r0_m": 3, "length_m": 1000})
    assert r["q_m2_s"] == pytest.approx(2 * math.pi * 1e-7 * 30 / math.log(20), rel=1e-9)
    assert r["q_l_min_per_m"] == pytest.approx(0.3775, abs=5e-4)
    assert r["total_l_min"] == pytest.approx(377.5, abs=0.5)


def test_goodman_chapter28_printed():
    # Ch 28, c28-delivery.tex line 176 (sec:inflow-prediction applied): H = 20 m, r0 = 3 m gives
    # q/k_w = 2 pi x 20 / ln(13.3) = 48.5 m, so 1e-6 m3/s per m is met only below k_w ~ 2e-8 m/s
    r = core.call("inflow_goodman_steady", {"k_w_m_s": 2e-8, "h_m": 20, "r0_m": 3})
    assert r["q_over_k_w_m"] == pytest.approx(48.5, abs=0.05)
    assert r["q_m2_s"] == pytest.approx(48.5 * 2e-8, rel=2e-3)
    assert 1e-6 / r["q_over_k_w_m"] == pytest.approx(2e-8, rel=0.05)


def test_goodman_radius_effect():
    # Ch 7, fig:inflow-goodman caption: inflow "changes by about a third for a threefold change in radius"
    # (right panel, k_w = 1e-7 m/s, r0 = 2 m against 6 m). The depth H = 100 m is chosen: by the printed equation
    # the ratio is 1.31 at 100 m but 1.91 at 10 m, so the caption's "a third" holds for H of about 50 m or more
    # (recorded as a book issue; the tool follows the equation)
    q2 = core.call("inflow_goodman_steady", {"k_w_m_s": 1e-7, "h_m": 100, "r0_m": 2})["q_m2_s"]
    q6 = core.call("inflow_goodman_steady", {"k_w_m_s": 1e-7, "h_m": 100, "r0_m": 6})["q_m2_s"]
    assert q6 / q2 == pytest.approx(4 / 3, abs=0.05)
    # and inflow follows k_w in proportion (caption: "follows k_w over orders of magnitude")
    q = core.call("inflow_goodman_steady", {"k_w_m_s": 1e-5, "h_m": 100, "r0_m": 2})["q_m2_s"]
    assert q / q2 == pytest.approx(100, rel=1e-9)


def test_discrete_features_peak():
    # Ch 7, fig:inflow-discrete caption: k_w 1e-7 m/s, H 50 m, r0 3 m, 500 m drive, 14 features carrying 90 per cent
    # of the total; the largest feature delivers 80 L/min within a metre, "some 150 times the uniform rate"
    r = core.call("inflow_discrete_features", {"k_w_m_s": 1e-7, "h_m": 50, "r0_m": 3, "drive_length_m": 500,
                                               "n_features": 14, "feature_share_pct": 90,
                                               "largest_feature_l_min": 80})
    assert r["peak_ratio"] == pytest.approx(150, rel=0.03)
    # derived from eq. in sec:inflow-prediction: uniform rate 2 pi 1e-7 50 / ln(33.3) = 0.5376 L/min per m
    assert r["q_uniform_l_min_per_m"] == pytest.approx(0.5376, abs=5e-4)
    assert r["features_total_l_min"] == pytest.approx(0.9 * 0.5376 * 500, rel=1e-3)


def test_drawdown_trough_width():
    # Ch 7, fig:drawdown-trough caption: D = T/S = 2e-3 m2/s, volume loss over a 20 m deep tunnel with i = 0.5 z0;
    # "the drawdown trough is six times wider within a month"
    # The caption does not say at which level the widths are compared; at half the maximum (the tool's choice) the
    # ratio is 5.9, at 10 per cent it is about 7.8 (derived from the same equations)
    r = core.call("drawdown_settlement_trough", {"time_d": 365.25 / 12, "diffusivity_m2_s": 2e-3, "z0_m": 20})
    assert r["width_ratio"] == pytest.approx(6.0, abs=0.5)
    assert r["width_ratio_10pct"] > r["width_ratio"] + 1
    # derived from the caption's erfc(x / 2 sqrt(D t)): half-width 2 sqrt(D t) erfcinv(0.5) = 69.2 m at one month
    assert r["half_width_m"] == pytest.approx(69.2, abs=0.1)
    # "keeps widening for years": the same D given as T and S
    r10 = core.call("drawdown_settlement_trough", {"time_d": 3652.5, "transmissivity_m2_s": 2e-4, "storativity": 0.1})
    assert r10["half_width_m"] > 10 * r["half_width_m"]


def test_tanked_lining_pressure():
    # The book prints no lining water pressure. Derived from Ch 7, sec:drained-vs-tanked and the caption of
    # fig:drained-tanked-lining (the tanked lining carries "the full hydrostatic head, rising from crown to invert")
    # and Appendix E (appendix-g-material-constants.tex line 351, 1 m of water = 9.81 kPa), with a water table 7 m
    # above the axis and extrados radius 3.0 + 0.35 = 3.35 m: 9.81 x 3.65 = 35.81 kPa crown, 9.81 x 7 = 68.67 kPa
    # springline, 9.81 x 10.35 = 101.53 kPa invert
    r = core.call("groundwater_lining_pressure", {"lining": "tanked", "water_table_above_axis_m": 7,
                                                  "extrados_radius_m": 3.35})
    assert (r["crown_kpa"], r["springline_kpa"], r["invert_kpa"]) == pytest.approx((35.81, 68.67, 101.53), abs=0.01)
    # Ch 7, sec:drained-vs-tanked: a drained lining "carries little or no water pressure" while its drains work; the
    # book gives no design value, so the tool returns none
    d = core.call("groundwater_lining_pressure", {"lining": "drained", "water_table_above_axis_m": 7,
                                                  "extrados_radius_m": 3.35})
    assert "invert_kpa" not in d and "crown_kpa" not in d
    assert "not a design value" in d["design_basis"]
    assert d["full_head_invert_kpa"] == pytest.approx(101.53, abs=0.01)
    # water table between crown and axis: no pressure at the crown
    w = core.call("groundwater_lining_pressure", {"lining": "tanked", "water_table_above_axis_m": 1,
                                                  "extrados_radius_m": 3.35})
    assert w["crown_kpa"] == 0.0 and w["invert_kpa"] == pytest.approx(9.81 * 4.35)


def test_lugeon():
    # Appendix E (app:constants) and the top axis of fig:inflow-goodman: 1 Lu ~ 1.3e-7 m/s
    assert core.call("groundwater_lugeon_conductivity", {"lugeon": 1})["k_w_m_s"] == pytest.approx(1.3e-7)
    assert core.call("groundwater_lugeon_conductivity", {"lugeon": 10})["k_w_m_s"] == pytest.approx(1.3e-6)


def test_control_table():
    # Ch 7, Table tab:groundwater-control
    r = core.call("groundwater_control_table", {"drawdown_acceptable": False, "fine_soil": True, "high_head": True})
    s = {x["measure"] for x in r["suited"]}
    assert s == {"cut_off_walls", "pre_excavation_grouting", "ground_freezing"}
    r = core.call("groundwater_control_table", {"drawdown_acceptable": True, "permeable_ground": True})
    assert {x["measure"] for x in r["suited"]} == {"dewatering"}
    # "Soft ground under water pressure" for closed-face machines; compressed air "now used sparingly"
    r = core.call("groundwater_control_table", {"drawdown_acceptable": True, "soft_ground": True,
                                                "under_water_pressure": True})
    assert {x["measure"] for x in r["suited"]} == {"compressed_air", "pressurised_closed_face_machine"}
    assert any("sparingly" in n for n in r["notes"])
    r = core.call("groundwater_control_table", {"drawdown_acceptable": True, "soft_ground": True})
    assert {x["measure"] for x in r["suited"]} == {"compressed_air"}


def test_refusals():
    # Goodman: the axis must lie below a water table with H > r0
    with pytest.raises(core.ToolError, match="water table is at or below the crown"):
        core.call("inflow_goodman_steady", {"k_w_m_s": 1e-7, "h_m": 2, "r0_m": 3})
    with pytest.raises(core.ToolError, match="water table is at or below the crown"):
        core.call("inflow_discrete_features", {"k_w_m_s": 1e-7, "h_m": 3, "r0_m": 3, "drive_length_m": 500,
                                               "n_features": 14, "feature_share_pct": 90})
    # Lugeon units given as m/s are caught by the bound
    with pytest.raises(core.ToolError, match="k_w_m_s"):
        core.call("inflow_goodman_steady", {"k_w_m_s": 5, "h_m": 30, "r0_m": 3})
    with pytest.raises(core.ToolError, match="k_w_m_s"):
        core.call("inflow_goodman_steady", {"k_w_m_s": 0.5, "h_m": 30, "r0_m": 3})
    # above the book's plotted range: a warning, not a refusal
    r = core.call("inflow_goodman_steady", {"k_w_m_s": 1e-3, "h_m": 30, "r0_m": 3})
    assert any("Lugeon" in n for n in r["notes"])
    # discrete features: self-contradictory largest feature
    base = {"k_w_m_s": 1e-7, "h_m": 50, "r0_m": 3, "drive_length_m": 500, "n_features": 14, "feature_share_pct": 90}
    with pytest.raises(core.ToolError, match="cannot carry more"):
        core.call("inflow_discrete_features", {**base, "largest_feature_l_min": 300})
    with pytest.raises(core.ToolError, match="below the mean"):
        core.call("inflow_discrete_features", {**base, "largest_feature_l_min": 5})
    # drawdown: diffusivity missing or contradictory
    with pytest.raises(core.ToolError, match="storativity"):
        core.call("drawdown_settlement_trough", {"time_d": 30, "transmissivity_m2_s": 1e-3})
    with pytest.raises(core.ToolError, match="contradicts"):
        core.call("drawdown_settlement_trough", {"time_d": 30, "diffusivity_m2_s": 2e-3,
                                                 "transmissivity_m2_s": 1e-3, "storativity": 0.1})
