"""Chapter 6 tools of the book agent (ground modelling) against the book's printed values.

Chapter 6 prints few numbers in its text; most golden values are the plotted data of its figures
(figures/ch06/*.csv, written by tools/figs/f2.py), cited by figure label. Values derived by hand from an equation
the book prints say so.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

# Ch 6, fig:kriging-simulation caption: spherical variogram, range 150 m, standard deviation 8 (sill 64).
# The mean 50 is not printed: it is f2.py kriging_simulation (mean = 50.0) and the plotted dotted mean line.
# Borehole chainages and GSI values: plotted data kriging-simulation.csv, columns bh_x_m and bh_GSI.
BH_X = [60, 230, 390, 520, 700, 940]
BH_GSI = [51.744, 43.8436, 44.7072, 60.1291, 46.2299, 49.6867]
SK = dict(x_m=BH_X, values=BH_GSI, range_m=150, sill=64, method="simple", mean_value=50)


@pytest.mark.parametrize("model,h,expected", [
    # Ch 6, fig:variogram-model (nugget 0.2, range 100 m, sill 1), plotted data variogram-model.csv
    ("spherical", 25, 0.49375),
    ("spherical", 50, 0.75),
    ("spherical", 100, 1.0),
    ("exponential", 25, 0.622107),
    ("exponential", 50, 0.821496),
    ("exponential", 100, 0.96017),
    ("spherical", 0, 0.0),
])
def test_variogram_figure(model, h, expected):
    r = core.call("variogram_model", {"h_m": h, "range_m": 100, "nugget": 0.2, "model": model})
    assert r["gamma"] == pytest.approx(expected, abs=1e-5)


def test_exponential_95_per_cent_at_range():
    # Ch 6, fig:variogram-model caption: the exponential model reaches about 95 per cent at the range
    r = core.call("variogram_model", {"h_m": 100, "range_m": 100, "nugget": 0.2, "model": "exponential"})
    assert r["structured_fraction"] == pytest.approx(0.95, abs=0.005)


def test_variogram_sill_is_variance():
    # derived from fig:variogram-model: normalised 0.75 at h = a/2 with nugget 0.2, scaled by variance 64 -> 48.0
    r = core.call("variogram_model", {"h_m": 50, "range_m": 100, "sill": 64, "nugget": 12.8})
    assert r["gamma"] == pytest.approx(48.0, abs=1e-9)
    assert r["covariance"] == pytest.approx(16.0, abs=1e-9)


def test_experimental_variogram():
    # derived from the definition in sec:geostatistics, gamma(h) = 1/2 E[(Z(x+h) - Z(x))^2]:
    # Z = 1, 3, 2, 6 at 0, 10, 20, 30 m; lag 10 m pairs differ by 2, -1, 4 -> 1/2 (4 + 1 + 16)/3 = 3.5
    r = core.call("variogram_experimental", {"x_m": [0, 10, 20, 30], "values": [1, 3, 2, 6], "lag_m": 10})
    assert r["gamma"] == pytest.approx(3.5)
    assert r["n_pairs"] == 3


@pytest.mark.parametrize("x0,est,sd", [
    # Ch 6, fig:kriging-simulation, plotted data kriging-simulation.csv (columns kriged, kriging_sd)
    (300, 46.6849, 7.3043),
    (820, 49.7713, 7.97487),
    (0, 50.7534, 7.21499),
    (1000, 49.8646, 7.21499),
])
def test_simple_kriging_figure(x0, est, sd):
    r = core.call("kriging_point", {**SK, "x0_m": x0})
    assert r["estimate"] == pytest.approx(est, abs=2e-3)
    assert r["kriging_sd"] == pytest.approx(sd, abs=2e-3)


def test_kriging_honours_data():
    # Ch 6, sec:geostatistics: kriging honours the data at the observation points (csv: x = 60, sd 0)
    r = core.call("kriging_point", {**SK, "x0_m": 60})
    assert r["estimate"] == pytest.approx(51.744, abs=1e-6)
    assert r["kriging_sd"] == pytest.approx(0.0, abs=1e-6)
    r = core.call("kriging_point", {"x_m": BH_X, "values": BH_GSI, "range_m": 150, "sill": 64, "x0_m": 520})
    assert r["estimate"] == pytest.approx(60.1291, abs=1e-6)


def test_ordinary_kriging_hand():
    # NOT a book value: the chapter prints the variogram (sec:geostatistics) but no kriging system, and its one
    # example (fig:kriging-simulation) is simple kriging. Derived by hand from the standard ordinary-kriging
    # system [Gamma 1; 1' 0][w; mu] = [gamma_0; 1], variance w'gamma_0 + mu, with the book's spherical variogram:
    # boreholes at 0 and 100 m (40, 60), point at 50 m, spherical a = 150 m, sill 64:
    # gamma(50) = 64(0.5 - 0.5/27) = 30.815, gamma(100) = 64(1 - 4/27) = 54.519; w = 0.5 each,
    # mu = 30.815 - 0.5 x 54.519 = 3.556, variance = 30.815 + 3.556 = 34.370
    r = core.call("kriging_point", {"x_m": [0, 100], "values": [40, 60], "x0_m": 50, "range_m": 150, "sill": 64})
    assert r["estimate"] == pytest.approx(50.0)
    assert r["weights"] == pytest.approx([0.5, 0.5])
    assert r["kriging_variance"] == pytest.approx(34.370, abs=1e-3)


def test_ordinary_kriging_reverts_to_mean():
    # Ch 6, sec:geostatistics: away from the data the estimate reverts toward the mean (printed in words). The
    # numbers are NOT printed: derived from the standard ordinary-kriging system (not in the chapter): beyond the
    # range of all n data the weights are 1/n, the estimate is the data mean and the variance sill (1 + 1/n)
    r = core.call("kriging_point", {"x_m": [0, 400, 800], "values": [40, 50, 66], "x0_m": 200,
                                    "y_m": [0, 0, 0], "y0_m": 300, "range_m": 150, "sill": 64})
    assert r["estimate"] == pytest.approx(52.0)
    assert r["kriging_variance"] == pytest.approx(64 * (1 + 1 / 3))


@pytest.mark.parametrize("sd,cls", [
    # Ch 6, fig:contact-probability caption: high (< 1 m), moderate or low (> 3 m) confidence
    (0.5, "high"), (2.0, "moderate"), (3.26, "low"),
])
def test_confidence_class(sd, cls):
    assert core.call("geomodel_confidence_class", {"sd_m": sd})["confidence_class"] == cls
    assert core.call("geomodel_contact_probability", {"contact_z_m": -17, "sd_m": sd,
                                                      "level_z_m": -17})["confidence_class"] == cls


def test_contact_probability():
    # Ch 6, fig:contact-probability: the heavy (kriged) line is the median, P = 0.5 on it; the dashed lines are the
    # 5 and 95 per cent levels. Derived for a Gaussian contact (the figure's simulations): 1.645 s either side.
    # csv contact-probability.csv at x = 500 m: kriged -13.4076 m, sd 3.25973 m
    mu, s = -13.4076, 3.25973
    r = core.call("geomodel_contact_probability", {"contact_z_m": mu, "sd_m": s, "level_z_m": mu})
    assert r["p_contact_above"] == pytest.approx(0.5)
    r = core.call("geomodel_contact_probability", {"contact_z_m": mu, "sd_m": s, "level_z_m": mu - 1.645 * s})
    assert r["p_contact_above"] == pytest.approx(0.95, abs=1e-3)
    assert r["p_rock_at_level"] == pytest.approx(0.95, abs=1e-3)
    assert r["z_p95_m"] == pytest.approx(mu - 1.645 * s, abs=1e-3)
    # at a borehole (csv x = 40 m: sd 0) the contact is known; the note warns that a missing sd is not zero
    r = core.call("geomodel_contact_probability", {"contact_z_m": -16, "sd_m": 0, "level_z_m": -17})
    assert r["p_contact_above"] == 1.0
    assert any("missing sd is not zero" in n for n in r["notes"])


def test_support_scale():
    # Ch 6, fig:support-scale (support-scale.csv) and caption: point measurements are one to two orders of
    # magnitude finer than the decisions they inform; TBM advance (1-2 m) matches construction control (0.5-3 m).
    # (Against route selection, 500-10000 m, core is about 4.5 orders finer: a book wording issue, not tested.)
    r = core.call("geomodel_support_scale", {"source": "borehole_core", "decision": "construction_control"})
    assert (r["source_lo_m"], r["source_hi_m"], r["decision_lo_m"], r["decision_hi_m"]) == (0.05, 0.1, 0.5, 3.0)
    assert 1.0 <= r["orders_finer"] <= 2.0
    assert r["relation"] == "finer"
    assert r["matching_sources"] == ["tbm_advance"]
    r = core.call("geomodel_support_scale", {"source": "laboratory_specimen", "decision": "reference_design"})
    assert 1.0 <= r["orders_finer"] <= 2.0


def test_model_types():
    # Ch 6, sec:model-types: the hydrogeological model adds aquifers, aquitards, heads and boundaries
    r = core.call("geomodel_model_types", {})
    assert set(r["models"]) == {"geological", "hydrogeological", "ground", "design"}
    assert "aquifers" in r["models"]["hydrogeological"]
    assert "meshed" in core.call("geomodel_model_types", {"model": "design"})["models"]["design"]


def test_refusals():
    with pytest.raises(core.ToolError, match="nugget"):
        core.call("variogram_model", {"h_m": 50, "range_m": 100, "sill": 1, "nugget": 20})
    with pytest.raises(core.ToolError, match="domain"):
        core.call("kriging_point", {"x_m": [0, 50, 100], "values": [30, 32, 60], "x0_m": 75, "range_m": 150,
                                    "sill": 64, "domains": ["weathered", "weathered", "fresh"]})
    with pytest.raises(core.ToolError, match="known mean"):
        core.call("kriging_point", {"x_m": BH_X, "values": BH_GSI, "x0_m": 300, "range_m": 150, "sill": 64,
                                    "method": "simple"})
    with pytest.raises(core.ToolError, match="same location"):
        core.call("kriging_point", {"x_m": [0, 0, 100], "values": [40, 45, 60], "x0_m": 50, "range_m": 150,
                                    "sill": 64})
    with pytest.raises(core.ToolError, match="entries"):
        core.call("kriging_point", {"x_m": [0, 100], "values": [40, 45, 60], "x0_m": 50, "range_m": 150,
                                    "sill": 64})
    with pytest.raises(core.ToolError, match="y0_m"):
        core.call("kriging_point", {"x_m": [0, 100], "values": [40, 60], "y_m": [0, 0], "x0_m": 50,
                                    "range_m": 150, "sill": 64})
    # the sill is required for kriging: a silent normalised sill of 1 would give the kriging sd in units of sd
    with pytest.raises(core.ToolError, match="sill"):
        core.call("kriging_point", {"x_m": [0, 100], "values": [40, 60], "x0_m": 50, "range_m": 150})
    with pytest.raises(core.ToolError, match="no pair"):
        core.call("variogram_experimental", {"x_m": [0, 10, 20], "values": [1, 2, 3], "lag_m": 100})
    with pytest.raises(core.ToolError, match="range_m"):
        core.call("variogram_model", {"h_m": 50, "range_m": 0})


def test_duplicate_same_value_merged():
    r = core.call("kriging_point", {"x_m": [0, 0, 100], "values": [40, 40, 60], "x0_m": 50, "range_m": 150,
                                    "sill": 64})
    assert r["estimate"] == pytest.approx(50.0)
    assert math.isclose(r["sum_weights"], 1.0)


def test_experimental_variogram_half_open_lag():
    # derived from the definition in sec:geostatistics: with a common tolerance of 5 m (half a 10 m lag spacing) the
    # classes (5, 15] and (15, 25] do not overlap, so a pair at exactly 15 m belongs to the 10 m class only.
    # Z = 0, 2 at 0 and 15 m: lag 10 m gives 1/2 x 4 = 2; lag 20 m has no pair
    r = core.call("variogram_experimental", {"x_m": [0, 15], "values": [0, 2], "lag_m": 10, "tolerance_m": 5})
    assert r["gamma"] == pytest.approx(2.0)
    with pytest.raises(core.ToolError, match="no pair"):
        core.call("variogram_experimental", {"x_m": [0, 15], "values": [0, 2], "lag_m": 20, "tolerance_m": 5})


SIM = dict(x_m=BH_X, values=BH_GSI, mean_value=50, range_m=150, sill=64, x_start_m=0, x_end_m=1000, step_m=2,
           n_realisations=2000, seed=1)


def test_conditional_simulation_matches_kriging_figure():
    # Ch 6, fig:kriging-simulation (kriging-simulation.csv, 0-1000 m at 2 m): the ensemble is centred on the kriged
    # estimate with the kriging sd. csv at x = 300 m: kriged 46.6849, kriging_sd 7.3043; the kriged field's sd along
    # the alignment (std of the csv column 'kriged') is 3.4415. Monte Carlo tolerance for 2000 realisations.
    r = core.call("kriging_conditional_simulation", {**SIM, "x0_m": 300})
    assert r["n_grid"] == 501
    assert r["x0_kriged"] == pytest.approx(46.6849, abs=2e-3)
    assert r["x0_kriging_sd"] == pytest.approx(7.3043, abs=2e-3)
    assert r["x0_sim_mean"] == pytest.approx(46.6849, abs=0.6)
    assert r["x0_sim_sd"] == pytest.approx(7.3043, abs=0.5)
    assert r["kriged_field_sd"] == pytest.approx(3.4415, abs=2e-3)
    # caption: the kriged estimate has about half the variability of the field; each realisation reproduces it
    assert 0.4 <= r["variability_ratio"] <= 0.65
    # the kriged minimum (a borehole value, csv min of 'kriged' 43.8436) is not the weakest ground the
    # realisations contain: the smoothed field has removed the extremes (sec:geostatistics)
    assert r["kriged_min"] == pytest.approx(43.8436, abs=1e-3)
    assert r["reach_min_p50"] < r["kriged_min"]


def test_conditional_simulation_honours_data():
    # Ch 6, sec:geostatistics: each realisation honours the data at the observation points (csv x = 60 m: sd 0)
    r = core.call("kriging_conditional_simulation", {**SIM, "x0_m": 60, "threshold": 35})
    assert r["x0_sim_mean"] == pytest.approx(51.744, abs=1e-5)
    assert r["x0_sim_sd"] == pytest.approx(0.0, abs=1e-5)
    assert r["p_x0_below_threshold"] == 0.0


def test_conditional_simulation_refusals():
    with pytest.raises(core.ToolError, match="domain"):
        core.call("kriging_conditional_simulation", {**SIM, "x_m": [0, 50], "values": [30, 60],
                                                     "domains": ["weathered", "fresh"]})
    with pytest.raises(core.ToolError, match="x_end_m"):
        core.call("kriging_conditional_simulation", {**SIM, "x_start_m": 500, "x_end_m": 400})
    with pytest.raises(core.ToolError, match="grid points"):
        core.call("kriging_conditional_simulation", {**SIM, "step_m": 0.5})
    with pytest.raises(core.ToolError, match="outside the reach"):
        core.call("kriging_conditional_simulation", {**SIM, "x0_m": 1200})
    with pytest.raises(core.ToolError, match="share a chainage"):
        core.call("kriging_conditional_simulation", {**SIM, "x_m": [0, 0], "values": [40, 45]})
