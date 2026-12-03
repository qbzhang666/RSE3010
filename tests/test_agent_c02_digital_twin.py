"""Chapter 2 tools of the book agent against the book's printed values and statements.

Chapter 2 is a judgement chapter and prints few numbers. Each golden value cites where the book prints it, or the
printed definition or rule it is derived from by hand. Line numbers refer to
`Underground Design and Construction Book/chapters/c02-digital-twin.tex` (Ch 2) and `c26-movement-monitoring.tex`
(Ch 26). The demonstrator figures (ch02/twin-*.png) are not used.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402


def _maturity(model, data, forecast, recommend):
    return core.call("twin_maturity_level", {"has_structured_asset_model": model, "ingests_measured_data": data,
                                             "forecasts": forecast, "recommends_interventions": recommend})


# ---------------------------------------------------------------------------
# Model contents: Ch 2, sec:model-contents
# ---------------------------------------------------------------------------

_CONTENT_KEYS = ["function_and_interfaces", "geometry_and_structure", "ground_data_and_uncertainty",
                 "construction_method", "quantities_and_carbon", "condition_records"]


def test_model_contents_six_groups():
    # Ch 2, sec:model-contents, l.70-89: six listed groups; "Omitting any one of them breaks a link in the chain"
    r = core.call("twin_model_contents_check", {k: True for k in _CONTENT_KEYS})
    assert r["complete"] is True and r["n_missing"] == 0
    r = core.call("twin_model_contents_check", {**{k: True for k in _CONTENT_KEYS}, "quantities_and_carbon": False})
    assert r["complete"] is False and r["n_missing"] == 1
    # l.86-87: the fifth and sixth make carbon assessment and asset management possible without separate gathering
    assert any("carbon assessment" in s for s in r["notes"])
    r = core.call("twin_model_contents_check", {k: False for k in _CONTENT_KEYS})
    assert r["n_missing"] == 6


# ---------------------------------------------------------------------------
# Maturity: Ch 2, sec:twin-maturity and fig:dt-maturity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flags,level,n", [
    # Ch 2, sec:twin-maturity, l.226-245: the four levels, each requiring the one before it (fig:dt-maturity)
    ((True, False, False, False), "descriptive", 1),
    ((True, True, False, False), "reflective", 2),
    ((True, True, True, False), "predictive", 3),
    ((True, True, True, True), "prescriptive", 4),
])
def test_maturity_levels(flags, level, n):
    r = _maturity(*flags)
    assert r["level"] == level and r["level_number"] == n
    assert r["has_feedback_loop"] == (n >= 2)     # l.224-225: the feedback loop separates model and twin


def test_predictive_without_reflective_is_a_simulation():
    # Ch 2, sec:twin-maturity, l.248-250: "A predictive model built without a reflective layer is a simulation
    # rather than a twin"; each level requires the one before it (l.245), so only the descriptive level is reached
    r = _maturity(True, False, True, True)
    assert r["level"] == "descriptive"
    assert r["simulation_not_twin"] is True
    assert any("each level requires" in s for s in r["notes"])


def test_maturity_questions():
    # Ch 2, sec:twin-maturity, l.229-241: the question each level answers
    assert _maturity(True, False, False, False)["question"] == "What is the asset?"
    assert _maturity(True, True, True, True)["question"] == "What should be done?"
    assert _maturity(False, True, True, True)["level"] == "none"


# ---------------------------------------------------------------------------
# Validation split: Ch 2, sec:ml-validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("app,unit", [
    # Ch 2, sec:ml-validation, l.326-330: whole boreholes for a lithology classifier, whole drives or machines for
    # a model on tunnelling machine data, whole projects where the claim is that the model transfers.
    # new_machine -> machine is a derived reading: a model trained on one machine encodes it (sec:analytics,
    # l.277-279), so the unit of future application for a different machine is the machine.
    ("new_borehole", "borehole"), ("new_drive", "drive"), ("new_machine", "machine"), ("new_project", "project"),
])
def test_split_unit(app, unit):
    assert core.call("twin_validation_split", {"application": app})["required_unit"] == unit


def test_sample_split_leaks():
    # Ch 2, sec:ml-validation, l.330-332: splitting at the sample inflates reported accuracy
    r = core.call("twin_validation_split", {"application": "new_borehole", "split_unit": "sample", "n_units": 12})
    assert r["split_ok"] is False
    r = core.call("twin_validation_split", {"application": "new_borehole", "split_unit": "borehole", "n_units": 12})
    assert r["split_ok"] is True
    # l.328-329: "whole drives or machines" for tunnelling machine data: a machine split is valid for a new drive
    r = core.call("twin_validation_split", {"application": "new_drive", "split_unit": "machine"})
    assert r["split_ok"] is True
    # derived reading (l.277-279, a model trained on one machine encodes it): a drive split can put drives of the
    # same machine in training and test, so it does not demonstrate performance on a different machine
    r = core.call("twin_validation_split", {"application": "new_machine", "split_unit": "drive"})
    assert r["split_ok"] is False
    # l.329-330: a transfer claim needs whole projects
    r = core.call("twin_validation_split", {"application": "new_project", "split_unit": "machine"})
    assert r["split_ok"] is False


# ---------------------------------------------------------------------------
# Class metrics: Ch 2, sec:ml-validation
# ---------------------------------------------------------------------------

def test_nineteen_in_twenty():
    # Ch 2, sec:ml-validation, l.350-352: a model that never predicts fault gouge "can still be right nineteen
    # times in twenty"; recall (printed definition, l.355-357) on gouge is then 0
    r = core.call("twin_class_metrics", {"confusion": [[19, 0], [1, 0]], "class_index": 1})
    assert r["overall_accuracy"] == pytest.approx(19 / 20)
    assert r["recall"] == pytest.approx(0.0)
    assert r["precision"] is None
    assert any("never predicts" in s for s in r["notes"])


def test_recall_and_transpose():
    # derived from the definition of recall printed in Ch 2, sec:ml-validation, l.355-357 (the proportion of the
    # cases truly belonging to the class that the model finds): 8 gouge cases, 4 found, recall 0.5; accuracy 96/112
    actual_rows = [[80, 6, 0], [5, 12, 1], [2, 2, 4]]
    r = core.call("twin_class_metrics", {"confusion": actual_rows, "class_index": 2})
    assert r["recall"] == pytest.approx(0.5)
    assert r["overall_accuracy"] == pytest.approx(96 / 112)
    assert r["precision"] == pytest.approx(0.8)
    pred_rows = [list(c) for c in zip(*actual_rows)]
    r2 = core.call("twin_class_metrics", {"confusion": pred_rows, "class_index": 2, "rows_are": "predicted"})
    assert r2["recall"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Attribution: Ch 2, sec:forward-backward, fig:movement-attribution; Ch 26, sec:surface-remote
# ---------------------------------------------------------------------------
# The rule is printed in words (Ch 2 l.195-201) and as a difference in Ch 26 sec:surface-remote l.437-441: "the
# movement the works caused is the difference between what the record shows during construction and what the
# ground was already doing", with the record "a rate measured against a reference frame over an archive period"
# (l.437-438; fig:remote-baseline caption, "the archive period the baseline was fitted over"). The book prints no
# number for it: the inputs below (14 mm over 7 years, 9 mm, 5 mm) are illustrative, with the windows of
# fig:movement-attribution (seven years before construction, first year of construction), and the expected values
# are derived by hand from that difference.

def test_attribution_trend_removed():
    # derived: 14 mm over 7 years = 2 mm/yr; 9 mm in the first year; contribution 9 - 2 = 7 mm
    r = core.call("twin_movement_attribution", {"pre_movement_mm": 14, "pre_years": 7, "during_years": 1,
                                                "during_movement_mm": 9})
    assert r["trend_mm_per_yr"] == pytest.approx(2.0)
    assert r["construction_contribution_mm"] == pytest.approx(7.0)
    # the same building on the cumulative axes of fig:movement-attribution: 14 mm before, 23 mm at the end
    r = core.call("twin_movement_attribution", {"pre_movement_mm": 14, "pre_years": 7, "during_years": 1,
                                                "cumulative_end_mm": 23})
    assert r["during_movement_mm"] == pytest.approx(9.0)
    assert r["construction_contribution_mm"] == pytest.approx(7.0)


def test_one_to_one_line():
    # Ch 2, fig:movement-attribution caption, l.213-214: "A building on the 1:1 line has not moved during
    # construction". Derived from Ch 26 l.438-441: during (0) minus the trend over the window (2 mm) = -2 mm, which
    # has the opposite sign to the trend and is flagged
    r = core.call("twin_movement_attribution", {"pre_movement_mm": 14, "pre_years": 7, "during_years": 1,
                                                "cumulative_end_mm": 14})
    assert r["on_one_to_one_line"] is True
    assert r["during_movement_mm"] == pytest.approx(0.0)
    assert r["construction_contribution_mm"] == pytest.approx(-2.0)
    assert any("opposite sign" in s for s in r["notes"])


def test_attribution_window_in_years():
    # derived as above: 6-month window, 0.5 x 2 mm/yr = 1 mm of trend, 5 - 1 = 4 mm
    r = core.call("twin_movement_attribution", {"pre_movement_mm": 14, "pre_years": 7, "during_years": 0.5,
                                                "during_movement_mm": 5})
    assert r["construction_contribution_mm"] == pytest.approx(4.0)
    assert not any("opposite sign" in s for s in r["notes"])


# ---------------------------------------------------------------------------
# Drift: Ch 2, sec:ml-drift
# ---------------------------------------------------------------------------

_DRIFT_KEYS = ["input_distribution_monitored", "realised_error_monitored", "predictions_logged_with_timestamps",
               "retraining_trigger_agreed", "retraining_authority_named", "retraining_validation_defined",
               "retraining_recorded"]


def test_drift_governance():
    # Ch 2, sec:ml-drift, l.377-392: input distribution and realised error watched; predictions logged with
    # timestamps; retraining trigger, authorisation and validation agreed in advance; unrecorded retraining is the
    # worst arrangement. Seven requirements, counted from those sentences.
    r = core.call("twin_drift_governance_check", {k: True for k in _DRIFT_KEYS})
    assert r["complete"] is True and r["n_missing"] == 0
    r = core.call("twin_drift_governance_check", {**{k: True for k in _DRIFT_KEYS},
                                                  "predictions_logged_with_timestamps": False,
                                                  "retraining_recorded": False})
    assert r["n_missing"] == 2
    assert any("cannot be scored later" in s for s in r["notes"])        # l.384-386
    assert any("cannot be reconstructed" in s for s in r["notes"])       # l.390-392


# ---------------------------------------------------------------------------
# Submission: Ch 2, sec:ml-submission
# ---------------------------------------------------------------------------

def test_submission_six_items():
    # Ch 2, sec:ml-submission, l.400-411: six items; the accepting individual cannot be the model or its supplier
    full = dict(training_data_provenance=True, predicted_quantity_stated=True,
                validation_protocol_with_split_unit=True, consequential_class_performance=True,
                domain_of_validity=True)
    r = core.call("twin_submission_check", {**full, "accepted_by": "named_engineer"})
    assert r["complete"] is True and r["n_missing"] == 0
    r = core.call("twin_submission_check", {**full, "consequential_class_performance": False,
                                            "domain_of_validity": False, "accepted_by": "supplier"})
    assert r["complete"] is False and r["n_missing"] == 3
    r = core.call("twin_submission_check", {**{k: False for k in full}, "accepted_by": "none"})
    assert r["n_missing"] == 6


# ---------------------------------------------------------------------------
# Generative output: Ch 2, sec:generative-methods
# ---------------------------------------------------------------------------

def test_generative_output():
    # Ch 2, sec:generative-methods, l.452-458: traceable, attributable, reproducible; a conclusion the engineer
    # cannot independently justify does not satisfy those conditions
    keys = ["traceable_to_checkable_source", "attributable_to_accepting_person", "reproducible",
            "independently_justified"]
    r = core.call("twin_generative_output_check", {k: True for k in keys})
    assert r["usable_in_design"] is True
    r = core.call("twin_generative_output_check", {**{k: True for k in keys}, "independently_justified": False})
    assert r["usable_in_design"] is False and r["n_missing"] == 1


# ---------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------

def test_refusals():
    # Ch 26, sec:surface-remote, l.441-442: without a pre-construction archive "that difference cannot be formed"
    with pytest.raises(core.ToolError, match="no pre-construction record"):
        core.call("twin_movement_attribution", {"pre_movement_mm": 0, "pre_years": 0, "during_years": 1,
                                                "during_movement_mm": 9})
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("twin_movement_attribution", {"pre_movement_mm": 14, "pre_years": 7, "during_years": 1})
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("twin_movement_attribution", {"pre_movement_mm": 14, "pre_years": 7, "during_years": 1,
                                                "during_movement_mm": 9, "cumulative_end_mm": 23})
    # Ch 2, sec:ml-validation, l.320-330: validation needs a withheld unit of future application
    with pytest.raises(core.ToolError, match="cannot be demonstrated"):
        core.call("twin_validation_split", {"application": "new_borehole", "n_units": 1})
    # l.326-330 pairs units with data: boreholes for core or logs, drives or machines for machine data
    with pytest.raises(core.ToolError, match="does not describe"):
        core.call("twin_validation_split", {"application": "new_borehole", "split_unit": "drive"})
    with pytest.raises(core.ToolError, match="does not describe"):
        core.call("twin_validation_split", {"application": "new_drive", "split_unit": "borehole"})
    with pytest.raises(core.ToolError, match="undefined"):
        core.call("twin_class_metrics", {"confusion": [[20, 0], [0, 0]], "class_index": 1})
    with pytest.raises(core.ToolError, match="square"):
        core.call("twin_class_metrics", {"confusion": [[19, 0, 1], [1, 0]], "class_index": 1})
    with pytest.raises(core.ToolError, match="outside"):
        core.call("twin_class_metrics", {"confusion": [[19, 0], [1, 0]], "class_index": 2})
    with pytest.raises(core.ToolError, match="during_years"):
        core.call("twin_movement_attribution", {"pre_movement_mm": 14, "pre_years": 7, "during_years": 0,
                                                "during_movement_mm": 9})
