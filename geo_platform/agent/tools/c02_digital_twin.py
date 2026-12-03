"""Chapter 2: digital engineering and the lifecycle digital twin.

A judgement chapter. The tools return what the chapter teaches as checkable outcomes: the content groups a lifecycle
model must integrate, the maturity level a described twin reaches, the unit a validation split must be made at, the
class metrics a reviewer can act on, the operating model a deployed data-driven model needs, the six items a
data-driven submission must contain, the conditions on generative output used in design, and one small
calculation: the attribution of observed movement to the works once the movement already under way has been
removed. Chapter 2 states that rule in words (sec:forward-backward); Chapter 26 (sec:surface-remote) states it as
the difference between what the radar record shows during construction and what the ground was already doing,
with the record read as a rate over an archive period. None of the figure scripts of Chapter 2 computes a number
these tools reproduce; the demonstrator figures (ch02/twin-*.png) are deliberately not used.
"""

from __future__ import annotations

from ..core import ToolError, tool


def _checklist(items, values):
    missing = [d for k, d in items if not values[k]]
    return {"complete": not missing, "n_missing": len(missing), "missing_items": missing}


# ---------------------------------------------------------------------------
# What a lifecycle model integrates (sec:model-contents)
# ---------------------------------------------------------------------------

_CONTENTS = [
    ("function_and_interfaces", "infrastructure function and system interfaces"),
    ("geometry_and_structure", "alignment, geometry, lining, support, shafts, stations and fit-out"),
    ("ground_data_and_uncertainty", "borehole data, geological interpretation, hydrogeological units, design "
                                    "parameters and their uncertainty"),
    ("construction_method", "construction method, sequence, support timing, machine performance and haulage "
                            "assumptions"),
    ("quantities_and_carbon", "quantities, carbon factors, energy factors and the declared system boundary"),
    ("condition_records", "monitoring, inspection, condition, damage and maintenance records"),
]


@tool("twin_model_contents_check", chapters="2", book_ref="sec:model-contents",
      summary="Check a lifecycle asset model against the six content groups it must integrate",
      params={k: {"type": "boolean", "description": f"the model holds: {d}"} for k, d in _CONTENTS},
      returns={"complete": "true if all six groups are present", "n_missing": "number of missing groups (0-6)",
               "missing_items": "the missing groups"})
def twin_model_contents_check(function_and_interfaces, geometry_and_structure, ground_data_and_uncertainty,
                              construction_method, quantities_and_carbon, condition_records):
    """A model that serves the whole lifecycle integrates, in one structure, six groups (Chapter 2): function and
    interfaces; geometry and structure; ground data with its uncertainty; construction method and sequence;
    quantities, carbon and energy factors with the system boundary; monitoring, inspection, condition and
    maintenance records. Omitting any one breaks a link in the chain that carries a decision back to its evidence."""
    out = _checklist(_CONTENTS, locals())
    notes = []
    if not quantities_and_carbon:
        notes.append("without quantities and carbon factors, carbon assessment needs a separate data-gathering "
                     "exercise")
    if not condition_records:
        notes.append("without monitoring and condition records, asset management needs a separate data-gathering "
                     "exercise, and the model cannot become reflective")
    return {**out, "notes": notes}


# ---------------------------------------------------------------------------
# Twin maturity (sec:twin-maturity)
# ---------------------------------------------------------------------------

_LEVELS = [
    ("none", "no structured asset model: nothing to classify yet"),
    ("descriptive", "What is the asset?"),
    ("reflective", "What is happening now?"),
    ("predictive", "What will happen next?"),
    ("prescriptive", "What should be done?"),
]
_NEXT = {
    "none": "a structured asset model of geometry, geology, systems, materials and records",
    "descriptive": "measured data: monitoring, machine data, inspection and condition observations",
    "reflective": "forecasting models (physical, statistical, machine-learning or surrogate)",
    "predictive": "decision criteria to compare interventions on risk, recovery, cost, time, carbon and service",
    "prescriptive": "none: the highest level",
}


@tool("twin_maturity_level", chapters="2", book_ref="sec:twin-maturity",
      summary="Maturity level a described digital twin reaches (descriptive, reflective, predictive, prescriptive)",
      params={
          "has_structured_asset_model": {"type": "boolean", "description": "geometry, geology, systems, materials "
                                         "and records organised in one structured asset model"},
          "ingests_measured_data": {"type": "boolean", "description": "monitoring, machine data, inspection or "
                                    "condition observations are ingested to validate the model and diagnose the "
                                    "current state (NOT design values or assumed parameters)"},
          "forecasts": {"type": "boolean", "description": "physical, statistical, machine-learning or surrogate "
                        "models forecast settlement, convergence, leakage, deterioration, damage, carbon, ..."},
          "recommends_interventions": {"type": "boolean", "description": "intervention options are compared on "
                                       "risk, recovery, cost, time, carbon and service, and a recommendation made"}},
      returns={"level": "none (no structured asset model), descriptive, reflective, predictive or prescriptive",
               "level_number": "0 (none) to 4 (prescriptive)", "question": "the question the level answers",
               "has_feedback_loop": "true from reflective upward (measured state feeds the model)",
               "simulation_not_twin": "true if it forecasts without a reflective layer",
               "next_step_adds": "what the next level adds"})
def twin_maturity_level(has_structured_asset_model, ingests_measured_data, forecasts, recommends_interventions):
    """Four levels of twin maturity (Chapter 2): descriptive (what is the asset?), reflective (what is happening
    now? measured data ingested), predictive (what will happen next? forecasting models), prescriptive (what
    should be done? interventions compared and recommended). Each level requires the one before it, so the level
    is the highest one whose predecessors are all present. A forecast built without a reflective layer is a
    simulation rather than a twin, because it forecasts from assumptions, not from the asset's measured state."""
    have = [has_structured_asset_model, ingests_measured_data, forecasts, recommends_interventions]
    n = 0
    for h in have:
        if not h:
            break
        n += 1
    name, question = _LEVELS[n]
    notes = []
    skipped = [lab for i, (lab, _) in enumerate(_LEVELS[1:]) if have[i] and i >= n]
    if skipped:
        notes.append(f"capabilities of {', '.join(skipped)} are present but not counted: each level requires "
                     f"the one before it, and '{_LEVELS[n + 1][0]}' is missing")
    simulation = forecasts and not ingests_measured_data
    if simulation:
        notes.append("forecasts without a reflective layer: a simulation rather than a twin (it forecasts from "
                     "assumptions, not from the asset's measured state)")
    if n == 1:
        notes.append("descriptive: a record; it does not change unless someone changes it")
    return {"level": name, "level_number": n, "question": question, "has_feedback_loop": n >= 2,
            "simulation_not_twin": simulation, "next_step_adds": _NEXT[name], "notes": notes}


# ---------------------------------------------------------------------------
# Validation split at the unit of future application (sec:ml-validation)
# ---------------------------------------------------------------------------

# Units are ordered only within one data family: core or log data are grouped by borehole, tunnelling machine data
# by drive and machine. A borehole split of machine records, or a drive split of core, does not describe the data.
_FAMILY_RANK = {"core": {"sample": 0, "borehole": 1, "project": 2},
                "tbm": {"sample": 0, "drive": 1, "machine": 2, "project": 3}}
_FAMILY_TEXT = {"core": "core or borehole-log data", "tbm": "tunnelling machine data"}
_APP = {"new_borehole": ("borehole", "core"), "new_drive": ("drive", "tbm"), "new_machine": ("machine", "tbm"),
        "new_project": ("project", None)}
_APP_TEXT = {"new_borehole": "a classifier applied to new boreholes (e.g. lithology from core or logs)",
             "new_drive": "a model built on tunnelling machine data applied to a new drive",
             "new_machine": "a model built on tunnelling machine data applied to a different machine",
             "new_project": "a model claimed to transfer to another project"}
_UNITS = ["sample", "borehole", "drive", "machine", "project"]


@tool("twin_validation_split", chapters="2", book_ref="sec:ml-validation",
      summary="Unit at which a data-driven model must be split for validation, and whether a proposed split leaks",
      params={
          "application": {"type": "string", "enum": list(_APP),
                          "description": "where the model will be used: new_borehole (classifier on core or logs "
                                         "of new holes), new_drive or new_machine (model on tunnelling machine "
                                         "data), new_project (claim that the model transfers)"},
          "split_unit": {"type": "string", "enum": _UNITS, "default": None,
                         "description": "the unit a proposed train/test split is made at, if one is proposed; "
                                        "'sample' = random rows, whatever hole or drive they came from"},
          "n_units": {"type": "integer", "minimum": 0, "default": None,
                      "description": "number of distinct units of future application in the data set (boreholes, "
                                     "drives, machines or projects), if known"}},
      returns={"required_unit": "the unit of future application, at which to split",
               "split_ok": "true if the proposed split is at that unit or a coarser unit of the same data; "
                           "null if none proposed",
               "reason": "why"})
def twin_validation_split(application, split_unit=None, n_units=None):
    """Validation means performance on data the model has not seen (Chapter 2). Samples from one borehole are not
    independent, so the unit of splitting must be the unit of future application: whole boreholes for a lithology
    classifier, whole drives or machines for a model on tunnelling machine data, whole projects where the claim is
    that the model transfers. A split at the sample inflates the reported accuracy. Needs at least two units of
    future application in the data, one to train on and one withheld."""
    req, fam = _APP[application]
    if n_units is not None and n_units < 2:
        raise ToolError(f"only {n_units} {req}(s) in the data: no whole {req} can be withheld, so performance on a "
                        f"new {req} cannot be demonstrated; any split inside it tests on data the model has "
                        "effectively already seen")
    if fam is not None and split_unit is not None and split_unit not in _FAMILY_RANK[fam]:
        raise ToolError(f"a split by {split_unit} does not describe {_FAMILY_TEXT[fam]}, which is grouped by "
                        f"{' and '.join(u for u in _FAMILY_RANK[fam] if u not in ('sample', 'project'))}: "
                        "state the unit the records are actually grouped by")
    notes = [f"application: {_APP_TEXT[application]}"]
    ok = None
    if split_unit is None:
        reason = f"split at whole {req}s: the unit of future application"
    elif split_unit == "sample":
        ok = False
        reason = ("split at the sample: test samples share holes or drives with the training samples, so the "
                  "reported accuracy is inflated and is not the accuracy on a new " + req)
    elif split_unit == req:
        ok = True
        reason = f"split at the {split_unit}: the unit of future application"
    else:
        rank = _FAMILY_RANK[fam] if fam is not None else {u: (1 if u == "project" else 0) for u in _UNITS}
        if rank[split_unit] < rank[req]:
            ok = False
            reason = (f"split at the {split_unit}, finer than the unit of future application ({req}): data from the "
                      f"same {req} appear in training and test")
        else:
            ok = True
            reason = (f"split at the {split_unit}, which keeps whole {req}s together: valid, a stricter test with "
                      "fewer test units")
    if application == "new_drive":
        notes.append("whole machines are also acceptable for tunnelling machine data, and stricter")
    return {"required_unit": req, "split_ok": ok, "reason": reason, "notes": notes}


# ---------------------------------------------------------------------------
# Class metrics a reviewer can act on (sec:ml-validation)
# ---------------------------------------------------------------------------


@tool("twin_class_metrics", chapters="2", book_ref="sec:ml-validation",
      summary="Overall accuracy against recall on the consequential class, from a confusion matrix",
      params={
          "confusion": {"type": "array", "minItems": 2, "maxItems": 20,
                        "items": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                        "description": "confusion matrix of counts, square; by default rows are the ACTUAL "
                                       "(logged) class and columns the PREDICTED class (see rows_are)"},
          "class_index": {"type": "integer", "minimum": 0,
                          "description": "0-based index of the consequential class (e.g. fault gouge, weak ground)"},
          "rows_are": {"type": "string", "enum": ["actual", "predicted"], "default": "actual",
                       "description": "what the rows of the matrix hold; 'predicted' if rows are the model's "
                                      "predictions and columns the logged class"}},
      returns={"overall_accuracy": "share of all cases predicted correctly (-)",
               "recall": "share of the cases truly in the class that the model finds (-)",
               "precision": "share of the predictions of the class that are right (-), null if never predicted",
               "class_share": "share of the cases truly in the class (-)",
               "recall_by_class": "recall of each class in index order (-)"})
def twin_class_metrics(confusion, class_index, rows_are="actual"):
    """Chapter 2: overall accuracy is a poor metric where classes are imbalanced, and geotechnical classes always
    are: a model that never predicts the rare consequential class can still be right nineteen times in twenty.
    Recall on a class (the share of the cases truly in it that the model finds), reported for the consequential
    classes with the confusion matrix, is what a reviewer can act on. Rows are the actual class unless rows_are =
    'predicted'."""
    n = len(confusion)
    if any(len(r) != n for r in confusion):
        raise ToolError("the confusion matrix must be square: one row and one column per class")
    m = confusion if rows_are == "actual" else [[confusion[j][i] for j in range(n)] for i in range(n)]
    if class_index >= n:
        raise ToolError(f"class_index {class_index} is outside the {n} classes of the matrix")
    total = sum(sum(r) for r in m)
    if total == 0:
        raise ToolError("the confusion matrix holds no cases")
    actual = [sum(r) for r in m]
    if actual[class_index] == 0:
        raise ToolError("no case of the consequential class in the test data: its recall is undefined, and the "
                        "model has not been tested on the class that governs the design")
    predicted = [sum(m[i][j] for i in range(n)) for j in range(n)]
    correct = sum(m[i][i] for i in range(n))
    k = class_index
    notes = []
    if predicted[k] == 0:
        notes.append("the model never predicts the consequential class")
    share = actual[k] / total
    acc = correct / total
    rec = m[k][k] / actual[k]
    if rec < acc:
        notes.append("recall on the consequential class is below the overall accuracy: the overall figure "
                     "overstates performance on the class that matters")
    return {"overall_accuracy": acc, "recall": rec,
            "precision": m[k][k] / predicted[k] if predicted[k] else None, "class_share": share,
            "recall_by_class": [m[i][i] / actual[i] if actual[i] else None for i in range(n)],
            "notes": notes}


# ---------------------------------------------------------------------------
# Attribution of movement to the works (sec:forward-backward; Ch 26 sec:surface-remote)
# ---------------------------------------------------------------------------


@tool("twin_movement_attribution", chapters="2", book_ref="sec:forward-backward",
      summary="Movement attributable to the works: movement during construction minus the pre-construction trend",
      params={
          "pre_movement_mm": {"type": "number", "description": "cumulative movement over the pre-construction "
                              "record (mm); same sign convention as the other movements"},
          "pre_years": {"type": "number", "minimum": 0, "description": "length of the pre-construction record "
                        "the trend is fitted over (YEARS, not months); 0 if there is none"},
          "during_years": {"type": "number", "exclusiveMinimum": 0, "description": "length of the construction "
                           "window over which the movement is read (YEARS, not months)"},
          "during_movement_mm": {"type": "number", "default": None, "description": "movement WITHIN the "
                                 "construction window only (mm); give this or cumulative_end_mm, not both"},
          "cumulative_end_mm": {"type": "number", "default": None, "description": "cumulative movement from the "
                                "START of the pre-construction record to the end of the construction window (mm), "
                                "as on a cumulative plot; give this or during_movement_mm, not both"}},
      returns={"during_movement_mm": "movement within the construction window (mm)",
               "trend_mm_per_yr": "pre-construction rate (mm/year)",
               "trend_over_window_mm": "movement the ground would have made anyway over the window (mm)",
               "construction_contribution_mm": "movement attributable to the works (mm)",
               "on_one_to_one_line": "true if the asset did not move during construction"})
def twin_movement_attribution(pre_movement_mm, pre_years, during_years, during_movement_mm=None,
                              cumulative_end_mm=None):
    """Attribution as the first step of backward updating (Chapter 2 in words; Chapter 26 as a difference). Ground
    moves for reasons unrelated to the works (abstraction, consolidation, shrink and swell), so the movement the
    works caused is the movement during construction minus what the ground was already doing: contribution =
    during - (pre-construction rate x window), the record read as a constant rate over its archive period. Without
    a pre-construction record the difference cannot be formed. Units: mm and years."""
    if (during_movement_mm is None) == (cumulative_end_mm is None):
        raise ToolError("give exactly one of during_movement_mm (movement within the construction window) and "
                        "cumulative_end_mm (cumulative from the start of the pre-construction record)")
    if pre_years == 0:
        raise ToolError("no pre-construction record: the movement already under way cannot be removed, so the "
                        "construction contribution cannot be formed; attributing all observed movement to the "
                        "works is the default the method exists to avoid")
    during = during_movement_mm if during_movement_mm is not None else cumulative_end_mm - pre_movement_mm
    rate = pre_movement_mm / pre_years
    trend = rate * during_years
    contrib = during - trend
    notes = ["pre-construction trend taken as a constant rate over the archive period; the result is conditional "
             "on that period"]
    if pre_years < 1:
        notes.append("tool heuristic: a record shorter than a year may not average out seasonal shrink and swell")
    if during_years > pre_years:
        notes.append("the trend is extrapolated over a window longer than the record it was fitted on")
    if rate * contrib < 0:
        notes.append("the construction contribution has the opposite sign to the pre-construction trend: either "
                     "the movement already under way stopped or reversed during construction, or the constant-rate "
                     "trend does not hold over the window; check before attributing it to the works")
    return {"during_movement_mm": during, "trend_mm_per_yr": rate, "trend_over_window_mm": trend,
            "construction_contribution_mm": contrib, "on_one_to_one_line": abs(during) < 1e-9, "notes": notes}


# ---------------------------------------------------------------------------
# Drift and the operating model (sec:ml-drift)
# ---------------------------------------------------------------------------

_DRIFT = [
    ("input_distribution_monitored", "input distribution compared continuously with the training data"),
    ("realised_error_monitored", "realised error scored wherever an observation reveals the true value"),
    ("predictions_logged_with_timestamps", "predictions logged with their timestamps"),
    ("retraining_trigger_agreed", "retraining trigger (the degradation that prompts it) agreed in advance"),
    ("retraining_authority_named", "who authorises retraining, agreed in advance"),
    ("retraining_validation_defined", "how a retrained model is validated before it replaces the one in service"),
    ("retraining_recorded", "retraining recorded, so the model behind a past decision can be reconstructed"),
]


@tool("twin_drift_governance_check", chapters="2", book_ref="sec:ml-drift",
      summary="Check the operating model of a deployed data-driven model: drift monitoring and retraining control",
      params={k: {"type": "boolean", "description": d} for k, d in _DRIFT},
      returns={"complete": "true if every requirement is met", "n_missing": "number of requirements not met",
               "missing_items": "the requirements not met"})
def twin_drift_governance_check(input_distribution_monitored, realised_error_monitored,
                                predictions_logged_with_timestamps, retraining_trigger_agreed,
                                retraining_authority_named, retraining_validation_defined, retraining_recorded):
    """A model embedded in a twin decays as its inputs shift and keeps returning confident predictions (Chapter 2).
    Monitoring the model is separate from monitoring the asset: watch the input distribution and the realised
    error, log predictions with timestamps, and agree in advance the retraining trigger, who authorises it and how
    the retrained model is validated. Unrecorded retraining is the worst arrangement."""
    out = _checklist(_DRIFT, locals())
    notes = []
    if not predictions_logged_with_timestamps:
        notes.append("a prediction not recorded cannot be scored later, so realised error cannot be measured")
    if not retraining_recorded:
        notes.append("unrecorded retraining: the model behind a past decision cannot be reconstructed, so the "
                     "decision cannot be defended")
    return {**out, "notes": notes}


# ---------------------------------------------------------------------------
# What a submission must contain (sec:ml-submission)
# ---------------------------------------------------------------------------

_ITEMS = [
    ("training_data_provenance", "training data and its provenance (projects, machines, formations)"),
    ("predicted_quantity_stated", "quantity predicted, distinguished from the quantity of interest"),
    ("validation_protocol_with_split_unit", "validation protocol, stating the splitting unit"),
    ("consequential_class_performance", "performance on consequential classes rather than overall"),
    ("domain_of_validity", "domain of validity and behaviour outside it"),
]
_ACCEPTORS = ["named_engineer", "model", "supplier", "none"]


@tool("twin_submission_check", chapters="2", book_ref="sec:ml-submission",
      summary="Check a data-driven submission against the six items the chapter requires",
      params={
          **{k: {"type": "boolean", "description": d} for k, d in _ITEMS},
          "accepted_by": {"type": "string", "enum": _ACCEPTORS,
                          "description": "who accepts the result: a named individual engineer, the model itself, "
                                         "the model's supplier, or nobody named"}},
      returns={"complete": "true if all six items are present", "n_missing": "number of missing items (0-6)",
               "missing_items": "the missing items"})
def twin_submission_check(training_data_provenance, predicted_quantity_stated, validation_protocol_with_split_unit,
                          consequential_class_performance, domain_of_validity, accepted_by):
    """Six items a reviewer needs before accepting a data-driven result (Chapter 2): training data and provenance;
    the quantity predicted, distinguished from the quantity of interest; the validation protocol with its
    splitting unit; performance on consequential classes, not overall; the domain of validity; and the named
    individual who accepts the result, who cannot be the model or its supplier. A missing item is treated as a
    numerical analysis submitted without its boundary conditions."""
    a = locals()
    missing = [d for k, d in _ITEMS if not a[k]]
    if accepted_by != "named_engineer":
        missing.append("named individual who accepts the result (not the model or its supplier)")
    notes = []
    if accepted_by in ("model", "supplier"):
        notes.append(f"accepted by the {accepted_by}: accountability does not transfer to the model or its supplier")
    return {"complete": not missing, "n_missing": len(missing), "missing_items": missing, "notes": notes}


# ---------------------------------------------------------------------------
# Generative output used in design (sec:generative-methods)
# ---------------------------------------------------------------------------

_GEN = [
    ("traceable_to_checkable_source", "traceable to a source that can be checked"),
    ("attributable_to_accepting_person", "attributable to a person who accepts it"),
    ("reproducible", "reproducible well enough that the basis of a past decision can be reconstructed"),
    ("independently_justified", "a conclusion the engineer can justify independently of the tool"),
]


@tool("twin_generative_output_check", chapters="2", book_ref="sec:generative-methods",
      summary="Whether output of a generative language model may be used in a design",
      params={k: {"type": "boolean", "description": d} for k, d in _GEN},
      returns={"usable_in_design": "true if every condition holds", "n_missing": "number of conditions not met",
               "missing_items": "the conditions not met"})
def twin_generative_output_check(traceable_to_checkable_source, attributable_to_accepting_person, reproducible,
                                 independently_justified):
    """Any generative output used in a design must be traceable to a source that can be checked, attributable to a
    person who accepts it, and reproducible well enough that the basis of a past decision can be reconstructed
    (Chapter 2). A tool that helps an engineer find and organise evidence meets this; one that supplies a
    conclusion the engineer cannot independently justify does not, however good the tool becomes."""
    out = _checklist(_GEN, locals())
    return {"usable_in_design": out["complete"], "n_missing": out["n_missing"],
            "missing_items": out["missing_items"], "notes": []}
