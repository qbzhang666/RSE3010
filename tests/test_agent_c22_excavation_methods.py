"""Chapter 22 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees. Where the
chapter prints an equation but no number (the scaled distance relation, powder factor, cycle time), the expected
value is evaluated by hand from that equation in the test and the comment says so.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

SITE = dict(site_k_mm_s=1140, site_beta=1.6)
DEEP = dict(sigma_ci_mpa=72, mi=7, ei_gpa=26, d_base=0.8, d_improved=0.5)


# --- scaled distance -------------------------------------------------------

def test_ppv_scaled_distance():
    # derived from eq. v = K_v (R/sqrt(W))^-beta_v in sec:vibration-environment (the book prints no worked number)
    r = core.call("blast_ppv_scaled_distance", {"distance_m": 100, "charge_per_delay_kg": 25, **SITE,
                                                "limit_ppv_mm_s": 10})
    assert r["scaled_distance_m_per_sqrt_kg"] == pytest.approx(20.0)
    assert r["ppv_mm_s"] == pytest.approx(1140 * 20 ** -1.6, rel=1e-9)
    assert r["ppv_mm_s"] == pytest.approx(9.45, abs=0.01)
    assert r["exceeds"] is False


def test_charge_per_delay_limit_inverts_the_relation():
    # derived from eq. in sec:vibration-environment: SD = (v/K)^(-1/beta), W = (R/SD)^2, R = SD sqrt(W)
    sd = (5 / 1140) ** (-1 / 1.6)
    r = core.call("blast_charge_per_delay_limit", {"limit_ppv_mm_s": 5, **SITE, "distance_m": 100})
    assert r["scaled_distance_required_m_per_sqrt_kg"] == pytest.approx(sd, rel=1e-9)
    assert r["max_charge_per_delay_kg"] == pytest.approx((100 / sd) ** 2, rel=1e-9)
    assert r["max_charge_per_delay_kg"] == pytest.approx(11.28, abs=0.01)
    r = core.call("blast_charge_per_delay_limit", {"limit_ppv_mm_s": 5, **SITE, "charge_per_delay_kg": 25})
    assert r["min_distance_m"] == pytest.approx(sd * 5, rel=1e-9)


def test_site_regression_recovers_constants():
    # derived from the regression of log v on log(R/sqrt W) described in sec:vibration-environment:
    # records generated exactly from K = 1140, beta = 1.6 must return those constants
    R = [30, 50, 80, 120, 200]
    W = [5, 10, 20, 25, 40]
    v = [1140 * (r / math.sqrt(w)) ** -1.6 for r, w in zip(R, W)]
    out = core.call("blast_site_regression", {"distances_m": R, "charges_per_delay_kg": W, "ppvs_mm_s": v})
    assert out["site_k_mm_s"] == pytest.approx(1140, rel=1e-6)
    assert out["site_beta"] == pytest.approx(1.6, rel=1e-6)
    assert out["r2"] == pytest.approx(1.0)


# --- transient limits ------------------------------------------------------

@pytest.mark.parametrize("standard,receiver,f,limit", [
    # Ch 22, Table tab:vibration-limits, DIN 4150-3 rows: below 10 Hz 20 / 5 / 3 mm/s
    ("din_4150_3", "commercial_industrial", 8, 20.0),
    ("din_4150_3", "residential", 4, 5.0),
    ("din_4150_3", "sensitive_heritage", 5, 3.0),
    # same rows, upper ends: 50 / 20 / 10 mm/s at 100 Hz; 40 / 15 / 8 at 50 Hz
    ("din_4150_3", "commercial_industrial", 100, 50.0),
    ("din_4150_3", "residential", 50, 15.0),
    ("din_4150_3", "sensitive_heritage", 100, 10.0),
    # AS 2187.2 rows (BS 7385-2 curve): 15 mm/s at 4 Hz, 20 at 15 Hz, 50 at 40 Hz and above; framed 50 from 4 Hz
    ("as_2187_2", "residential", 4, 15.0),
    ("as_2187_2", "residential", 15, 20.0),
    ("as_2187_2", "residential", 60, 50.0),
    ("as_2187_2", "commercial_industrial", 10, 50.0),
    # AS 2187.2 human comfort: 5 mm/s sensitive site, 25 mm/s occupied non-sensitive site
    ("as_2187_2", "human_comfort_sensitive_site", None, 5.0),
    ("as_2187_2", "human_comfort_occupied_non_sensitive", None, 25.0),
    # BS 5228-2: complaint likely at 1 mm/s; perception 0.14-0.3 mm/s
    ("bs_5228_2", "complaint", None, 1.0),
    ("bs_5228_2", "perception", None, 0.3),
])
def test_transient_limits(standard, receiver, f, limit):
    args = {"standard": standard, "receiver": receiver}
    if f is not None:
        args["frequency_hz"] = f
    assert core.call("vibration_transient_limit", args)["limit_mm_s"] == pytest.approx(limit)


def test_factor_of_three_between_frameworks():
    # Ch 22, sec:vibration-environment: "differ by a factor of three at low frequency for the same house" (5 vs 15)
    din = core.call("vibration_transient_limit", {"standard": "din_4150_3", "receiver": "residential", "frequency_hz": 4})
    asr = core.call("vibration_transient_limit", {"standard": "as_2187_2", "receiver": "residential", "frequency_hz": 4})
    assert asr["limit_mm_s"] / din["limit_mm_s"] == pytest.approx(3.0)


def test_limit_extras():
    # Ch 22, Table tab:vibration-limits: 10 mm/s maximum at a sensitive site; perception from 0.14 mm/s
    r = core.call("vibration_transient_limit", {"standard": "as_2187_2", "receiver": "human_comfort_sensitive_site",
                                                "ppv_mm_s": 6})
    assert r["limit_max_mm_s"] == pytest.approx(10.0) and r["exceeds"] is True
    assert core.call("vibration_transient_limit", {"standard": "bs_5228_2",
                                                   "receiver": "perception"})["limit_low_mm_s"] == pytest.approx(0.14)


# --- continuous vibration --------------------------------------------------

@pytest.mark.parametrize("n,beta,ratio", [
    # Ch 22, fig:continuous-vibration (figures/ch22/continuous-vibration.csv), d_ref = 10 m, at d = 80 m
    (0.5, 0.0, 0.353553), (0.5, 0.012, 0.152633), (1.0, 0.0, 0.125), (1.0, 0.012, 0.0539638),
])
def test_continuous_attenuation(n, beta, ratio):
    r = core.call("vibration_continuous_attenuation", {"ppv_ref_mm_s": 1.0, "d_ref_m": 10, "slant_distance_m": 80,
                                                       "n": n, "damping_per_m": beta})
    assert r["ratio"] == pytest.approx(ratio, rel=1e-5)


def test_damping_from_frequency():
    # derived from beta = pi f eta / C_w printed in sec:vibration-environment
    r = core.call("vibration_continuous_attenuation", {"ppv_ref_mm_s": 1.0, "d_ref_m": 10, "slant_distance_m": 30,
                                                       "n": 1, "frequency_hz": 25, "loss_factor": 0.1,
                                                       "wave_speed_m_s": 400})
    beta = math.pi * 25 * 0.1 / 400
    assert r["damping_per_m"] == pytest.approx(beta)
    assert r["ppv_mm_s"] == pytest.approx((30 / 10) ** -1 * math.exp(-beta * 20))


@pytest.mark.parametrize("a,vdv", [
    # Ch 22, fig:continuous-vibration right panel (continuous-vibration.csv), t = 16 h
    (0.02, 0.433774), (0.01, 0.216887), (0.005, 0.108444),
])
def test_vdv(a, vdv):
    r = core.call("vibration_dose_estimate", {"a_wrms_m_s2": a, "exposure_h": 16, "occupancy": "residential"})
    assert r["vdv_m_s175"] == pytest.approx(vdv, rel=1e-5)


def test_vdv_screen():
    # Ch 22, sec:vibration-environment: residential band 0.2-0.4 m/s^1.75 over 16 h; offices twice these values
    r = core.call("vibration_dose_estimate", {"a_wrms_m_s2": 0.02, "exposure_h": 16, "occupancy": "office"})
    assert (r["band_low_m_s175"], r["band_high_m_s175"], r["screen"]) == (0.4, 0.8, "within_band")
    r = core.call("vibration_dose_estimate", {"a_wrms_m_s2": 0.02, "exposure_h": 16, "occupancy": "residential"})
    assert r["screen"] == "above_band"


# --- disturbance factor ----------------------------------------------------

@pytest.mark.parametrize("gsi,s5,s8,gain,e5,e8", [
    # Ch 22, fig:disturbance-strength caption: controlled against production blasting raises strength by 44 and
    # 94 per cent; the plotted values from figures/ch22/disturbance-strength.csv at D = 0.5 and 0.8
    (60, 4.92759, 3.41832, 44, 7.06918, 4.44258),
    (30, 0.549612, 0.282707, 94, 1.14424, 0.85533),
])
def test_disturbance_strength(gsi, s5, s8, gain, e5, e8):
    r = core.call("blast_damage_strength_gain", {**DEEP, "gsi": gsi})
    assert r["scm_improved_mpa"] == pytest.approx(s5, rel=1e-5)
    assert r["scm_base_mpa"] == pytest.approx(s8, rel=1e-5)
    assert r["strength_gain_pct"] == pytest.approx(gain, abs=0.5)
    assert r["em_improved_gpa"] == pytest.approx(e5, rel=1e-5)
    assert r["em_base_gpa"] == pytest.approx(e8, rel=1e-5)


def test_undisturbed_modulus_matches_ch16():
    # Ch 16, Table tab:ccm-worked-example: E_m = 13.52 GPa (GSI 60) and 2.12 GPa (GSI 30) at D = 0
    for gsi, em in ((60, 13.52), (30, 2.12)):
        r = core.call("blast_damage_strength_gain", {**DEEP, "gsi": gsi, "d_base": 0.0, "d_improved": 0.0})
        assert r["em_base_gpa"] == pytest.approx(em, abs=0.005)


# --- round, perimeter, cycle -----------------------------------------------

def test_round_factors():
    # derived from the definitions in sec:explosives-design: powder factor = explosive mass / rock volume,
    # drilling factor = metres drilled / rock volume
    r = core.call("blast_round_factors", {"face_area_m2": 30, "hole_depth_m": 4.0, "pull_m": 3.6,
                                          "charged_holes": 66, "charge_per_hole_kg": 2.0, "relief_holes": 2})
    assert r["rock_volume_m3"] == pytest.approx(108)
    assert r["powder_factor_kg_m3"] == pytest.approx(132 / 108)
    assert r["drilling_factor_m_per_m3"] == pytest.approx(272 / 108)
    assert r["pull_efficiency_pct"] == pytest.approx(90)
    assert r["charge_per_delay_kg"] == pytest.approx(2.0)


def test_perimeter_and_diagnosis():
    # Ch 22, sec:perimeter-damage: smooth blasting fires the perimeter last, presplitting first;
    # sec:explosives-design: under-pull indicates a cut problem, overbreak a perimeter problem
    assert core.call("blast_perimeter_control", {"technique": "smooth_blasting"})["perimeter_fires"] == "last"
    assert core.call("blast_perimeter_control", {"technique": "presplitting"})["perimeter_fires"] == "first"
    assert core.call("blast_perimeter_control", {"symptom": "under_pull"})["round_part"] == "cut"
    assert core.call("blast_perimeter_control", {"symptom": "overbreak"})["round_part"] == "perimeter"


def test_cycle_advance():
    # derived from sec:productivity-urban: cycle time = sum of the operations, advance rate = pull / cycle time
    r = core.call("excavation_cycle_advance", {"drilling_h": 2.5, "charging_h": 1.0, "blasting_h": 0.25,
                                               "ventilating_h": 0.75, "mucking_h": 2.0, "scaling_h": 0.5,
                                               "supporting_h": 3.0, "pull_m": 4.0, "working_hours_per_day_h": 20})
    assert r["cycle_h"] == pytest.approx(10.0)
    assert r["advance_m_per_h"] == pytest.approx(0.4)
    assert r["advance_m_per_d"] == pytest.approx(8.0)
    assert r["governing_operation"] == "supporting" and r["governing_share_pct"] == pytest.approx(30)


def test_method_family_and_matrix():
    # Ch 22, sec:blast-round: drill and blast for variable geometry (caverns) and very hard rock;
    # sec:immersed-tube: crossings beneath rivers; Table tab:method-by-mechanism and tab:support-approach-selection
    # sec:conventional-tunnelling: drill and blast is an excavation technique of conventional tunnelling, the family
    # suited to complex geometry, caverns, variable ground and observational control
    r = core.call("excavation_method_family", {"variable_geometry": True, "very_hard_abrasive_rock": True})
    assert r["leading_family"] == "conventional" and r["conventional_excavation"] == "drill_and_blast"
    r = core.call("excavation_method_family", {"variable_ground": True, "observational_control_central": True})
    assert r["leading_family"] == "conventional"
    assert r["conventional_excavation"] == "drill_and_blast or roadheader"
    assert core.call("excavation_method_family", {"water_crossing": True})["leading_family"] == "immersed_tube"
    r = core.call("excavation_method_family", {"short_drive": True, "long_repetitive_alignment": True})
    assert r["leading_family"] is None
    r = core.call("excavation_design_matrix", {"mechanism": "structurally_controlled",
                                               "rock_condition": "squeezing_swelling"})
    assert r["analytical"] == "Limit-equilibrium checks for blocks and wedges"
    assert "convergence-confinement" in r["support_approach"]


# --- refusals --------------------------------------------------------------

def test_refusals():
    with pytest.raises(core.ToolError, match="near-field"):
        core.call("blast_ppv_scaled_distance", {"distance_m": 4, "charge_per_delay_kg": 5, **SITE,
                                                "charge_length_m": 3.2})
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("blast_charge_per_delay_limit", {"limit_ppv_mm_s": 5, **SITE})
    with pytest.raises(core.ToolError, match="exactly one"):
        core.call("blast_charge_per_delay_limit", {"limit_ppv_mm_s": 5, **SITE, "distance_m": 50,
                                                   "charge_per_delay_kg": 5})
    with pytest.raises(core.ToolError, match="at least three"):
        core.call("blast_site_regression", {"distances_m": [10, 20], "charges_per_delay_kg": [5, 5],
                                            "ppvs_mm_s": [10, 5]})
    with pytest.raises(core.ToolError, match="same number"):
        core.call("blast_site_regression", {"distances_m": [10, 20, 30], "charges_per_delay_kg": [5, 5],
                                            "ppvs_mm_s": [10, 5, 3]})
    with pytest.raises(core.ToolError, match="one scaled distance"):
        core.call("blast_site_regression", {"distances_m": [10, 10, 10], "charges_per_delay_kg": [5, 5, 5],
                                            "ppvs_mm_s": [10, 8, 9]})
    with pytest.raises(core.ToolError, match="does not fall"):
        core.call("blast_site_regression", {"distances_m": [10, 20, 40], "charges_per_delay_kg": [5, 5, 5],
                                            "ppvs_mm_s": [1, 2, 4]})
    with pytest.raises(core.ToolError, match="frequency"):
        core.call("vibration_transient_limit", {"standard": "din_4150_3", "receiver": "residential"})
    with pytest.raises(core.ToolError, match="frequency"):
        core.call("vibration_transient_limit", {"standard": "as_2187_2", "receiver": "residential"})
    with pytest.raises(core.ToolError, match="set for the project"):
        core.call("vibration_transient_limit", {"standard": "din_4150_3", "receiver": "fresh_concrete",
                                                "frequency_hz": 10})
    with pytest.raises(core.ToolError, match="near-field"):
        core.call("blast_charge_per_delay_limit", {"limit_ppv_mm_s": 5, **SITE, "distance_m": 8,
                                                   "charge_length_m": 3.2})
    with pytest.raises(core.ToolError, match="least distance meeting the limit"):
        # SD = (100/1140)^(-1/1.6) = 4.58, R = 4.58 sqrt(5) = 10.2 m < 3 x 4 m
        core.call("blast_charge_per_delay_limit", {"limit_ppv_mm_s": 100, **SITE, "charge_per_delay_kg": 5,
                                                   "charge_length_m": 4.0})
    with pytest.raises(core.ToolError, match="no condition"):
        core.call("excavation_design_philosophy", {})
    with pytest.raises(core.ToolError, match="starts at 4 Hz"):
        core.call("vibration_transient_limit", {"standard": "as_2187_2", "receiver": "residential",
                                                "frequency_hz": 2})
    with pytest.raises(core.ToolError, match="quotes no"):
        core.call("vibration_transient_limit", {"standard": "as_2187_2", "receiver": "sensitive_heritage",
                                                "frequency_hz": 10})
    with pytest.raises(core.ToolError, match="not both"):
        core.call("vibration_continuous_attenuation", {"ppv_ref_mm_s": 1, "d_ref_m": 10, "slant_distance_m": 20,
                                                       "n": 1, "damping_per_m": 0.01, "frequency_hz": 25})
    with pytest.raises(core.ToolError, match="damping not given"):
        core.call("vibration_continuous_attenuation", {"ppv_ref_mm_s": 1, "d_ref_m": 10, "slant_distance_m": 20,
                                                       "n": 1})
    with pytest.raises(core.ToolError, match="crest factor"):
        core.call("vibration_dose_estimate", {"a_wrms_m_s2": 0.01, "exposure_h": 16, "crest_factor": 9})
    with pytest.raises(core.ToolError, match="d_base"):
        core.call("blast_damage_strength_gain", {**DEEP, "gsi": 60, "d_base": 80})
    with pytest.raises(core.ToolError, match="cannot pull more"):
        core.call("blast_round_factors", {"face_area_m2": 30, "hole_depth_m": 4.0, "pull_m": 4.5,
                                          "charged_holes": 66, "charge_per_hole_kg": 2.0})
    with pytest.raises(core.ToolError, match="more holes on one delay"):
        core.call("blast_round_factors", {"face_area_m2": 30, "hole_depth_m": 4.0, "pull_m": 3.6,
                                          "charged_holes": 6, "charge_per_hole_kg": 2.0, "max_holes_per_delay": 8})
    with pytest.raises(core.ToolError, match="technique, a symptom"):
        core.call("blast_perimeter_control", {})
    with pytest.raises(core.ToolError, match="zero duration"):
        core.call("excavation_cycle_advance", {**{f"{o}_h": 0 for o in ("drilling", "charging", "blasting",
                                                                         "ventilating", "mucking", "scaling",
                                                                         "supporting")}, "pull_m": 4})
    with pytest.raises(core.ToolError, match="no condition"):
        core.call("excavation_method_family", {})
    with pytest.raises(core.ToolError, match="mechanism, a rock condition"):
        core.call("excavation_design_matrix", {})


def test_design_philosophy():
    # Ch 22, sec:nmt: NATM suits soft ground with a complete load-bearing ring; NMT harder jointed rock, blasted with
    # overbreak, bolts and Sfr as a single shell; sec:adeco-rs: the advance core
    r = core.call("excavation_design_philosophy", {"hard_jointed_rock": True, "blasted_with_overbreak": True,
                                                   "single_shell_bolts_sprayed_concrete": True})
    assert r["leading_philosophy"] == "nmt"
    r = core.call("excavation_design_philosophy", {"soft_ground_complete_ring": True,
                                                   "support_from_measured_deformation": True})
    assert r["leading_philosophy"] == "natm"
    r = core.call("excavation_design_philosophy", {"advance_core_controls_stability": True})
    assert r["leading_philosophy"] == "adeco_rs"
    r = core.call("excavation_design_philosophy", {"hard_jointed_rock": True, "soft_ground_complete_ring": True})
    assert r["leading_philosophy"] is None


def test_receiver_meaning_notes():
    # Ch 22, sec:vibration-environment: AS 2187.2 human comfort about 5 mm/s at residential sites; the residential
    # damage curve (15 mm/s at 4 Hz) is BS 7385-2 cosmetic damage
    r = core.call("vibration_transient_limit", {"standard": "as_2187_2", "receiver": "residential", "frequency_hz": 4})
    assert any("human_comfort_sensitive_site" in n for n in r["notes"])
    r = core.call("vibration_transient_limit", {"standard": "as_2187_2", "receiver": "commercial_industrial",
                                                "frequency_hz": 4})
    assert any("framed industrial" in n for n in r["notes"])
    # Table tab:vibration-limits: DIN 5 mm/s "below 10 Hz"; below 1 Hz the value is returned with a note
    r = core.call("vibration_transient_limit", {"standard": "din_4150_3", "receiver": "residential",
                                                "frequency_hz": 0.5})
    assert r["limit_mm_s"] == pytest.approx(5.0) and any("1 to 100 Hz" in n for n in r["notes"])


def test_inverse_near_field_passes_outside():
    # derived from eq. in sec:vibration-environment: SD(5 mm/s) = 29.8, W at 100 m = 11.28 kg; 100 m > 3 x 3.2 m
    r = core.call("blast_charge_per_delay_limit", {"limit_ppv_mm_s": 5, **SITE, "distance_m": 100,
                                                   "charge_length_m": 3.2})
    assert r["max_charge_per_delay_kg"] == pytest.approx(11.28, abs=0.01)


def test_disturbance_warnings():
    # fig:disturbance-strength inputs given in kPa (72 000) and a reversed pair of D values draw notes, not refusals
    r = core.call("blast_damage_strength_gain", {**DEEP, "gsi": 60, "sigma_ci_mpa": 72000})
    assert any("kPa" in n for n in r["notes"])
    r = core.call("blast_damage_strength_gain", {**DEEP, "gsi": 60, "d_base": 0.5, "d_improved": 0.8})
    assert r["strength_gain_pct"] < 0 and any("loss" in n for n in r["notes"])
