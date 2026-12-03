"""Chapter 5 tools of the book agent (site investigation) against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

# The 1.5 m core run of fig:rqd-core-run (data in figures/ch05/rqd-core-run.csv): sound pieces of any length,
# one soft piece of 130 mm, 120 mm of lost core.
SOUND = [250, 60, 40, 180, 70, 30, 110, 90, 300, 45, 75]
SOFT = [130]


def test_core_run_from_run_length():
    # Ch 5, fig:rqd-core-run caption: four sound pieces >= 100 mm, 840 mm, RQD 56 per cent (Fair), recovery 92 per cent
    r = core.call("rqd_core_run", {"pieces_mm": SOUND, "soft_pieces_mm": SOFT, "run_length_m": 1.5})
    assert r["counted_mm"] == pytest.approx(840)
    assert r["rqd_pct"] == pytest.approx(56, abs=0.5)
    assert r["tcr_pct"] == pytest.approx(92, abs=0.5)
    assert r["rqd_class"] == "Fair"
    assert r["lost_core_mm"] == pytest.approx(120)


def test_core_run_from_lost_core():
    # Ch 5, fig:rqd-core-run caption: "the lost core stays in the run length", RQD 56 per cent
    r = core.call("rqd_core_run", {"pieces_mm": SOUND, "soft_pieces_mm": SOFT, "lost_core_mm": 120})
    assert r["run_length_mm"] == pytest.approx(1500)
    assert r["rqd_pct"] == pytest.approx(56, abs=0.5)


def test_core_run_explicit_no_loss():
    # Ch 5, fig:rqd-core-run caption: 840 mm of sound core >= 100 mm; with no core lost the run is the 1380 mm
    # recovered (derived from the RQD definition in sec:rqd-definition: 840/1380 = 60.9 per cent)
    r = core.call("rqd_core_run", {"pieces_mm": SOUND, "soft_pieces_mm": SOFT, "lost_core_mm": 0})
    assert r["rqd_pct"] == pytest.approx(60.9, abs=0.05)
    assert r["tcr_pct"] == pytest.approx(100)


def test_core_run_soft_piece_excluded():
    # Ch 5, fig:rqd-core-run caption: the soft piece is excluded although longer than 100 mm (counted it would give
    # (840 + 130)/1500 = 64.7 per cent, derived from the RQD definition in sec:rqd-definition)
    r = core.call("rqd_core_run", {"pieces_mm": SOUND + SOFT, "run_length_m": 1.5})
    assert r["rqd_pct"] == pytest.approx(64.7, abs=0.05)
    r = core.call("rqd_core_run", {"pieces_mm": SOUND, "soft_pieces_mm": SOFT, "run_length_m": 1.5})
    assert r["rqd_pct"] == pytest.approx(56, abs=0.5)


@pytest.mark.parametrize("rqd,name", [
    # Ch 5, tab:rqd classes; fig:rqd-core-run (56 Fair); sec:orientation-bias (85 Good, 60 Fair)
    (56, "Fair"), (85, "Good"), (60, "Fair"), (95, "Excellent"), (40, "Poor"), (10, "Very poor"),
])
def test_deere_class(rqd, name):
    assert core.call("rqd_deere_class", {"rqd_pct": rqd})["rqd_class"] == name


@pytest.mark.parametrize("vals,spread,classes", [
    # Ch 5, tab:borehole and fig:borehole-rqd-logs caption: 27 points apart in the upper interval, 17 in the lower,
    # BH02 one class below BH01 in both
    ([72, 45], 27, ["Fair", "Poor"]),
    ([85, 68], 17, ["Good", "Fair"]),
])
def test_borehole_spread(vals, spread, classes):
    r = core.call("rqd_borehole_spread", {"rqd_values_pct": vals})
    assert r["spread_points"] == pytest.approx(spread)
    assert r["classes"] == classes
    assert r["class_steps"] == 1


def test_priest_hudson():
    # Ch 5, fig:rqd-orientation-bias caption: bedding at 6.8 joints per metre seen by the vertical hole, RQD 85
    r = core.call("rqd_priest_hudson", {"frequency_per_m": 6.8})
    assert r["rqd_pct"] == pytest.approx(85, abs=0.5)
    # Ch 5, fig:r3d-rqd-orientation caption: bedding at a mean 0.147 m spacing
    assert r["mean_spacing_m"] == pytest.approx(0.147, abs=0.0005)


def test_inclined_hole():
    # Ch 5, fig:rqd-orientation-bias caption: vertical hole RQD 85, hole at 60 deg RQD 60
    r = core.call("rqd_inclined_hole", {"bedding_frequency_per_m": 6.8, "subvertical_frequency_per_m": 12,
                                        "hole_inclination_deg": 60})
    assert r["rqd_pct"] == pytest.approx(60, abs=0.5)
    assert r["rqd_vertical_pct"] == pytest.approx(85, abs=0.5)
    assert r["rqd_class"] == "Fair"


def test_directional_bias_matches_book_case():
    # Ch 5, fig:rqd-orientation-bias caption: lambda sums frequency x cos(angle to the set normal); the 60 deg hole
    # is 60 deg from the bedding normal and 30 deg from the sub-vertical set normal: RQD 60. Vertical hole: 85.
    r = core.call("rqd_directional_bias", {"set_frequencies_per_m": [6.8, 12], "angles_to_normal_deg": [60, 30]})
    assert r["rqd_pct"] == pytest.approx(60, abs=0.5)
    r = core.call("rqd_directional_bias", {"set_frequencies_per_m": [6.8, 12], "angles_to_normal_deg": [0, 90]})
    assert r["rqd_pct"] == pytest.approx(85, abs=0.5)


@pytest.mark.parametrize("gsi,mb,s,a,scm", [
    # Ch 5, Table tab:sensitivity (sigma_ci 110 MPa, m_i 17, D 0)
    (55, 3.41, 0.00674, 0.504, 8.85),
    (50, 2.85, 0.00387, 0.506, 6.62),
    (45, 2.38, 0.00222, 0.508, 4.93),
])
def test_gsi_sensitivity_table(gsi, mb, s, a, scm):
    r = core.call("investigation_gsi_sensitivity", {"gsi_base": gsi, "gsi_alt": gsi, "sigma_ci_mpa": 110, "mi": 17})
    assert r["mb_base"] == pytest.approx(mb, abs=0.005)
    assert r["s_base"] == pytest.approx(s, abs=0.000005)
    assert r["a_base"] == pytest.approx(a, abs=0.0005)
    assert r["sigma_cm_base_mpa"] == pytest.approx(scm, abs=0.005)


def test_gsi_sensitivity_change():
    # Ch 5, sec:rqd-to-strength: GSI 55 -> 45 lowers sigma_cm by approximately 44 per cent; overestimating by 10
    # points (55 where the ground is 45) gives roughly 80 per cent too high; independent of sigma_ci and m_i
    r = core.call("investigation_gsi_sensitivity", {"gsi_base": 55, "gsi_alt": 45})
    assert r["change_pct"] == pytest.approx(-44, abs=0.5)
    r = core.call("investigation_gsi_sensitivity", {"gsi_base": 45, "gsi_alt": 55})
    assert r["change_pct"] == pytest.approx(80, abs=1.0)
    # Ch 5, sec:site-investigation-summary: a 10-point error changes strength by a factor of about 1.8
    assert r["strength_ratio"] == pytest.approx(1.8, abs=0.05)


def test_mwd_specific_energy():
    # Ch 5, sec:mwd-parameters worked interval: 76 mm hole, 0.6 m/min, 20 kN, 300 N m, 120 rev/min:
    # thrust term 4.4, rotary term 83 MJ/m3 (printed). The fig:mwd-specific-energy caption (line 458) prints
    # e_s = 87 MJ/m3, but the equation at line 441 gives 4.41 + 83.10 = 87.5 (recorded as a book issue), so the total
    # is tested against the equation: derived from eq. in sec:mwd-parameters.
    r = core.call("mwd_specific_energy", {"hole_diameter_mm": 76, "feed_force_kn": 20, "torque_nm": 300,
                                          "rotation_rpm": 120, "penetration_m_min": 0.6})
    assert r["thrust_term_mj_m3"] == pytest.approx(4.4, abs=0.05)
    assert r["rotary_term_mj_m3"] == pytest.approx(83, abs=0.5)
    assert r["specific_energy_mj_m3"] == pytest.approx(87.5, abs=0.05)
    assert r["rotary_share_pct"] > 90          # "the rotary term dominates"


def test_refusals():
    with pytest.raises(core.ToolError, match="exceeds the run length"):
        core.call("rqd_core_run", {"pieces_mm": SOUND + [400, 380], "run_length_m": 1.5})
    with pytest.raises(core.ToolError, match="self-contradictory"):
        core.call("rqd_core_run", {"pieces_mm": SOUND, "soft_pieces_mm": SOFT, "run_length_m": 1.5,
                                   "lost_core_mm": 300})
    # Ch 5, sec:orientation-bias: ignoring lost core inflates the index, so an unknown run length is refused
    with pytest.raises(core.ToolError, match="run length is unknown"):
        core.call("rqd_core_run", {"pieces_mm": SOUND, "soft_pieces_mm": SOFT})
    # a run length in mm by mistake (fig:rqd-core-run: a 1.5 m run)
    with pytest.raises(core.ToolError, match="run_length_m"):
        core.call("rqd_core_run", {"pieces_mm": SOUND, "soft_pieces_mm": SOFT, "run_length_m": 1500})
    with pytest.raises(core.ToolError, match="one angle"):
        core.call("rqd_directional_bias", {"set_frequencies_per_m": [6.8, 12], "angles_to_normal_deg": [0]})
    with pytest.raises(core.ToolError, match="percussive"):
        core.call("mwd_specific_energy", {"hole_diameter_mm": 76, "feed_force_kn": 20, "torque_nm": 300,
                                          "rotation_rpm": 120, "penetration_m_min": 0.6, "percussive": True})
    with pytest.raises(core.ToolError, match="hole_inclination_deg"):
        core.call("rqd_inclined_hole", {"bedding_frequency_per_m": 6.8, "subvertical_frequency_per_m": 12,
                                        "hole_inclination_deg": 120})
    with pytest.raises(core.ToolError, match="rqd_pct"):
        core.call("rqd_deere_class", {"rqd_pct": 0.85 * 100 + 50})
