"""Chapter 18 tools of the book agent (support and reinforcement) against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

GSI30 = dict(p0_mpa=16.9, a_m=4.75, nu=0.22, em_gpa=2.12, phi_deg=23.8, c_mpa=1.72)
SHELL = dict(t_m=0.2, fcc_mpa=30, ec_gpa=25)
BOLTS = dict(t_bf_kn=200, s_c_m=1.5, s_l_m=1.5, l_b_m=4, d_b_mm=25, e_b_gpa=200)


def test_bolt_pattern_table():
    # Ch 18, Table tab:support-element-scc, bolts (d_b 25 mm, L_b 4 m, T_bf 200 kN, 1.5 m pattern):
    # p_sm 0.089 MPa, k_s 10.9 MPa/m, u_sm 8.1 mm
    r = core.call("bolt_pattern_scc", BOLTS)
    assert r["psm_mpa"] == pytest.approx(0.089, abs=0.0005)
    assert r["ks_mpa_per_m"] == pytest.approx(10.9, abs=0.05)
    assert r["usm_mm"] == pytest.approx(8.1, abs=0.06)


def test_bolt_pattern_required_capacity():
    # Ch 18, sec:design-mechanism text: 2.3 MPa on the 1.5 m pattern needs "about 5 MN per bolt"
    r = core.call("bolt_pattern_scc", {**BOLTS, "target_pressure_mpa": 2.3})
    assert r["t_required_kn"] / 1000 == pytest.approx(5.0, abs=0.25)
    # same text: some seventy times less than the 6.3 MPa of the Chapter 16 lining
    assert 6.32 / r["psm_mpa"] == pytest.approx(70, abs=2)


def test_steel_sets_table():
    # Ch 18, Table tab:support-element-scc, steel sets (A_s 50 cm2, 275 MPa, 200 GPa, s 1.0 m):
    # p_sm 0.29 MPa, k_s 44.3 MPa/m, u_sm 6.5 mm
    r = core.call("support_steel_set_scc", {"a_m": 4.75, "a_s_cm2": 50, "sigma_ys_mpa": 275, "spacing_m": 1.0})
    assert r["psm_mpa"] == pytest.approx(0.29, abs=0.005)
    assert r["ks_mpa_per_m"] == pytest.approx(44.3, abs=0.05)
    assert r["usm_mm"] == pytest.approx(6.5, abs=0.05)


def test_steel_sets_blocking_in_series():
    # derived from eq. in sec:grc-scc-appendix (Appendix D): k = (1/k_set + 1/k_block)^-1; equal stiffness halves it
    r = core.call("support_steel_set_scc", {"a_m": 4.75, "a_s_cm2": 50, "sigma_ys_mpa": 275, "spacing_m": 1.0,
                                            "k_block_mpa_per_m": 44.32})
    assert r["ks_mpa_per_m"] == pytest.approx(44.32 / 2, rel=1e-3)


def test_sprayed_concrete_table_and_thinning():
    # Ch 18, Table tab:support-element-scc, sprayed concrete 0.2 m, 30 MPa, 25 GPa, nu 0.25:
    # p_sm 1.26 MPa, k_s 236.4 MPa/m, u_sm 5.3 mm
    r = core.call("sprayed_concrete_scc", {"a_m": 4.75, **SHELL, "t_built_m": 0.16})
    assert r["psm_mpa"] == pytest.approx(1.26, abs=0.005)
    assert r["ks_mpa_per_m"] == pytest.approx(236.4, abs=0.05)
    assert r["usm_mm"] == pytest.approx(5.3, abs=0.05)
    # Ch 18, sec:shotcrete-early-age and fig:shotcrete-scc-age caption: 40 mm thin loses a fifth of both
    assert r["capacity_ratio"] == pytest.approx(0.8, abs=1e-9)
    assert r["stiffness_ratio"] == pytest.approx(0.8, abs=1e-9)
    # derived: four-fifths of the Table values, 0.8 x 1.263 = 1.01 MPa and 0.8 x 236.4 = 189.1 MPa/m
    assert r["psm_actual_mpa"] == pytest.approx(1.01, abs=0.005)
    assert r["ks_actual_mpa_per_m"] == pytest.approx(189.1, abs=0.1)


def test_concrete_lining_row():
    # Ch 18, Table tab:support-element-scc, concrete lining of Chapter 16 (t_c 0.5 m, 60 MPa, 40 GPa, nu 0.25):
    # p_sm 6.32 MPa, k_s 945.5 MPa/m, u_sm 6.7 mm
    r = core.call("sprayed_concrete_scc", {"a_m": 4.75, "t_m": 0.5, "fcc_mpa": 60, "ec_gpa": 40, "nu_c": 0.25})
    assert r["psm_mpa"] == pytest.approx(6.32, abs=0.005)
    assert r["ks_mpa_per_m"] == pytest.approx(945.5, abs=0.05)
    assert r["usm_mm"] == pytest.approx(6.7, abs=0.05)
    # t/a = 0.105, just above the 0.1 of Ch 16 sec:scc-and-ldp: the thick-cylinder comparison is noted
    assert any("thick-cylinder" in n for n in r["notes"])


def test_sprayed_concrete_thick_ring_comparison():
    # derived from eq. in sec:grc-scc-appendix (Appendix D thick-cylinder ring) for the Table
    # tab:support-element-scc shell (a 4.75, t 0.2, 30 MPa, 25 GPa, nu 0.25): p_sm 1.237 MPa, k_s 244.9 MPa/m;
    # Ch 16 sec:scc-and-ldp: the thin-ring forms (1.26, 236.4) are within 10 per cent of them
    r = core.call("sprayed_concrete_scc", {"a_m": 4.75, **SHELL})
    assert r["psm_thick_mpa"] == pytest.approx(1.237, abs=0.001)
    assert r["ks_thick_mpa_per_m"] == pytest.approx(244.9, abs=0.05)
    assert abs(r["psm_mpa"] / r["psm_thick_mpa"] - 1) < 0.1 and abs(r["ks_mpa_per_m"] / r["ks_thick_mpa_per_m"] - 1) < 0.1
    assert not any("thick-cylinder" in n for n in r["notes"])


def test_sprayed_concrete_one_day():
    # Ch 18, fig:shotcrete-scc-age caption: loaded at one day (20 MPa, 10 GPa) capacity cut by a third,
    # stiffness by three-fifths
    r = core.call("sprayed_concrete_scc", {"a_m": 4.75, **SHELL, "fcc_load_mpa": 20, "ec_load_gpa": 10})
    assert r["capacity_ratio"] == pytest.approx(2 / 3, abs=1e-9)
    assert r["stiffness_ratio"] == pytest.approx(0.4, abs=1e-9)
    # Ch 18, sec:shotcrete-early-age: between a third and two-fifths of the mature stiffness (E_c 25 to 30 GPa)
    r30 = core.call("sprayed_concrete_scc", {"a_m": 4.75, "t_m": 0.2, "fcc_mpa": 30, "ec_gpa": 30,
                                             "ec_load_gpa": 10})
    assert r30["stiffness_ratio"] == pytest.approx(1 / 3, abs=1e-9)


def test_combined_sets_and_sprayed_concrete():
    # Ch 18, sec:combined-support text and fig:support-element-scc caption: k_total 236.4 + 44.3 = 280.7 MPa/m,
    # sprayed concrete governs at 5.3 mm, p_sm,total 1.50 MPa against a sum of 1.55 MPa
    sc = core.call("sprayed_concrete_scc", {"a_m": 4.75, **SHELL})
    st = core.call("support_steel_set_scc", {"a_m": 4.75, "a_s_cm2": 50, "sigma_ys_mpa": 275, "spacing_m": 1.0})
    r = core.call("support_combined", {"elements": [
        {"name": "sprayed concrete", "psm_mpa": sc["psm_mpa"], "ks_mpa_per_m": sc["ks_mpa_per_m"]},
        {"name": "steel sets", "psm_mpa": st["psm_mpa"], "ks_mpa_per_m": st["ks_mpa_per_m"]}]})
    assert r["ks_total_mpa_per_m"] == pytest.approx(280.7, abs=0.05)
    assert r["usm_mm"] == pytest.approx(5.3, abs=0.05)
    assert r["psm_total_mpa"] == pytest.approx(1.50, abs=0.005)
    assert r["psm_sum_mpa"] == pytest.approx(1.55, abs=0.005)
    assert r["governing"] == "sprayed concrete"


def test_bolt_block_optimum():
    # Ch 18, fig:bolt-inclination caption (psi 45, phi 30): least force where tan alpha = tan phi / F,
    # at the friction angle when F = 1
    r = core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30})
    assert r["alpha_opt_deg"] == pytest.approx(30.0, abs=1e-6)
    # derived from the limit equilibrium of sec:seq-wedge (Appendix F, c = 0, U = 0) at F = 1 and alpha = phi:
    # T/W = sin(psi - phi) = sin 15 deg
    assert r["t_over_w_opt"] == pytest.approx(math.sin(math.radians(15)), rel=1e-9)
    # same caption: the optimum flattens towards the plane as F rises; F = 1.5 gives atan(tan 30/1.5)
    r = core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "fos_target": 1.5})
    assert r["alpha_opt_deg"] == pytest.approx(math.degrees(math.atan(math.tan(math.radians(30)) / 1.5)), abs=1e-6)
    assert r["alpha_opt_deg"] == pytest.approx(21.05, abs=0.01)


def test_bolt_block_normal_bar_and_weight():
    # derived from the limit equilibrium of sec:seq-wedge: bar normal to the plane (alpha 90),
    # T/W = (sin psi - cos psi tan phi)/tan phi
    psi, phi = math.radians(45), math.radians(30)
    r = core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "alpha_deg": 90, "weight_kn": 100})
    tw = (math.sin(psi) - math.cos(psi) * math.tan(phi)) / math.tan(phi)
    assert r["t_over_w"] == pytest.approx(tw, rel=1e-9)
    assert r["t_kn"] == pytest.approx(100 * tw, rel=1e-9)


def test_bolt_block_inclination_figure_data():
    # Ch 18, fig:bolt-inclination plotted data (figures/ch18/bolt-inclination.csv, psi 45, phi 30):
    # T/W at F = 1 is 0.298858 at alpha 60 deg and 0.258819 at alpha 30 deg; at F = 1.5, 0.52193 at alpha 60
    assert core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "alpha_deg": 60})["t_over_w"] == \
        pytest.approx(0.298858, abs=1e-6)
    assert core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "alpha_deg": 30})["t_over_w"] == \
        pytest.approx(0.258819, abs=1e-6)
    assert core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "fos_target": 1.5,
                                          "alpha_deg": 60})["t_over_w"] == pytest.approx(0.52193, abs=1e-5)


def test_bolt_block_water_and_cohesion():
    # derived from step 6 of sec:seq-wedge (Appendix F): resisting = (N - U) tan phi + cA, N = W cos psi + T sin a,
    # driving = W sin psi - T cos a; W 200 kN, psi 45, phi 30, F 1, alpha 30, U 50 kN, c 10 kPa on 2 m2
    psi, phi, a = math.radians(45), math.radians(30), math.radians(30)
    W, U, cA = 200.0, 50.0, 20.0
    t = (W * math.sin(psi) - (W * math.cos(psi) - U) * math.tan(phi) - cA) / (math.cos(a) + math.tan(phi) * math.sin(a))
    r = core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "alpha_deg": 30, "weight_kn": 200,
                                       "water_force_kn": 50, "cohesion_kpa": 10, "plane_area_m2": 2})
    assert r["t_kn"] == pytest.approx(t, rel=1e-9)
    assert r["fos_unbolted"] == pytest.approx(((W * math.cos(psi) - U) * math.tan(phi) + cA) / (W * math.sin(psi)),
                                              rel=1e-9)
    # water alone raises the force above the dry 51.76 kN (dry: T/W = sin 15 deg)
    r = core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "weight_kn": 200, "water_force_kn": 50})
    assert r["t_kn"] > 200 * math.sin(math.radians(15))


def test_bolt_block_target_below_one_is_noted():
    # the book prints no rule against F < 1; the equilibrium is still defined and the tool notes it
    r = core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "fos_target": 0.8})
    assert any("below 1" in n for n in r["notes"])


def test_steel_sets_notes():
    # Ch 18 sec:steel-and-substrate and Appendix D: imperfect blocking reduces both p_sm and k_s, no general factor;
    # Appendix E ranges: 275 to 355 MPa, 0.75 to 1.5 m
    r = core.call("support_steel_set_scc", {"a_m": 4.75, "a_s_cm2": 50, "sigma_ys_mpa": 450, "spacing_m": 2.0,
                                            "k_block_mpa_per_m": 30})
    assert any("may also reduce" in n for n in r["notes"])
    assert any("275 to 355" in n for n in r["notes"]) and any("0.75 to 1.5" in n for n in r["notes"])


def test_bolt_block_stable_without_bolt():
    # derived: tan phi / tan psi >= F needs no bolt
    r = core.call("bolt_block_force", {"plane_dip_deg": 20, "phi_deg": 35})
    assert r["t_over_w"] == 0.0 and r["fos_unbolted"] > 1


def test_sprayed_section_interaction():
    # Ch 18, fig:shotcrete-interaction caption: at 3 MN/m the 200 mm layer tolerates e = 50 mm, the 160 mm one 30 mm
    r = core.call("sprayed_concrete_thrust_moment", {"t_m": 0.2, "fcc_mpa": 30, "n_mn_m": 3.0})
    assert r["e_max_mm"] == pytest.approx(50, abs=0.5)
    r = core.call("sprayed_concrete_thrust_moment", {"t_m": 0.16, "fcc_mpa": 30, "n_mn_m": 3.0, "e_mm": 50})
    assert r["e_max_mm"] == pytest.approx(30, abs=0.5)
    assert r["inside"] is False
    r = core.call("sprayed_concrete_thrust_moment", {"t_m": 0.2, "fcc_mpa": 30, "n_mn_m": 3.0, "m_knm_m": 60})
    assert r["e_mm"] == pytest.approx(20) and r["inside"] is True


def test_yielding_shell_gsi30():
    # Ch 18, fig:yielding-support caption: GSI 30 ground of Ch 16, 200 mm shell at u_s0 = 62 mm; stiff shell reaches
    # its 1.26 MPa capacity at 67 mm where the ground demands about 2 MPa; elements 0.5 MPa over 60 mm reach
    # equilibrium on the plateau at 106 mm; they close at 124 mm
    r = core.call("support_yielding_shell", {**GSI30, "us0_mm": 62, **SHELL, "yield_pressure_mpa": 0.5,
                                             "shortening_mm": 60})
    assert r["psm_mpa"] == pytest.approx(1.26, abs=0.005)
    assert r["u_stiff_limit_mm"] == pytest.approx(67, abs=0.5)
    assert r["p_ground_at_stiff_limit_mpa"] == pytest.approx(2.0, abs=0.15)
    assert r["stiff_shell_fails"] is True
    assert r["branch"] == "plateau"
    assert r["p_eq_mpa"] == pytest.approx(0.5)
    assert r["u_eq_mm"] == pytest.approx(106, abs=0.5)
    assert r["u_close_mm"] == pytest.approx(124, abs=0.5)


def test_judgement_tools():
    # Ch 18, sec:reinforcement-vs-support: mesh and straps are retention; sprayed shells, sets, linings are support
    assert core.call("support_element_role", {"element": "mesh"})["role"] == "retention"
    assert core.call("support_element_role", {"element": "grouted_bolt"})["role"] == "reinforcement"
    assert core.call("support_element_role", {"element": "steel_set"})["role"] == "support"
    # Ch 18, sec:bolt-types: split sets are continuously frictionally coupled and the softest
    r = core.call("bolt_load_transfer_class", {"element": "split_set"})
    assert r["load_transfer_class"] == "continuously_frictionally_coupled" and r["relative_stiffness"] == "soft"
    assert core.call("bolt_load_transfer_class", {"element": "end_anchored_cable"})["load_transfer_class"] == \
        "discretely_mechanically_coupled"
    # Ch 18, sec:design-mechanism: stress-induced is continuum; length from the larger of yield depth and block size
    r = core.call("bolt_design_basis", {"mechanism": "stress_induced", "yield_zone_depth_m": 2.5,
                                        "block_dimension_m": 1.8})
    assert r["analysis"] == "continuum" and r["governing_dimension_m"] == 2.5
    assert core.call("bolt_design_basis", {"mechanism": "structurally_controlled"})["analysis"] == "discrete"


def test_refusals():
    # Appendix E: the tie expression does not treat friction or energy-absorbing bolts
    with pytest.raises(core.ToolError, match="pull-out"):
        core.call("bolt_pattern_scc", {**BOLTS, "bolt_type": "friction"})
    with pytest.raises(core.ToolError, match="pull-out"):
        core.call("bolt_pattern_scc", {**BOLTS, "bolt_type": "energy_absorbing"})
    # Appendix F: elements installed later are offset separately; the stiffness-sum rule does not apply
    with pytest.raises(core.ToolError, match="installed together"):
        core.call("support_combined", {"elements": [{"psm_mpa": 1.26, "ks_mpa_per_m": 236.4, "u_install_mm": 0},
                                                    {"psm_mpa": 0.29, "ks_mpa_per_m": 44.3, "u_install_mm": 20}]})
    # Appendix F sec:seq-wedge step 6: U and cA are forces, so they need the block weight (and cA the area)
    with pytest.raises(core.ToolError, match="weight_kn"):
        core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "water_force_kn": 50})
    with pytest.raises(core.ToolError, match="plane_area_m2"):
        core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "weight_kn": 200, "cohesion_kpa": 10})
    with pytest.raises(core.ToolError, match="tension"):
        core.call("sprayed_concrete_thrust_moment", {"t_m": 0.2, "fcc_mpa": 30, "n_mn_m": -0.5})
    with pytest.raises(core.ToolError, match="inconsistent"):
        core.call("sprayed_concrete_thrust_moment", {"t_m": 0.2, "fcc_mpa": 30, "n_mn_m": 3.0, "e_mm": 20,
                                                     "m_knm_m": 150})
    with pytest.raises(core.ToolError, match="thin-ring"):
        core.call("sprayed_concrete_scc", {"a_m": 4.75, "t_m": 200, "fcc_mpa": 30, "ec_gpa": 25})
    with pytest.raises(core.ToolError, match="not below the shell capacity"):
        core.call("support_yielding_shell", {**GSI30, "us0_mm": 62, **SHELL, "yield_pressure_mpa": 1.5,
                                             "shortening_mm": 60})
    with pytest.raises(core.ToolError, match="hydrostatic"):
        core.call("support_yielding_shell", {**GSI30, "k": 2.0, "us0_mm": 62, **SHELL, "yield_pressure_mpa": 0.5,
                                             "shortening_mm": 60})
    with pytest.raises(core.ToolError, match="alpha_deg"):
        core.call("bolt_block_force", {"plane_dip_deg": 45, "phi_deg": 30, "alpha_deg": 120})
