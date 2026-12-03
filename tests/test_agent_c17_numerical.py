"""Chapter 17 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402


@pytest.mark.parametrize("z0,k,i,smax", [
    # Ch 17, Table tab:teaching_example (D = 6 m, V_L = 1 per cent), all four rows
    (5, 0.5, 2.5, 45.1),
    (5, 0.25, 1.25, 90.2),
    (20, 0.5, 10.0, 11.3),
    (20, 0.25, 5.0, 22.6),
])
def test_teaching_example(z0, k, i, smax):
    r = core.call("trough_gaussian_greenfield", {"diameter_m": 6, "z0_m": z0, "k": k, "vl_pct": 1})
    assert r["i_m"] == pytest.approx(i, abs=0.005)
    assert r["s_max_mm"] == pytest.approx(smax, abs=0.05)
    # Ch 17, sec:worked-examples: V_s = 0.283 m2
    assert r["vs_m2"] == pytest.approx(0.283, abs=0.0005)


def test_shallow_cases_flagged():
    # Ch 17, fig:trough-cases caption: at z0 = 5 m the cover is below 1.5D and the Gaussian is indicative only
    r = core.call("trough_gaussian_greenfield", {"diameter_m": 6, "z0_m": 5, "k": 0.5, "vl_pct": 1})
    assert any("indicative" in n for n in r["notes"])
    r = core.call("trough_gaussian_greenfield", {"diameter_m": 6, "z0_m": 20, "k": 0.5, "vl_pct": 1})
    assert not any("indicative" in n for n in r["notes"])


def test_horizontal_strain_of_fig_gaussian_trough():
    # Ch 17, fig:gaussian-trough (6 m tunnel, z0 = 20 m, K = 0.5, V_L = 1 %; S_max 11.3 mm in tab:teaching_example).
    # Strain relations printed in Ch 26, sec:movement-field (c26-movement-monitoring.tex l.92-103): S_h = (y/z0) S_y,
    # eps_h = (S_y/z0)(y^2/i^2 - 1), S_max/z0 compressive over the axis, 2 e^-3/2 S_max/z0 at sqrt(3) i; zero at the
    # inflection point y = i (derived), where S = S_max e^-0.5.
    r = core.call("trough_gaussian_greenfield", {"diameter_m": 6, "z0_m": 20, "k": 0.5, "vl_pct": 1, "y_m": 10})
    assert r["eps_h_centre_microstrain"] == pytest.approx(-11.3 / 20 * 1000, abs=3)
    assert r["eps_h_max_tension_microstrain"] == pytest.approx(2 * math.exp(-1.5) * 11.3 / 20 * 1000, abs=2)
    assert r["y_max_tension_m"] == pytest.approx(10 * math.sqrt(3), abs=0.01)
    assert r["eps_h_y_microstrain"] == pytest.approx(0.0, abs=1e-6)
    assert r["s_y_mm"] == pytest.approx(11.3 * math.exp(-0.5), abs=0.05)
    assert r["sh_y_mm"] == pytest.approx(10 / 20 * 11.3 * math.exp(-0.5), abs=0.03)


def test_bounds_carry_both_grounds():
    # Ch 17, tab:teaching_example caption: assuming rock (K 0.25) rather than clay (K 0.5) doubles S_max;
    # z0 = 20 m rows: 11.3 and 22.6 mm, i 10.0 and 5.0 m
    r = core.call("trough_greenfield_bounds", {"diameter_m": 6, "z0_m": 20, "k_min": 0.25, "k_max": 0.5,
                                               "vl_min_pct": 1, "vl_max_pct": 1})
    assert (r["s_max_low_mm"], r["s_max_high_mm"]) == pytest.approx((11.3, 22.6), abs=0.05)
    assert (r["i_min_m"], r["i_max_m"]) == pytest.approx((5.0, 10.0))
    assert r["ratio_high_to_low"] == pytest.approx(2.0)


def test_parameter_ranges():
    # Ch 17, Table tab:k_values and Table tab:vl_values
    r = core.call("trough_parameter_ranges", {"ground": "granular", "excavation_method": "open_face_tbm_rock"})
    assert (r["k_min"], r["k_max"], r["vl_min_pct"], r["vl_max_pct"]) == (0.25, 0.45, 0.5, 2.0)
    r = core.call("trough_parameter_ranges", {"ground": "soft_clay"})
    assert (r["k_min"], r["k_max"]) == (0.5, 0.7)
    r = core.call("trough_parameter_ranges", {"excavation_method": "sprayed_concrete_soft_ground"})
    assert (r["vl_min_pct"], r["vl_max_pct"]) == (1.0, 3.0)
    # the five sources of volume loss are given for shielded tunnelling only (sec:gaussian-trough)
    assert not any("five sources" in n for n in r["notes"])
    r = core.call("trough_parameter_ranges", {"excavation_method": "closed_face_tbm_clay_or_sand"})
    assert any("five sources" in n for n in r["notes"])


def test_initial_stress_worked_example():
    # Ch 17, sec:worked-examples: sigma_v = 50 + 472.5 = 522.5 kPa; sigma_h 391.9 (in plane), 470.3 (out of plane)
    r = core.call("numerical_initial_stress", {"layer_thickness_m": [2.5, 40], "layer_gamma_kn_m3": [20, 21],
                                               "z_m": 25, "k_in_plane": 0.75, "k_out_of_plane": 0.9})
    assert r["layer_contributions_kpa"] == pytest.approx([50.0, 472.5])
    assert r["sigma_v_kpa"] == pytest.approx(522.5, abs=0.05)
    assert r["sigma_h_in_plane_kpa"] == pytest.approx(391.9, abs=0.05)
    assert r["sigma_h_out_of_plane_kpa"] == pytest.approx(470.3, abs=0.06)


def test_initial_stress_with_water_table():
    # derived from the rule in sec:worked-examples: the ratio applies to effective stress, pore pressure added after
    r = core.call("numerical_initial_stress", {"layer_thickness_m": [2.5, 40], "layer_gamma_kn_m3": [20, 21],
                                               "z_m": 25, "k_in_plane": 0.75, "water_table_m": 5})
    u = 9.81 * 20
    assert r["pore_pressure_kpa"] == pytest.approx(u)
    assert r["sigma_h_in_plane_kpa"] == pytest.approx(0.75 * (522.5 - u) + u)


def test_domain_extent_rule():
    # Ch 17, sec:model-extent-mesh and fig:model-domain: sides >= 5D from the centreline, base >= 5D below the
    # invert; for D = 6 m, z0 = 25 m (the figure's geometry) derived: 30 m, and 25 + 3 + 30 = 58 m below the surface
    r = core.call("model_extent_domain_check", {"diameter_m": 6, "z0_m": 25, "lateral_m": 30,
                                                "base_below_invert_m": 22})
    assert r["min_lateral_m"] == pytest.approx(30.0)
    assert r["min_model_depth_m"] == pytest.approx(58.0)
    assert r["lateral_ok"] is True and r["base_ok"] is False and r["adequate"] is False
    # Ch 17, sec:three-dimensional-staged: 3-D domains conventionally three to five diameters
    r = core.call("model_extent_domain_check", {"diameter_m": 6, "z0_m": 25, "analysis": "3d", "lateral_m": 20})
    assert r["min_lateral_m"] == pytest.approx(18.0) and r["adequate"] is True
    # Ch 17, sec:model-extent-mesh shallow cover: 1.4 m above the crown of a 7.2 m tunnel
    r = core.call("model_extent_domain_check", {"diameter_m": 7.2, "z0_m": 5.0})
    assert any("cover" in n for n in r["notes"])
    # sec:model-extent-mesh: a boundary within the trough truncates it; 3i = 3 x 0.5 x 25 = 37.5 m > 30 m (derived)
    r = core.call("model_extent_domain_check", {"diameter_m": 6, "z0_m": 25, "lateral_m": 30, "k": 0.5})
    assert r["lateral_ok"] is True and any("3i" in n for n in r["notes"])
    r = core.call("model_extent_domain_check", {"diameter_m": 6, "z0_m": 25, "lateral_m": 40, "k": 0.5})
    assert not any("3i" in n for n in r["notes"])


@pytest.mark.parametrize("nu,err", [
    # Ch 17, fig:extent-mesh caption: 3 per cent at R = 5D for nu = 0.3, 10 per cent for nu = 0.45
    (0.3, 3.0),
    (0.45, 10.0),
])
def test_lame_boundary_error(nu, err):
    r = core.call("model_extent_lame_check", {"a_m": 3, "boundary_r_m": 30, "nu": nu})
    assert r["r_over_d"] == pytest.approx(5.0)
    assert r["boundary_error_pct"] == pytest.approx(err, abs=0.5)


def test_lame_fe_comparison():
    # u_inf = p a (1 + nu)/E printed in the appendix of closed-form solutions (appendix-f-closed-form-solutions.tex
    # l.77); the bounded ratio u_R/u_inf is derived from the Lame thick-ring solution (not printed) and checked against
    # the fig:extent-mesh caption, which prints a 10 per cent loss at nu = 0.45, R = 5D
    r = core.call("model_extent_lame_check", {"a_m": 3, "boundary_r_m": 30, "nu": 0.45, "p_mpa": 1, "e_mpa": 1000,
                                              "fe_u_wall_mm": 3.915})
    assert r["u_wall_infinite_mm"] == pytest.approx(3 * 1.45, rel=1e-9)
    assert r["u_wall_bounded_mm"] == pytest.approx(3 * 1.45 * 0.90, rel=1e-3)
    assert r["fe_discrepancy_pct"] == pytest.approx(0.0, abs=0.05)
    # the 5 per cent target needs a boundary further out for nu = 0.45 than for nu = 0.3
    assert r["r_over_d_for_target"] > 5.0


def test_mesh_convergence_rule():
    # Ch 17, sec:model-extent-mesh: two densities, change below about five per cent (values derived from the rule;
    # the exact 5.0 boundary is not tested because the book says 'about')
    r = core.call("numerical_mesh_convergence_check", {"q_coarse": 21.5, "q_fine": 20.0})
    assert r["change_pct"] == pytest.approx(7.5) and r["adequate"] is False
    r = core.call("numerical_mesh_convergence_check", {"q_coarse": 20.5, "q_fine": 20.0})
    assert r["adequate"] is True


def test_surrogate_reproduces_parent_inside_range():
    # Ch 17, fig:surrogate: quadratic fitted to five runs of the closed-form convergence at GSI 30 over a narrow
    # cohesion range (run values from figures/ch17/surrogate.csv); the parent at c = 1.72 MPa is 126.9 mm
    # (Ch 16, tab:ccm-worked-example). The 1.72 run is held out.
    xs, ys = [1.45, 1.60, 1.90, 2.05], [151.701, 136.703, 114.961, 106.880]
    r = core.call("numerical_surrogate_quadratic", {"x_train": xs, "y_train": ys, "x_query": 1.72,
                                                    "x_holdout": [1.72], "y_holdout": [126.9]})
    assert r["y_pred"] == pytest.approx(126.9, abs=0.5)
    assert r["holdout_max_error_pct"] < 1.0


@pytest.mark.parametrize("args,family,dim", [
    # Ch 17, sec:discontinuum-hybrid: a modest number of governing blocks -> distinct element
    ({"geometry": "running_tunnel_uniform", "blocks": "few_governing"}, "distinct_element", "2d"),
    # hundreds of blocks -> equivalent continuum
    ({"geometry": "running_tunnel_uniform", "blocks": "hundreds"}, "continuum", "2d"),
    # sec:numerical-family: boundary element for elastic homogeneous ground without staging, quickest for the stress
    # field round a complex 3-D geometry
    ({"geometry": "junction", "yielding": False, "staged": False, "layered": False}, "boundary_element", "3d"),
    # spalling and blast damage -> combined finite-discrete
    ({"geometry": "running_tunnel_uniform", "fracturing": True}, "combined_finite_discrete", "2d"),
    # sec:three-dimensional-staged: junctions and cross-passages need 3-D
    ({"geometry": "cross_passage"}, "continuum", "3d"),
])
def test_method_screen(args, family, dim):
    r = core.call("numerical_method_screen", args)
    assert (r["family"], r["dimension"]) == (family, dim)


@pytest.mark.parametrize("args,model", [
    # Ch 17, tab:constitutive-models, one row each
    ({"ground": "soil", "depth_m": 20}, "mohr_coulomb"),
    ({"ground": "jointed_rock", "depth_m": 400}, "hoek_brown"),
    ({"ground": "soil", "depth_m": 20, "settlement_governs": True}, "hardening_soil_small_strain"),
    ({"ground": "brittle_rock", "depth_m": 1500, "high_stress": True}, "cwfs"),
    ({"ground": "squeezing_rock", "depth_m": 600}, "creep_viscoplastic"),
    # sec:scope-limits-numerical, 'Selecting and parameterising': unmeasured parameters -> simple model
    ({"ground": "soil", "depth_m": 20, "settlement_governs": True, "parameters_measured": False}, "mohr_coulomb"),
    # derived from sec:finite-element-modelling (Constitutive choice): over 5-25 m the equivalent Mohr-Coulomb fit
    # gives almost the same answer, so the tool keeps Mohr-Coulomb for rock at 25 m or less (its own switch)
    ({"ground": "jointed_rock", "depth_m": 20}, "mohr_coulomb"),
    ({"ground": "weak_rock", "depth_m": 15}, "mohr_coulomb"),
    # tab:constitutive-models: Mohr-Coulomb for weak rock only at low confinement; Hoek-Brown for rock masses at depth
    ({"ground": "weak_rock", "depth_m": 600}, "hoek_brown"),
])
def test_constitutive_choice(args, model):
    assert core.call("numerical_constitutive_choice", args)["model"] == model


@pytest.mark.parametrize("args,treatment", [
    # Ch 17, sec:finite-element-modelling, Groundwater paragraph (c17-numerical.tex l.364-372)
    ({"water_table_below_invert": True}, "dry_effective_stress"),
    ({"water_table_below_invert": False, "drainage_rapid": True}, "dry_effective_stress"),
    ({"water_table_below_invert": False}, "piezometric_surface"),
    ({"water_table_below_invert": False, "low_permeability": True, "question": "face_pore_pressure"},
     "coupled_hydro_mechanical"),
    # a piezometric surface only where the table is known and steady
    ({"water_table_below_invert": False, "table_known_steady": False}, "establish_hydrogeology_first"),
    # sec:coupled-analysis (l.657-661): drawdown settlement needs coupling whatever the permeability; long-term
    # load transfer to a lining needs it in low-permeability ground
    ({"water_table_below_invert": False, "question": "drawdown_settlement"}, "coupled_hydro_mechanical"),
    ({"water_table_below_invert": False, "low_permeability": True, "question": "long_term_lining_load"},
     "coupled_hydro_mechanical"),
])
def test_groundwater_treatment(args, treatment):
    assert core.call("numerical_groundwater_treatment", args)["treatment"] == treatment


def test_refusals():
    # tunnel not buried: axis above the crown level of the surface
    with pytest.raises(core.ToolError, match="not buried"):
        core.call("trough_gaussian_greenfield", {"diameter_m": 6, "z0_m": 2, "k": 0.5, "vl_pct": 1})
    with pytest.raises(core.ToolError, match="not buried"):
        core.call("model_extent_domain_check", {"diameter_m": 6, "z0_m": 3})
    with pytest.raises(core.ToolError, match="lower bound"):
        core.call("trough_greenfield_bounds", {"diameter_m": 6, "z0_m": 20, "k_min": 0.5, "k_max": 0.25,
                                               "vl_min_pct": 1, "vl_max_pct": 1})
    with pytest.raises(core.ToolError, match="ground type"):
        core.call("trough_parameter_ranges", {})
    with pytest.raises(core.ToolError, match="same number"):
        core.call("numerical_initial_stress", {"layer_thickness_m": [2.5], "layer_gamma_kn_m3": [20, 21],
                                               "z_m": 25, "k_in_plane": 0.75})
    with pytest.raises(core.ToolError, match="pore pressure exceeds"):
        core.call("numerical_initial_stress", {"layer_thickness_m": [10], "layer_gamma_kn_m3": [5],
                                               "z_m": 25, "k_in_plane": 0.75, "water_table_m": 0})
    with pytest.raises(core.ToolError, match="outside the opening"):
        core.call("model_extent_lame_check", {"a_m": 3, "boundary_r_m": 2, "nu": 0.3})
    with pytest.raises(core.ToolError, match="p_mpa and e_mpa"):
        core.call("model_extent_lame_check", {"a_m": 3, "boundary_r_m": 30, "nu": 0.3, "p_mpa": 1})
    with pytest.raises(core.ToolError, match="p_mpa and e_mpa"):
        core.call("model_extent_lame_check", {"a_m": 3, "boundary_r_m": 30, "nu": 0.3, "fe_u_wall_mm": 1})
    with pytest.raises(core.ToolError, match="undefined"):
        core.call("numerical_mesh_convergence_check", {"q_coarse": 1.0, "q_fine": 0.0})
    # fig:surrogate: a surrogate outside its sampled range is refused (cohesion 0.7 against runs at 1.45-2.05)
    with pytest.raises(core.ToolError, match="outside the sampled range"):
        core.call("numerical_surrogate_quadratic", {"x_train": [1.45, 1.6, 1.72, 1.9, 2.05],
                                                    "y_train": [151.7, 136.7, 126.9, 115.0, 106.9], "x_query": 0.7})
    with pytest.raises(core.ToolError, match="three distinct"):
        core.call("numerical_surrogate_quadratic", {"x_train": [1, 1, 2], "y_train": [1, 1, 2], "x_query": 1.5})
    # schema bounds: volume loss in per cent, Poisson's ratio below 0.5
    with pytest.raises(core.ToolError, match="vl_pct"):
        core.call("trough_gaussian_greenfield", {"diameter_m": 6, "z0_m": 20, "k": 0.5, "vl_pct": 100})
    with pytest.raises(core.ToolError, match="nu"):
        core.call("model_extent_lame_check", {"a_m": 3, "boundary_r_m": 30, "nu": 0.5})
