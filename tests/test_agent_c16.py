"""Chapter 16 tools of the book agent against the book's printed values.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

DEEP = dict(p0_mpa=16.9, a_m=4.75, nu=0.22)
RING = dict(install_distance_m=3, ring_t_m=0.5, ring_fcc_mpa=60, ring_ec_gpa=40, ring_nu_c=0.25)


@pytest.mark.parametrize("em,phi,c,umax,us0,peq,fos", [
    # Ch 16, Table tab:ccm-worked-example, GSI 60 and GSI 30
    (13.52, 31.5, 2.85, 9.97, 6.2, 1.47, 4.3),
    (2.12, 23.8, 1.72, 126.9, 62.0, 2.27, 2.8),
])
def test_ccm_worked_example(em, phi, c, umax, us0, peq, fos):
    r = core.call("ccm_analyse", {**DEEP, "em_gpa": em, "phi_deg": phi, "c_mpa": c, **RING})
    assert r["u_max_mm"] == pytest.approx(umax, abs=0.05)
    assert r["us0_mm"] == pytest.approx(us0, abs=0.05)
    assert r["p_eq_mpa"] == pytest.approx(peq, abs=0.005)
    assert r["fos"] == pytest.approx(fos, abs=0.05)


def test_plastic_radius_with_and_without_lining():
    # Ch 16, fig:r3d-plastic-zone caption: R_p = 7.96 m (1.68a) with the lining, 11.17 m unsupported
    r = core.call("ccm_analyse", {**DEEP, "em_gpa": 2.12, "phi_deg": 23.8, "c_mpa": 1.72, **RING})
    assert r["rp_eq_m"] == pytest.approx(7.96, abs=0.01)
    assert r["rp0_m"] == pytest.approx(11.17, abs=0.01)


def test_ring_properties():
    # Ch 16 worked example: p_sm 6.32 MPa, k_s 945.5 MPa/m, u_sm 6.68 mm
    r = core.call("ccm_support_ring", {"a_m": 4.75, "t_m": 0.5, "fcc_mpa": 60, "ec_gpa": 40})
    assert (r["psm_mpa"], r["ks_mpa_per_m"], r["usm_mm"]) == pytest.approx((6.32, 945.5, 6.68), abs=0.05)


def test_panet_motorway():
    # Ch 16 motorway case: Panet profile 3 m behind the face of a 6 m radius tunnel, u* = 0.73
    assert core.call("ccm_longitudinal_profile", {"x_m": 3, "a_m": 6, "method": "panet"})["ustar"] == pytest.approx(0.73, abs=1e-6)


def test_kirsch_boundary():
    # Ch 16, sec:kirsch-solution: crown (3k - 1) p, springline (3 - k) p
    r = core.call("kirsch_stresses", {"sigma_v_mpa": 10, "k": 0.5, "theta_deg": 90})
    assert r["sigma_theta_mpa"] == pytest.approx(5.0)
    assert r["sigma_theta_springline_mpa"] == pytest.approx(25.0)
    r = core.call("kirsch_stresses", {"sigma_v_mpa": 10, "k": 0.5, "r_over_a": 3, "theta_deg": 0})
    assert r["sigma_theta_mpa"] == pytest.approx(10 * (0.75 * (1 + 1 / 9) + 0.25 * (1 + 3 / 81)), rel=1e-9)


def test_refusals():
    with pytest.raises(core.ToolError, match="hydrostatic"):
        core.call("ccm_analyse", {**DEEP, "em_gpa": 2.12, "phi_deg": 23.8, "c_mpa": 1.72, "k": 2.5, **RING})
    with pytest.raises(core.ToolError, match="nu"):
        core.call("ccm_ground_reaction", {**DEEP, "nu": 0.6, "em_gpa": 2.12, "phi_deg": 23.8, "c_mpa": 1.72})
    with pytest.raises(core.ToolError, match="ring needs"):
        core.call("ccm_analyse", {**DEEP, "em_gpa": 2.12, "phi_deg": 23.8, "c_mpa": 1.72, "install_distance_m": 3,
                                  "ring_t_m": 0.5})
