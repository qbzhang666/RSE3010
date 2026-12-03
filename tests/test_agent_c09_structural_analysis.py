"""Chapter 9 (structural analysis) and Appendix C (stereographic net constructions) tools against the book.

Each golden value cites where the book prints it, so a failing test says which printed number disagrees.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402

# fig:crown-wedge-orientation and fig:joint-pyramid: three illustrative sets 65/070, 60/280, 40/180
SETS = {"plane1_dip_deg": 65, "plane1_dip_direction_deg": 70, "plane2_dip_deg": 60, "plane2_dip_direction_deg": 280,
        "plane3_dip_deg": 40, "plane3_dip_direction_deg": 180}
JA_JB = {"plane1_dip_deg": 60, "plane1_dip_direction_deg": 90, "plane2_dip_deg": 60, "plane2_dip_direction_deg": 210}


def test_pole_of_plane():
    # App C, fig:construct-plane-pole caption: plane 60/130, P at plunge 30, trend 310
    r = core.call("stereo_pole", {"dip_deg": 60, "dip_direction_deg": 130})
    assert r["pole_plunge_deg"] == pytest.approx(30, abs=0.5)
    assert r["pole_trend_deg"] == pytest.approx(310, abs=0.5)
    # App C, sec:construct-pole check: horizontal plane at the centre, vertical plane on the primitive
    assert core.call("stereo_pole", {"dip_deg": 0, "dip_direction_deg": 0})["net_radius"] == pytest.approx(0, abs=1e-9)
    assert core.call("stereo_pole", {"dip_deg": 90, "dip_direction_deg": 40, "net": "equal_area"})["net_radius"] == \
        pytest.approx(1, abs=1e-9)


def test_strike_conversion():
    # App C, sec:net-setup: dip direction = strike + 90 under the right-hand rule
    assert core.call("stereo_strike_to_dip_direction", {"strike_deg": 40, "dip_deg": 60})["dip_direction_deg"] == \
        pytest.approx(130)
    assert core.call("stereo_strike_to_dip_direction", {"strike_deg": 300, "dip_deg": 60})["dip_direction_deg"] == \
        pytest.approx(30)
    # quadrant record N40E 60SE (strike 040), and the same plane written S40W 60SE (strike 220): both 60/130
    # (derived from sec:net-setup)
    for strike in (40, 220):
        r = core.call("stereo_strike_to_dip_direction", {"strike_deg": strike, "dip_deg": 60, "rule": "quadrant",
                                                          "dip_quadrant": "SE"})
        assert r["dip_direction_deg"] == pytest.approx(130)


def test_line_position():
    # App C, fig:construct-plane-pole: the pole of 60/130 is the line 30/310, so it plots where stereo_pole puts it
    for net in ("equal_angle", "equal_area"):
        p = core.call("stereo_pole", {"dip_deg": 60, "dip_direction_deg": 130, "net": net})
        q = core.call("stereo_line", {"trend_deg": 310, "plunge_deg": 30, "net": net})
        assert (q["net_x"], q["net_y"]) == pytest.approx((p["net_x"], p["net_y"]), abs=1e-9)
    # App C, sec:construct-line: a vertical line at the centre, a horizontal one on the primitive (derived)
    assert core.call("stereo_line", {"trend_deg": 0, "plunge_deg": 90})["net_radius"] == pytest.approx(0, abs=1e-9)
    assert core.call("stereo_line", {"trend_deg": 90, "plunge_deg": 0})["net_radius"] == pytest.approx(1, abs=1e-9)


def test_intersection_of_two_planes():
    # App C, fig:construct-intersection caption: 60/090 and 60/210 meet in beta = 41 deg, trend 150
    r = core.call("stereo_intersection", JA_JB)
    assert r["plunge_deg"] == pytest.approx(41, abs=0.5)
    assert r["trend_deg"] == pytest.approx(150, abs=0.5)
    # App C, sec:construct-intersection check: plunge cannot exceed the flatter dip
    assert r["plunge_deg"] <= 60


def test_apparent_dip_equals_intersection_plunge():
    # fig:construct-intersection: I (41/150) lies in both planes, so each plane's apparent dip along 150 is 41
    for dd in (90, 210):
        r = core.call("stereo_apparent_dip", {"dip_deg": 60, "dip_direction_deg": dd, "section_azimuth_deg": 150})
        assert r["apparent_dip_deg"] == pytest.approx(41, abs=0.5)
    # along strike the apparent dip is zero and along the dip direction it is the true dip
    assert core.call("stereo_apparent_dip", {"dip_deg": 60, "dip_direction_deg": 90,
                                             "section_azimuth_deg": 0})["apparent_dip_deg"] == pytest.approx(0, abs=1e-9)


def test_angle_between():
    # App C, sec:construct-intersection check: I (41/150, printed) lies on both great circles, so the angle
    # between I and each plane is 0, and between I and each pole 90
    r = core.call("stereo_angle_between", {"line1_trend_deg": 150, "line1_plunge_deg": 41,
                                           "plane1_dip_deg": 60, "plane1_dip_direction_deg": 90})
    assert r["kind"] == "line_plane" and r["angle_deg"] == pytest.approx(0, abs=0.5)
    r = core.call("stereo_angle_between", {"line1_trend_deg": 150, "line1_plunge_deg": 41,
                                           "line2_trend_deg": 30, "line2_plunge_deg": 30})   # pole of 60/210
    assert r["angle_deg"] == pytest.approx(90, abs=0.5)
    # fig:construct-rotation: rotation keeps the angle to the axis, so P1 30/310 and P1' 54/341 (printed) are
    # equally far from the north-south axis
    a0 = core.call("stereo_angle_between", {"line1_trend_deg": 310, "line1_plunge_deg": 30,
                                            "line2_trend_deg": 0, "line2_plunge_deg": 0})["angle_deg"]
    a1 = core.call("stereo_angle_between", {"line1_trend_deg": 341, "line1_plunge_deg": 54,
                                            "line2_trend_deg": 0, "line2_plunge_deg": 0})["angle_deg"]
    assert a0 == pytest.approx(a1, abs=0.5)
    # sec:construct-angles step 3: the acute dihedral angle is the supplement of a pole angle above 90
    r = core.call("stereo_angle_between", {"plane1_dip_deg": 60, "plane1_dip_direction_deg": 90,
                                           "plane2_dip_deg": 60, "plane2_dip_direction_deg": 210})
    assert r["angle_deg"] > 90 and r["acute_angle_deg"] == pytest.approx(180 - r["angle_deg"])


@pytest.mark.parametrize("tr,pl,etr,epl,reentered", [
    # App C, fig:construct-rotation caption: 40 deg about the horizontal N-S axis raising the east side
    (310, 30, 341, 54, False),
    (80, 20, 260, 19, True),
])
def test_rotation(tr, pl, etr, epl, reentered):
    for axis, ang in ((0, -40), (180, 40)):      # the same rotation, described from either end of the axis
        r = core.call("stereo_rotate", {"angle_deg": ang, "axis_trend_deg": axis, "axis_plunge_deg": 0,
                                        "trend_deg": tr, "plunge_deg": pl})
        assert r["trend_deg"] == pytest.approx(etr, abs=0.6)
        assert r["plunge_deg"] == pytest.approx(epl, abs=0.6)
        assert r["re_entered"] is reentered


def test_rotation_of_a_plane_about_vertical_axis():
    # App C, sec:construct-rotation: rotation about a vertical axis is a change of trend only (derived)
    r = core.call("stereo_rotate", {"angle_deg": 30, "axis_trend_deg": 0, "axis_plunge_deg": 90,
                                    "dip_deg": 60, "dip_direction_deg": 130})
    assert r["dip_deg"] == pytest.approx(60)
    assert abs(((r["dip_direction_deg"] - 130 + 180) % 360) - 180) == pytest.approx(30)


def test_net_density_bias():
    # Ch 9, fig:net-density-bias caption: the half-radius circle is a quarter of the plot area and holds 40 per
    # cent of a uniform scatter on the equal-angle net, against the expected 25 on the equal-area net
    r = core.call("stereo_net_central_share", {"radius_fraction": 0.5})
    assert r["area_share_pct"] == pytest.approx(25)
    assert r["share_equal_angle_pct"] == pytest.approx(40, abs=0.5)
    assert r["share_equal_area_pct"] == pytest.approx(25, abs=0.5)
    # App C, sec:statistical-treatment-of-orientation-data: a counting circle of one tenth of the radius is one
    # per cent of the net area
    assert core.call("stereo_net_central_share", {"radius_fraction": 0.1})["share_equal_area_pct"] == \
        pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("cutoff,cap", [
    # Ch 9, fig:terzaghi-weight caption and App C: 1/sin 20 = 2.9, 1/sin 15 = 3.9
    (20, 2.9), (15, 3.9),
])
def test_terzaghi_cap(cutoff, cap):
    r = core.call("terzaghi_weight", {"cutoff_deg": cutoff, "delta_deg": 5})
    assert r["w"] == pytest.approx(cap, abs=0.05) and r["capped"] is True


def test_terzaghi_from_orientation():
    # App C Terzaghi step 1: delta = 90 - angle(pole, line); a joint dipping 80 in a vertical hole has delta 10,
    # below the 15 deg cut-off, so w = 3.9 (printed cap)
    r = core.call("terzaghi_weight", {"cutoff_deg": 15, "dip_deg": 80, "dip_direction_deg": 100,
                                      "line_trend_deg": 0, "line_plunge_deg": 90})
    assert r["delta_deg"] == pytest.approx(10)
    assert r["w"] == pytest.approx(3.9, abs=0.05)
    # w = 1/sin(delta) (eq. in sec:sampling-bias): delta 30 gives 2.0 uncapped
    assert core.call("terzaghi_weight", {"cutoff_deg": 20, "delta_deg": 30})["w"] == pytest.approx(2.0)


def test_portal_planar_sliding():
    # Ch 9, fig:portal-kinematics caption: on a 55/220 face, phi 35, J1 40/225 lies in the planar sliding zone;
    # J2 65/225 does not daylight
    face = {"face_dip_deg": 55, "face_dip_direction_deg": 220, "phi_deg": 35}
    r1 = core.call("kinematic_planar_sliding", {"dip_deg": 40, "dip_direction_deg": 225, **face})
    assert r1["possible"] is True
    r2 = core.call("kinematic_planar_sliding", {"dip_deg": 65, "dip_direction_deg": 225, **face})
    assert r2["possible"] is False and r2["daylights"] is False


def test_portal_wedge_sliding():
    # Ch 9, fig:portal-kinematics caption: I 41/150 of Ja 60/090 and Jb 60/210 lies between the friction circle
    # and the 70/135 face (phi 35), so the wedge can slide
    r = core.call("kinematic_wedge_sliding", {**JA_JB, "face_dip_deg": 70, "face_dip_direction_deg": 135,
                                              "phi_deg": 35})
    assert r["possible"] is True
    assert r["plunge_deg"] == pytest.approx(41, abs=0.5) and r["trend_deg"] == pytest.approx(150, abs=0.5)
    assert r["sliding_on"] == "both_planes"


def test_joint_pyramid_removability():
    # App C, fig:joint-pyramid caption: roof, only JP 111 is removable; sidewall striking north-south and opening
    # to the east, JP 010
    assert core.call("wedge_removability", {**SETS, "surface": "roof"})["removable_jp"] == ["111"]
    assert core.call("wedge_removability", {**SETS, "surface": "sidewall", "wall_facing_deg": 90})["removable_jp"] \
        == ["010"]
    # the same east-facing wall given as a general free surface
    assert core.call("wedge_removability", {**SETS, "surface": "general", "opening_trend_deg": 90,
                                            "opening_plunge_deg": 0})["removable_jp"] == ["010"]


@pytest.mark.parametrize("trend,vol,apex,vtol", [
    # Ch 9, fig:crown-wedge-orientation caption: 10 m span; worst 160 deg 215 m3, apex 6.2 m; best 070 deg 23 m3,
    # apex 2.9 m
    (160, 215, 6.2, 0.5), (70, 23, 2.9, 0.5),
])
def test_crown_wedge(trend, vol, apex, vtol):
    r = core.call("wedge_crown_geometry", {**SETS, "span_m": 10, "axis_trend_deg": trend, "unit_weight_kn_m3": 27})
    assert r["volume_m3"] == pytest.approx(vol, abs=vtol)
    assert r["apex_height_m"] == pytest.approx(apex, abs=0.05)
    # App C, sec:block-and-wedge-construction step 4: weight = volume x unit weight
    assert r["weight_kn"] == pytest.approx(27 * r["volume_m3"])
    assert r["removable_jp"] == "111"


def test_crown_wedge_cube_of_span():
    # Ch 9, sec:tunnel-wedges: doubling the span multiplies the weight of the similar wedge by eight
    a = core.call("wedge_crown_geometry", {**SETS, "span_m": 10, "axis_trend_deg": 70, "unit_weight_kn_m3": 27})
    b = core.call("wedge_crown_geometry", {**SETS, "span_m": 20, "axis_trend_deg": 70, "unit_weight_kn_m3": 27})
    assert b["weight_kn"] / a["weight_kn"] == pytest.approx(8.0)


def test_crown_wedge_bolts_free_fall():
    # App F, sec:seq-wedge steps 6-7 (FS = resisting / driving): a free-falling crown wedge with no clamping needs
    # T = FS x W. Derived: 23 m3 (fig:crown-wedge-orientation) x 27 kN/m3 x 1.5 = 932 kN, at 250 kN per bolt 4
    r = core.call("wedge_crown_geometry", {**SETS, "span_m": 10, "axis_trend_deg": 70, "unit_weight_kn_m3": 27,
                                           "fs_target": 1.5, "bolt_capacity_kn": 250})
    assert r["mode"] == "free_fall"
    assert r["bolt_force_kn"] == pytest.approx(23 * 27 * 1.5, rel=0.03)
    assert r["n_bolts"] == 4


def test_orientation_sweep():
    # Ch 9, fig:crown-wedge-orientation caption: worst 160 deg (215 m3, apex 6.2 m), best 070 deg (23 m3, apex
    # 2.9 m); rotation alone reduces the wedge ninefold
    r = core.call("wedge_crown_orientation_sweep", {**SETS, "span_m": 10})
    assert r["worst_trend_deg"] == pytest.approx(160, abs=1)
    assert r["best_trend_deg"] == pytest.approx(70, abs=1)
    assert r["worst_volume_m3"] == pytest.approx(215, abs=0.5)
    assert r["best_volume_m3"] == pytest.approx(23, abs=0.5)
    assert r["worst_apex_height_m"] == pytest.approx(6.2, abs=0.05)
    assert r["best_apex_height_m"] == pytest.approx(2.9, abs=0.05)
    assert round(r["volume_ratio"]) == 9


def test_refusals():
    # slope tests apply to a portal face or cut slope, not to an underground roof or wall (App A,
    # sec:structural-scripts; Ch 9, sec:structural-software)
    with pytest.raises(core.ToolError, match="roof"):
        core.call("kinematic_planar_sliding", {"dip_deg": 50, "dip_direction_deg": 180, "face_dip_deg": 0,
                                               "face_dip_direction_deg": 0, "phi_deg": 30, "surface": "roof"})
    with pytest.raises(core.ToolError, match="roof"):
        core.call("kinematic_wedge_sliding", {**JA_JB, "face_dip_deg": 70, "face_dip_direction_deg": 135,
                                              "phi_deg": 35, "surface": "roof"})
    with pytest.raises(core.ToolError, match="sidewall"):
        core.call("kinematic_planar_sliding", {"dip_deg": 40, "dip_direction_deg": 225, "face_dip_deg": 90,
                                               "face_dip_direction_deg": 220, "phi_deg": 35, "surface": "sidewall"})
    with pytest.raises(core.ToolError, match="wedge_removability"):
        core.call("kinematic_wedge_sliding", {**JA_JB, "face_dip_deg": 90, "face_dip_direction_deg": 135,
                                              "phi_deg": 35, "surface": "sidewall"})
    # parallel planes have no line of intersection
    with pytest.raises(core.ToolError, match="parallel"):
        core.call("stereo_intersection", {"plane1_dip_deg": 70, "plane1_dip_direction_deg": 45,
                                          "plane2_dip_deg": 70, "plane2_dip_direction_deg": 45})
    # three planes sharing a line (or two parallel) form no tetrahedron: the faces never close
    with pytest.raises(core.ToolError, match="tetrahedral"):
        core.call("wedge_crown_geometry", {**SETS, "plane3_dip_deg": 65, "plane3_dip_direction_deg": 70,
                                           "span_m": 10, "axis_trend_deg": 0, "unit_weight_kn_m3": 27})
    with pytest.raises(core.ToolError, match="tetrahedral"):
        core.call("wedge_removability", {**SETS, "plane3_dip_deg": 65, "plane3_dip_direction_deg": 70,
                                         "surface": "roof"})
    # a sliding wedge needs the limit-equilibrium analysis, not T = FS x W (App F, sec:seq-wedge steps 4-7).
    # Sets 70/000, 60/090, 40/045 all dip to the north-east. The removable roof block, JP 001, is found by the
    # App C emptiness test (sec:block-and-wedge-construction; checked independently by sampling directions); it
    # rests on planes 1 and 2, and by the book's rule (sec:mode-and-orientation) it slides along their line of
    # intersection, which plunges 55.7 deg, more steeply than a typical friction angle, and daylights in the roof
    sliding = {"plane1_dip_deg": 70, "plane1_dip_direction_deg": 0, "plane2_dip_deg": 60,
               "plane2_dip_direction_deg": 90, "plane3_dip_deg": 40, "plane3_dip_direction_deg": 45}
    r = core.call("wedge_removability", {**sliding, "surface": "roof"})
    assert r["removable_jp"] == ["001"]
    assert r["mode"] == "two_plane_sliding" and r["sliding_planes"] == [1, 2]
    i12 = core.call("stereo_intersection", {k: sliding[k] for k in list(sliding)[:4]})
    assert r["sliding_plunge_deg"] == pytest.approx(i12["plunge_deg"])
    # sec:mode-and-orientation: sliding only if the line plunges more steeply than phi; without phi undetermined
    assert r["moves_under_gravity"] is None
    assert core.call("wedge_removability", {**sliding, "surface": "roof", "phi_deg": 35})["moves_under_gravity"] is True
    assert core.call("wedge_removability", {**sliding, "surface": "roof", "phi_deg": 60})["moves_under_gravity"] is False
    # the free-falling roof wedge of fig:joint-pyramid moves whatever the friction angle
    assert core.call("wedge_removability", {**SETS, "surface": "roof"})["moves_under_gravity"] is True
    with pytest.raises(core.ToolError, match="limit-equilibrium"):
        core.call("wedge_crown_geometry", {**sliding, "span_m": 10, "axis_trend_deg": 70, "unit_weight_kn_m3": 27,
                                           "fs_target": 1.5})
    # self-contradictory quadrant record, and convention mix-ups
    with pytest.raises(core.ToolError, match="self-contradictory"):
        core.call("stereo_strike_to_dip_direction", {"strike_deg": 45, "dip_deg": 60, "rule": "quadrant",
                                                     "dip_quadrant": "NE"})
    with pytest.raises(core.ToolError, match="quadrant"):
        core.call("stereo_strike_to_dip_direction", {"strike_deg": 45, "dip_deg": 60, "rule": "quadrant"})
    # Terzaghi: delta and orientations together, or neither
    with pytest.raises(core.ToolError, match="not both"):
        core.call("terzaghi_weight", {"cutoff_deg": 15, "delta_deg": 10, "dip_deg": 80, "dip_direction_deg": 0,
                                      "line_trend_deg": 0, "line_plunge_deg": 90})
    with pytest.raises(core.ToolError, match="give delta_deg"):
        core.call("terzaghi_weight", {"cutoff_deg": 15})
    # rotation needs one line or one plane; angle needs two items; a sidewall needs its facing
    with pytest.raises(core.ToolError, match="either a line"):
        core.call("stereo_rotate", {"angle_deg": 40, "axis_trend_deg": 0, "axis_plunge_deg": 0})
    with pytest.raises(core.ToolError, match="exactly two"):
        core.call("stereo_angle_between", {"line1_trend_deg": 10, "line1_plunge_deg": 20})
    with pytest.raises(core.ToolError, match="wall_facing_deg"):
        core.call("wedge_removability", {**SETS, "surface": "sidewall"})
    # the number of bolts needs the target factor of safety; a density is not a unit weight
    with pytest.raises(core.ToolError, match="fs_target"):
        core.call("wedge_crown_geometry", {**SETS, "span_m": 10, "axis_trend_deg": 70, "unit_weight_kn_m3": 27,
                                           "bolt_capacity_kn": 250})
    with pytest.raises(core.ToolError, match="unit_weight_kn_m3"):
        core.call("wedge_crown_geometry", {**SETS, "span_m": 10, "axis_trend_deg": 70, "unit_weight_kn_m3": 2700})
