"""Appendix E (material constants) and Appendix G (codes and standards) tools against the book's printed values.

Appendix E is backmatter/appendix-g-material-constants.tex and Appendix G is backmatter/appendix-i-codes-standards.tex
(file names keep the draft letters). Each golden value cites the table or paragraph that prints it; a value derived
by hand from a printed relation says so.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geo_platform.agent import core  # noqa: E402


# ---------------------------------------------------------------- intact rock

@pytest.mark.parametrize("rock,sci,ei,nu,gam", [
    # App E, Table tab:intact-props, rows as printed
    ("Granite", (100, 250), (40, 70), (0.15, 0.25), (26, 27)),
    ("Sandstone", (20, 170), (5, 40), (0.15, 0.30), (22, 26)),
    ("mudstone", (5, 100), (2, 20), (0.20, 0.35), (22, 26)),
    ("Shale / mudstone", (5, 100), (2, 20), (0.20, 0.35), (22, 26)),
    ("slate", (60, 250), (20, 60), (0.15, 0.25), (26, 28)),
])
def test_intact_rows(rock, sci, ei, nu, gam):
    r = core.call("constants_intact_rock", {"rock_type": rock})
    assert (r["sigma_ci_min_mpa"], r["sigma_ci_max_mpa"]) == sci
    assert (r["ei_min_gpa"], r["ei_max_gpa"]) == ei
    assert (r["nu_min"], r["nu_max"]) == pytest.approx(nu)
    assert (r["unit_weight_min_kn_m3"], r["unit_weight_max_kn_m3"]) == gam


@pytest.mark.parametrize("rock,lo,hi,tol", [
    # App E, sec:intact-rock-and-hoek-brown-constants text (lines 59-62): MR taken end for end is "roughly 200 to 400
    # for shale and mudstone, 280 to 670 for limestone, and 280 to 400 for granite"
    ("shale", 200, 400, 1),
    ("limestone", 280, 670, 4),
    ("granite", 280, 400, 1),
    # the printed "230 to 250 for sandstone" and "280 to 400 for ... gneiss" disagree with the table taken end for
    # end (book_issues); tested against the end-for-end relation: derived from tab:intact-props,
    # sandstone 40000/170 = 235.3 and 5000/20 = 250; gneiss 70000/250 = 280 and 30000/80 = 375
    ("sandstone", 235.3, 250, 0.1),
    ("gneiss", 280, 375, 0.1),
])
def test_modulus_ratio_end_for_end(rock, lo, hi, tol):
    r = core.call("constants_intact_rock", {"rock_type": rock})
    assert r["mr_min"] == pytest.approx(lo, abs=tol)
    assert r["mr_max"] == pytest.approx(hi, abs=tol)


def test_ei_from_modulus_ratio():
    # derived from eq. E_i = MR sigma_ci in sec:intact-rock-and-hoek-brown-constants with the printed limestone MR
    # 280 to 670: sigma_ci = 100 MPa -> E_i = 28 to 67 GPa
    r = core.call("constants_intact_rock", {"rock_type": "limestone", "sigma_ci_mpa": 100})
    assert r["ei_est_min_gpa"] == pytest.approx(28.0, abs=0.1)
    assert r["ei_est_max_gpa"] == pytest.approx(67.0, abs=0.5)
    # Ch 11, sec:design-data-and-stress-calculation (c11 line 1004): sandstone 30 000/110 = 273; App E end-for-end
    # range 235-250, so the measured ratio is above it (the book's "within the range" is a recorded book issue)
    r = core.call("constants_intact_rock", {"rock_type": "sandstone", "sigma_ci_mpa": 110, "ei_gpa": 30})
    assert r["mr_measured"] == pytest.approx(273, abs=0.5)
    assert r["mr_check"] == "above"


def test_intact_plausibility():
    # App E, Table tab:intact-props, granite sigma_ci 100-250 MPa: 320 MPa is above, E_i 55 GPa within 40-70
    r = core.call("constants_intact_rock", {"rock_type": "granite", "sigma_ci_mpa": 320, "ei_gpa": 55})
    assert r["checks"] == {"sigma_ci_mpa": "above", "ei_gpa": "within"}
    assert r["implausible"] == ["sigma_ci_mpa"] and r["plausible"] is False
    # sandstone unit weight 22-26 kN/m3: 2450 kg/m3 x 9.81/1000 = 24.0 kN/m3 is within
    r = core.call("constants_intact_rock", {"rock_type": "sandstone", "unit_weight_kn_m3": 24.03})
    assert r["plausible"] is True


# ---------------------------------------------------------------- m_i

@pytest.mark.parametrize("rock,mi", [
    # App E, Table tab:mi
    ("Granite", 32), ("granodiorite", 29), ("Gabbro", 27), ("Greywacke", 18), ("graywacke", 18),
    ("Claystone", 4), ("Limestone, crystalline", 12), ("micritic limestone", 9), ("Quartzite", 20),
    ("Amphibolite", 26), ("Chalk", 7),
    # Ch 11, Table tab:mi_values (c11 lines 711-712), the rows App E does not print: mudstone 4 +/- 2, shale 6 +/- 2
    ("mudstone", 4), ("Shale", 6),
])
def test_mi(rock, mi):
    assert core.call("constants_hb_mi", {"rock_type": rock})["mi"] == mi


def test_mi_foliated_and_chapter11_notes():
    # App E, tab:mi caption: anisotropic rocks quoted for loading normal to the fabric
    r = core.call("constants_hb_mi", {"rock_type": "schist"})
    assert r["mi"] == 12 and any("fabric" in n for n in r["notes"])
    r = core.call("constants_hb_mi", {"rock_type": "shale"})
    assert any("tab:mi_values" in n for n in r["notes"])


# ---------------------------------------------------------------- joints and soils

def test_joint_basic_friction():
    # App E, Table tab:joint: sandstone 26-35, chalk 30-41, shale 27-32; clay gouge infill 10-20 deg (text)
    r = core.call("constants_joint_basic_friction", {"rock_type": "Sandstone"})
    assert (r["phi_b_min_deg"], r["phi_b_max_deg"]) == (26, 35)
    r = core.call("constants_joint_basic_friction", {"rock_type": "shale"})
    assert (r["phi_b_min_deg"], r["phi_b_max_deg"]) == (27, 32)
    r = core.call("constants_joint_basic_friction", {"rock_type": "chalk", "infilled": True})
    assert (r["phi_b_min_deg"], r["phi_b_max_deg"]) == (30, 41)
    assert (r["phi_infill_min_deg"], r["phi_infill_max_deg"], r["governs"]) == (10, 20, "infill")


def test_soil_rows():
    # App E, Table tab:soil-params: dense sand phi' 35-45, E' 50-150 MPa
    r = core.call("constants_soil_parameters", {"soil": "dense sand"})
    assert (r["phi_min_deg"], r["phi_max_deg"], r["e_min_mpa"], r["e_max_mpa"]) == (35, 45, 50, 150)
    # derived from the tab:soil-params caption ("three to five times the values of E'"): 3 x 50 = 150, 5 x 150 = 750
    assert (r["e0_min_mpa"], r["e0_max_mpa"]) == (150, 750)
    # clay row chosen by s_u: soft below about 40 kPa and stiff above about 75 kPa (caption)
    r = core.call("constants_soil_parameters", {"soil": "clay", "su_kpa": 30})
    assert r["soil"] == "soft clay" and (r["su_min_kpa"], r["su_max_kpa"]) == (20, 40)
    r = core.call("constants_soil_parameters", {"soil": "clay", "su_kpa": 100})
    assert r["soil"] == "stiff clay" and (r["c_min_kpa"], r["c_max_kpa"]) == (5, 30)


@pytest.mark.parametrize("soil,su,row", [
    # App E, Table tab:soil-params rows: soft clay s_u 20--40 kPa, stiff clay 75--150 kPa (both ends printed)
    ("clay", 40, "soft clay"), ("soft clay", 40, "soft clay"),
    ("clay", 75, "stiff clay"), ("stiff clay", 75, "stiff clay"), ("clay", 150, "stiff clay"),
])
def test_clay_row_boundaries(soil, su, row):
    assert core.call("constants_soil_parameters", {"soil": soil, "su_kpa": su})["soil"] == row
    vl = core.call("constants_volume_loss", {"method": "closed_face", "ground": soil, "su_kpa": su})
    assert vl["ground"] == row


# ---------------------------------------------------------------- support and concrete

def test_support_capacity():
    # App E, Table tab:support-props
    r = core.call("constants_support_capacity", {"element": "grouted rebar 25 mm"})
    assert (r["capacity_min_kn"], r["capacity_max_kn"], r["capacity_unit"]) == (200, 280, "kN")
    r = core.call("constants_support_capacity", {"element": "fully grouted rebar 25mm"})
    assert (r["capacity_min_kn"], r["capacity_max_kn"]) == (200, 280)
    r = core.call("constants_support_capacity", {"element": "Energy-absorbing bolt"})
    assert (r["energy_min_kj"], r["energy_max_kj"]) == (20, 50)
    r = core.call("constants_support_capacity", {"element": "chain-link mesh"})
    assert (r["capacity_min_kn_m"], r["capacity_max_kn_m"], r["capacity_unit"]) == (30, 60, "kN/m")
    # friction bolt (split set) 40-100 kN; expandable friction bolt 100-200 kN named in the note
    r = core.call("constants_support_capacity", {"element": "friction bolt"})
    assert (r["capacity_min_kn"], r["capacity_max_kn"]) == (40, 100)
    assert any("expandable" in n for n in r["notes"])


def test_steel_set_ranges():
    # App E, sec:support-elements-and-concrete: E 200-210 GPa, f_y 275-355 MPa, A 30-80 cm2, spacing 0.75-1.5 m
    r = core.call("constants_steel_set_ranges", {"area_cm2": 59, "spacing_m": 2.0})
    assert (r["es_min_gpa"], r["es_max_gpa"], r["yield_min_mpa"], r["yield_max_mpa"]) == (200, 210, 275, 355)
    assert r["checks"] == {"area_cm2": "within", "spacing_m": "above"}


@pytest.mark.parametrize("age,lo,hi", [
    # App E, sec:support-elements-and-concrete (lines 299-301): 0.2-0.5 MPa at 1 h, 1-3 at 3 h, 5-10 at 12 h,
    # 15-25 at one day
    (1, 0.2, 0.5), (3, 1, 3), (12, 5, 10), (24, 15, 25),
])
def test_sprayed_concrete_early(age, lo, hi):
    r = core.call("constants_sprayed_concrete_early", {"age_h": age})
    assert (r["strength_min_mpa"], r["strength_max_mpa"]) == pytest.approx((lo, hi))


def test_sprayed_concrete_one_day_mid_range():
    # Ch 18, fig:shotcrete-scc-age caption: at one day sigma_cc = 20 MPa, E_c = 10 GPa, "mid-range of Appendix E";
    # App E: about 10 GPa at one day
    r = core.call("constants_sprayed_concrete_early", {"age_h": 24})
    assert r["strength_mid_mpa"] == pytest.approx(20.0)
    assert r["modulus_min_gpa"] == r["modulus_max_gpa"] == 10
    r = core.call("constants_sprayed_concrete_early", {"age_h": 6})
    assert r["printed_age_h"] == [3, 12] and (r["strength_min_mpa"], r["strength_max_mpa"]) == (1, 10)


def test_sprayed_concrete_28_days():
    # App E lines 294 and 302-303: specified 30-45 MPa at 28 days (not a point of the accelerated series);
    # modulus 25-30 GPa at 28 days
    r = core.call("constants_sprayed_concrete_early", {"age_h": 672})
    assert (r["specified_strength_min_mpa"], r["specified_strength_max_mpa"]) == (30, 45)
    assert (r["modulus_min_gpa"], r["modulus_max_gpa"]) == (25, 30)
    assert "strength_min_mpa" not in r and any("15 to 30" in n for n in r["notes"])


def test_lining_concrete():
    # App E: sprayed concrete 30-45 MPa at 28 days, 25-30 GPa; segments 45-60 MPa with 30-45 kg/m3 of fibre
    r = core.call("constants_lining_concrete", {"material": "sprayed_concrete"})
    assert (r["strength_min_mpa"], r["strength_max_mpa"], r["modulus_min_gpa"], r["modulus_max_gpa"]) == (30, 45, 25, 30)
    r = core.call("constants_lining_concrete", {"material": "precast_segment"})
    assert (r["strength_min_mpa"], r["strength_max_mpa"], r["fibre_min_kg_m3"], r["fibre_max_kg_m3"]) == (45, 60, 30, 45)


def test_accelerated_design_strength():
    # derived from the text in sec:support-elements-and-concrete (lines 294-297: loss 15 to 30 per cent relative to
    # the unaccelerated mix, allowed in the design strength); the book prints no equation, and f_design = f_spec (1 - r)
    # is the reading of that text: 40 MPa specified -> 28 to 34 MPa; a 20 per cent loss -> 32 MPa
    r = core.call("constants_accelerated_design_strength", {"f_spec_mpa": 40})
    assert (r["f_design_min_mpa"], r["f_design_max_mpa"]) == pytest.approx((28.0, 34.0))
    assert core.call("constants_accelerated_design_strength",
                     {"f_spec_mpa": 40, "reduction_pct": 20})["f_design_mpa"] == pytest.approx(32.0)


# ---------------------------------------------------------------- volume loss and conversions

def test_volume_loss_rows():
    # App E, Table tab:volume-loss
    r = core.call("constants_volume_loss", {"method": "closed_face", "ground": "sand below water"})
    assert (r["vl_min_pct"], r["vl_max_pct"], r["k_min"], r["k_max"]) == (0.5, 1.5, 0.25, 0.35)
    r = core.call("constants_volume_loss", {"method": "open_face", "ground": "stiff clay"})
    assert (r["vl_min_pct"], r["vl_max_pct"], r["k_min"], r["k_max"]) == (1.0, 3.0, 0.5, 0.5)
    # clay chosen by s_u (tab:soil-params caption); i = K z0 (tab:volume-loss caption), z0 = 20 + 6/2 = 23 m
    r = core.call("constants_volume_loss", {"method": "closed_face", "ground": "clay", "su_kpa": 100, "z0_m": 23})
    assert r["ground"] == "stiff clay"
    assert (r["i_min_m"], r["i_max_m"]) == pytest.approx((9.2, 11.5))


@pytest.mark.parametrize("v,a,b,out", [
    # App E, sec:settlement-parameters-and-conversions
    (1, "mpa", "kgf_cm2", 10.2), (1, "mpa", "psi", 145), (1, "bar", "kpa", 100), (1, "m_water", "kpa", 9.81),
    (1, "tonne_force", "kn", 9.81), (1, "mn_m2", "mpa", 1),
])
def test_convert(v, a, b, out):
    assert core.call("constants_convert", {"value": v, "from_unit": a, "to_unit": b})["converted"] == pytest.approx(out)


# ---------------------------------------------------------------- Appendix G

def test_codes_by_subject_and_chapter():
    # App G, Table tab:codes-map
    r = core.call("codes_for_subject", {"subject": "rock_bolts_surface_support"})
    assert r["documents"] == ["EN 1997-3", "EN 14487"]
    r = core.call("codes_for_subject", {"chapter": 22})
    assert r["documents"] == ["AS 2187.2", "DIN 4150-3", "BS 5228-2", "BS 6472-1"]
    r = core.call("codes_for_subject", {"chapter": 28})        # risk and digital rows both name Chapter 28
    assert {x["subject"] for x in r["rows"]} == {"risk_approvals_delivery", "digital_information"}
    r = core.call("codes_for_subject", {"chapter": 11})        # rows print chapters 10--12
    assert r["documents"] == ["EN 1997-2"]
    r = core.call("codes_for_subject", {"subject": "ground_movement_observational"})
    assert r["rows"][0]["documents"] == ["EN 1997-1 (observational method)"]
    r = core.call("codes_for_subject", {"subject": "linings"})
    assert r["documents"][0] == "EN 1992-1-1"


def test_codes_document_lookup():
    # App G, Table tab:codes-map: EN 1997-3 for rock bolts (Ch 18) and ground improvement (Ch 25)
    r = core.call("codes_document_lookup", {"document": "EN1997-3:2024", "chapter": 19})
    assert r["chapters"] == [18, 25] and r["listed_for_chapter"] is False
    r = core.call("codes_document_lookup", {"document": "iso 55000"})
    assert r["chapters"] == [27]
    # AS 2187.2 (Ch 22) with an edition year; EN 14487 is cited by its parts (en14487part1, en14487part2, line 43)
    r = core.call("codes_document_lookup", {"document": "AS 2187.2-2006", "chapter": 18})
    assert r["document"] == "AS 2187.2" and r["chapters"] == [22] and r["listed_for_chapter"] is False
    r = core.call("codes_document_lookup", {"document": "EN 14487-1"})
    assert r["document"] == "EN 14487" and r["chapters"] == [18]


# ---------------------------------------------------------------- refusals

def test_refusals():
    with pytest.raises(core.ToolError, match="texture"):
        core.call("constants_hb_mi", {"rock_type": "limestone"})
    with pytest.raises(core.ToolError, match="interpolate by texture"):
        core.call("constants_hb_mi", {"rock_type": "dolerite"})
    with pytest.raises(core.ToolError, match="not printed"):
        core.call("constants_intact_rock", {"rock_type": "dolerite"})
    with pytest.raises(core.ToolError, match="not printed"):          # tab:joint prints shale, not mudstone
        core.call("constants_joint_basic_friction", {"rock_type": "mudstone"})
    with pytest.raises(core.ToolError, match="firm clay"):
        core.call("constants_volume_loss", {"method": "closed_face", "ground": "clay", "su_kpa": 55})
    with pytest.raises(core.ToolError, match="firm clay"):
        core.call("constants_soil_parameters", {"soil": "clay", "su_kpa": 60})
    with pytest.raises(core.ToolError, match="contradicts"):
        core.call("constants_soil_parameters", {"soil": "soft clay", "su_kpa": 120})
    with pytest.raises(core.ToolError, match="no row"):
        core.call("constants_volume_loss", {"method": "open_face", "ground": "sand below water"})
    with pytest.raises(core.ToolError, match="not printed"):          # only sand below the water table is printed
        core.call("constants_volume_loss", {"method": "closed_face", "ground": "sand"})
    with pytest.raises(core.ToolError, match="needs su_kpa"):
        core.call("constants_volume_loss", {"method": "closed_face", "ground": "clay"})
    with pytest.raises(core.ToolError, match="prints no value"):      # series printed to one day, then 28 days
        core.call("constants_sprayed_concrete_early", {"age_h": 48})
    with pytest.raises(core.ToolError, match="no strength"):
        core.call("constants_accelerated_design_strength", {"f_spec_mpa": 40, "reduction_pct": 120})
    with pytest.raises(core.ToolError, match="pressure"):
        core.call("constants_convert", {"value": 1, "from_unit": "mpa", "to_unit": "kn"})
    with pytest.raises(core.ToolError, match="maps no document"):
        core.call("codes_for_subject", {"chapter": 24})
    with pytest.raises(core.ToolError, match="either"):
        core.call("codes_for_subject", {"subject": "linings", "chapter": 19})
    with pytest.raises(core.ToolError, match="not listed"):
        core.call("codes_document_lookup", {"document": "EN 1536"})
    with pytest.raises(core.ToolError, match="not listed"):
        core.call("codes_document_lookup", {"document": "EN 1997-4"})
