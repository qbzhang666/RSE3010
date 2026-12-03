"""Chapter 22: excavation methods and design philosophies.

Blast vibration by scaled distance (forward, inverse and the site regression), the transient vibration limits the
chapter quotes from DIN 4150-3, AS 2187.2 (with the BS 7385-2 curve) and BS 5228-2, continuous vibration attenuation
and the estimated vibration dose value, the effect of the disturbance factor D on rock mass strength and modulus,
the powder and drilling factors of a round, the excavation cycle, and the judgements the chapter teaches (perimeter
control, method family, design philosophy, analysis method by mechanism).

The continuous attenuation reuses geo_platform.vibration.attenuation and the disturbance tool reuses
geo_platform.rock (hb_constants, rock_mass_ucs, modulus_hd_generalised), the same code as the companion application
and the book's figure script (tools/figs/f8.py). The vibration criteria follow the interpolation of
f8.vibration_criteria; the scaled-distance relations are reimplemented from the printed equation.
"""

from __future__ import annotations

import math

import numpy as np

from ... import rock, vibration
from ..core import ToolError, tool

# ---------------------------------------------------------------------------
# Blast vibration by scaled distance (sec:vibration-environment)
# ---------------------------------------------------------------------------

NEAR_FIELD_CHARGE_LENGTHS = 3.0      # the book: "within a few charge lengths"; three is this tool's reading

SITE = {
    "site_k_mm_s": {"type": "number", "exclusiveMinimum": 0,
                    "description": "site constant K_v of v = K_v (R/sqrt(W))^-beta_v, for v in mm/s, R in m and W in "
                                   "kg (the constants are tied to these units)"},
    "site_beta": {"type": "number", "exclusiveMinimum": 0,
                  "description": "site attenuation exponent beta_v (positive; v falls as the scaled distance grows)"},
}

CHARGE_LENGTH = {"type": "number", "exclusiveMinimum": 0, "default": None,
                 "description": "length of the charge column (m); if given, the near-field limit is checked. The book "
                                "says only 'within a few charge lengths'; this tool ASSUMES three charge lengths and "
                                "refuses a receiver closer than 3 x charge length"}

SD_LOW_NOTE = ("scaled distance below 1 m/kg^0.5: close to the charge the point-charge relation is doubtful (a "
               "rule-of-thumb heuristic, not a limit printed in the book)")


def _near_field(distance_m, charge_length_m, what="the receiver is") -> None:
    if charge_length_m is not None and distance_m < NEAR_FIELD_CHARGE_LENGTHS * charge_length_m:
        raise ToolError(f"{what} {distance_m:g} m from a {charge_length_m:g} m long charge, within a few charge "
                        f"lengths (taken here as {NEAR_FIELD_CHARGE_LENGTHS:g}, an assumption: the book gives no "
                        "number): scaled distance relations break down where the charge cannot be treated as a "
                        "point; use a near-field model that integrates along the charge length (Chapter 22)")


@tool("blast_ppv_scaled_distance", chapters="22", book_ref="sec:vibration-environment",
      summary="Peak particle velocity of a blast from the square-root scaled distance R/sqrt(W) and site constants",
      params={"distance_m": {"type": "number", "exclusiveMinimum": 0,
                             "description": "distance R from the blast to the receiver (m)"},
              "charge_per_delay_kg": {"type": "number", "exclusiveMinimum": 0,
                                      "description": "charge weight W fired on ONE delay (kg), not the total charge "
                                                     "of the round"},
              **SITE,
              "charge_length_m": CHARGE_LENGTH,
              "limit_ppv_mm_s": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                 "description": "optional limit to compare with (mm/s)"}},
      returns={"scaled_distance_m_per_sqrt_kg": "R/sqrt(W) (m/kg^0.5)", "ppv_mm_s": "predicted peak particle "
               "velocity (mm/s)", "ratio": "ppv/limit, if a limit is given (-)"})
def blast_ppv_scaled_distance(distance_m, charge_per_delay_kg, site_k_mm_s, site_beta, charge_length_m=None,
                              limit_ppv_mm_s=None):
    """Scaled distance prediction of blast vibration (Chapter 22): v = K_v (R/sqrt(W))^(-beta_v), with W the charge
    per delay (the quantity that governs vibration, not the total charge) and K_v, beta_v site constants from a
    regression of log v on log(R/sqrt(W)). Units: v mm/s, R m, W kg. Empirical and site-specific; it breaks down
    within a few charge lengths of the charge: give charge_length_m and the tool refuses a receiver closer than
    three charge lengths (three is this tool's assumption for the book's 'a few')."""
    _near_field(distance_m, charge_length_m)
    sd = distance_m / math.sqrt(charge_per_delay_kg)
    v = site_k_mm_s * sd ** (-site_beta)
    out = {"scaled_distance_m_per_sqrt_kg": sd, "ppv_mm_s": v, "notes": []}
    if limit_ppv_mm_s is not None:
        out["ratio"] = v / limit_ppv_mm_s
        out["exceeds"] = v > limit_ppv_mm_s
    if sd < 1.0:
        out["notes"].append(SD_LOW_NOTE)
    if charge_length_m is None:
        out["notes"].append("charge length not given: the near-field limit (a few charge lengths) was not checked")
    return out


@tool("blast_charge_per_delay_limit", chapters="22", book_ref="sec:vibration-environment",
      summary="Largest charge per delay at a distance, or least distance for a charge, that keeps PPV within a limit",
      params={"limit_ppv_mm_s": {"type": "number", "exclusiveMinimum": 0,
                                 "description": "peak particle velocity limit at the receiver (mm/s)"},
              **SITE,
              "distance_m": {"type": "number", "exclusiveMinimum": 0, "default": None,
                             "description": "distance to the receiver (m); give this OR charge_per_delay_kg"},
              "charge_per_delay_kg": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                      "description": "charge per delay (kg), not the total charge of the round; give "
                                                     "this OR distance_m"},
              "charge_length_m": CHARGE_LENGTH},
      returns={"scaled_distance_required_m_per_sqrt_kg": "least scaled distance meeting the limit (m/kg^0.5)",
               "max_charge_per_delay_kg": "largest charge per delay at the given distance (kg)",
               "min_distance_m": "least distance for the given charge per delay (m)"})
def blast_charge_per_delay_limit(limit_ppv_mm_s, site_k_mm_s, site_beta, distance_m=None, charge_per_delay_kg=None,
                                 charge_length_m=None):
    """Inverse of the scaled distance relation (Chapter 22): the scaled distance that meets a limit is
    SD = (v_lim/K_v)^(-1/beta_v); the charge per delay at distance R is W = (R/SD)^2, and the distance for a charge
    W is R = SD sqrt(W). Give exactly one of distance_m and charge_per_delay_kg. Units mm/s, m, kg. Not valid within
    a few charge lengths: with charge_length_m the given or computed distance is checked (three lengths assumed)."""
    if (distance_m is None) == (charge_per_delay_kg is None):
        raise ToolError("give exactly one of distance_m (to get the charge per delay) and charge_per_delay_kg "
                        "(to get the distance)")
    sd = (limit_ppv_mm_s / site_k_mm_s) ** (-1.0 / site_beta)
    out = {"scaled_distance_required_m_per_sqrt_kg": sd, "notes": []}
    if distance_m is not None:
        _near_field(distance_m, charge_length_m)
        out["max_charge_per_delay_kg"] = (distance_m / sd) ** 2
    else:
        rmin = sd * math.sqrt(charge_per_delay_kg)
        _near_field(rmin, charge_length_m, "the least distance meeting the limit is")
        out["min_distance_m"] = rmin
    if sd < 1.0:
        out["notes"].append(SD_LOW_NOTE)
    if charge_length_m is None:
        out["notes"].append("charge length not given: the near-field limit (a few charge lengths) was not checked")
    out["notes"].append("electronic detonators let every hole fire on its own delay, which lowers the charge per "
                        "delay without lowering the total charge")
    return out


@tool("blast_site_regression", chapters="22", book_ref="sec:vibration-environment",
      summary="Site constants K_v and beta_v from monitored blasts: regression of log PPV on log scaled distance",
      params={"distances_m": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0}, "maxItems": 60,
                              "description": "distance of each monitored record (m)"},
              "charges_per_delay_kg": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0},
                                       "maxItems": 60, "description": "charge per delay of each record (kg)"},
              "ppvs_mm_s": {"type": "array", "items": {"type": "number", "exclusiveMinimum": 0}, "maxItems": 60,
                            "description": "measured peak particle velocity of each record (mm/s)"}},
      returns={"site_k_mm_s": "fitted K_v (mm/s)", "site_beta": "fitted beta_v (-)", "r2": "coefficient of "
               "determination of the log fit (-)", "n_records": "number of records", "sd_min_m_per_sqrt_kg":
               "smallest scaled distance fitted", "sd_max_m_per_sqrt_kg": "largest scaled distance fitted"})
def blast_site_regression(distances_m, charges_per_delay_kg, ppvs_mm_s):
    """Least-squares fit of log v = log K_v - beta_v log(R/sqrt(W)) to monitored blasts (Chapter 22): the site
    regression established from early blasts before the drive approaches sensitive receivers. Needs at least three
    records with different scaled distances; predictions outside the fitted range of scaled distance are
    extrapolations."""
    n = len(distances_m)
    if not (n == len(charges_per_delay_kg) == len(ppvs_mm_s)):
        raise ToolError("distances, charges and velocities must have the same number of records")
    if n < 3:
        raise ToolError(f"{n} records: a regression of log v on log scaled distance needs at least three")
    sd = np.asarray(distances_m, float) / np.sqrt(np.asarray(charges_per_delay_kg, float))
    x, y = np.log10(sd), np.log10(np.asarray(ppvs_mm_s, float))
    if np.ptp(x) < 1e-9:
        raise ToolError("all records share one scaled distance: the slope beta_v cannot be fitted")
    slope, icpt = np.polyfit(x, y, 1)
    if slope >= 0:
        raise ToolError(f"fitted slope {slope:.3g}: velocity does not fall with scaled distance, so the records do "
                        "not support a scaled distance law; check the data")
    yhat = icpt + slope * x
    ss_res, ss_tot = float(np.sum((y - yhat) ** 2)), float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    notes = ["constants valid for v in mm/s, R in m, W in kg, within the fitted range of scaled distance"]
    if n < 10:
        notes.append(f"only {n} records: treat the fit as preliminary")
    return {"site_k_mm_s": 10 ** icpt, "site_beta": -slope, "r2": r2, "n_records": n,
            "sd_min_m_per_sqrt_kg": float(sd.min()), "sd_max_m_per_sqrt_kg": float(sd.max()), "notes": notes}


# ---------------------------------------------------------------------------
# Transient vibration limits (tab:vibration-limits, fig:vibration-criteria)
# ---------------------------------------------------------------------------

_DIN = {"commercial_industrial": (20.0, 40.0, 50.0), "residential": (5.0, 15.0, 20.0),
        "sensitive_heritage": (3.0, 8.0, 10.0)}
_RECEIVERS = ["residential", "commercial_industrial", "sensitive_heritage", "human_comfort_sensitive_site",
              "human_comfort_occupied_non_sensitive", "perception", "complaint", "fresh_concrete"]
_STANDARDS = ["din_4150_3", "as_2187_2", "bs_5228_2"]
_ALLOWED = {"din_4150_3": ["residential", "commercial_industrial", "sensitive_heritage"],
            "as_2187_2": ["residential", "commercial_industrial", "human_comfort_sensitive_site",
                          "human_comfort_occupied_non_sensitive"],
            "bs_5228_2": ["perception", "complaint"]}


def _need_frequency(f, what):
    if f is None:
        raise ToolError(f"{what} depends on frequency: a limit quoted without its frequency is incomplete; give the "
                        "dominant frequency of the vibration")


@tool("vibration_transient_limit", chapters="22", book_ref="tab:vibration-limits",
      summary="Peak particle velocity limit for blast vibration under DIN 4150-3, AS 2187.2 (BS 7385-2) or BS 5228-2",
      params={"standard": {"type": "string", "enum": _STANDARDS,
                           "description": "the standard adopted for the project: din_4150_3 (cosmetic damage, "
                                          "foundation), as_2187_2 (Australian practice: human comfort, and cosmetic "
                                          "damage from the BS 7385-2 curve), bs_5228_2 (human response)"},
              "receiver": {"type": "string", "enum": _RECEIVERS,
                           "description": "receiver and response. residential, commercial_industrial, "
                                          "sensitive_heritage: COSMETIC DAMAGE to buildings (under as_2187_2 "
                                          "'residential' is the BS 7385-2 residential and light-framed curve and "
                                          "'commercial_industrial' means reinforced or framed industrial buildings "
                                          "only). AS 2187.2 HUMAN COMFORT: human_comfort_sensitive_site is the "
                                          "residential comfort limit (5 mm/s), human_comfort_occupied_non_sensitive "
                                          "the commercial and industrial one (25 mm/s). perception or complaint "
                                          "(BS 5228-2). fresh_concrete: the book gives no number (set for the "
                                          "project)"},
              "frequency_hz": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "dominant frequency of the vibration (Hz); needed for every damage "
                                              "limit"},
              "ppv_mm_s": {"type": "number", "minimum": 0, "default": None,
                           "description": "measured or predicted peak particle velocity to compare (mm/s)"}},
      returns={"limit_mm_s": "the limit (mm/s); for perception the upper end of the range",
               "limit_low_mm_s": "lower end of a range, where the table gives one (mm/s)",
               "limit_max_mm_s": "absolute maximum, where the standard gives one (mm/s)",
               "ratio": "ppv/limit (-)", "exceeds": "true if ppv > limit"})
def vibration_transient_limit(standard, receiver, frequency_hz=None, ppv_mm_s=None):
    """Indicative PPV thresholds for blast (short-term) vibration from Table tab:vibration-limits (Chapter 22).
    DIN 4150-3 at the foundation: 20/5/3 mm/s below 10 Hz for commercial/residential/sensitive, rising linearly to
    40/15/8 at 50 Hz and 50/20/10 at 100 Hz. AS 2187.2: human comfort 5 mm/s (95 % of blasts, 10 maximum) at a
    sensitive site such as a residence and 25 mm/s at an occupied non-sensitive (commercial, industrial) site;
    cosmetic damage from BS 7385-2, residential 15 mm/s at 4 Hz, 20 at 15 Hz, 50 at 40 Hz and above, reinforced or
    framed industrial 50 mm/s from 4 Hz. BS 5228-2: perception 0.14-0.3 mm/s, complaint likely at 1 mm/s. Damage
    limits need the frequency; name the standard with the limit. Human response usually binds before damage."""
    if receiver == "fresh_concrete":
        raise ToolError("the book prints no fresh-concrete value: the limit is lowest from initial set to about one "
                        "day after placing and rises with strength gain, and it is set for the project "
                        "(tab:vibration-limits); obtain the project's specified limit")
    if receiver not in _ALLOWED[standard]:
        raise ToolError(f"the book quotes no {standard} value for {receiver}; for {standard} use one of "
                        f"{_ALLOWED[standard]}")
    low = mx = None
    notes = []
    if standard == "din_4150_3":
        _need_frequency(frequency_hz, "a DIN 4150-3 damage limit")
        if frequency_hz < 1.0:
            notes.append(f"{frequency_hz:g} Hz: the book's table gives the value 'below 10 Hz', but the standard "
                         "itself covers 1 to 100 Hz; check DIN 4150-3 for such low frequencies")
        a, b, c = _DIN[receiver]
        f = min(frequency_hz, 100.0)
        if frequency_hz > 100.0:
            notes.append("above 100 Hz the 100 Hz value is used")
        lim = float(np.interp(f, [1.0, 10.0, 50.0, 100.0], [a, a, b, c]))
        notes.append("short-term vibration at the foundation, cosmetic damage")
    elif standard == "as_2187_2":
        if receiver == "human_comfort_sensitive_site":
            lim, mx = 5.0, 10.0
            notes.append("5 mm/s for 95 per cent of blasts, 10 mm/s maximum")
        elif receiver == "human_comfort_occupied_non_sensitive":
            lim = 25.0
        else:
            _need_frequency(frequency_hz, "the BS 7385-2 cosmetic damage curve adopted by AS 2187.2")
            if frequency_hz < 4.0:
                raise ToolError(f"{frequency_hz:g} Hz: the BS 7385-2 curve quoted by the book starts at 4 Hz")
            if receiver == "residential":
                lim = float(np.interp(frequency_hz, [4.0, 15.0, 40.0], [15.0, 20.0, 50.0]))
                notes.append("COSMETIC DAMAGE, residential and light-framed buildings, BS 7385-2 curve; the AS "
                             "2187.2 human comfort limit at a residence is about 5 mm/s "
                             "(receiver human_comfort_sensitive_site) and usually binds")
            else:
                lim = 50.0
                notes.append("COSMETIC DAMAGE, reinforced or framed industrial buildings only (BS 7385-2); the book "
                             "quotes no AS value for unframed commercial buildings; the human comfort limit at a "
                             "commercial or industrial site is 25 mm/s (human_comfort_occupied_non_sensitive)")
    else:
        if receiver == "perception":
            low, lim = 0.14, 0.3
            notes.append("perception range 0.14-0.3 mm/s; limit_mm_s is the upper end")
        else:
            lim = 1.0
            notes.append("complaint likely without prior warning, residential")
    out = {"standard": standard, "receiver": receiver, "limit_mm_s": lim, "notes": notes}
    if low is not None:
        out["limit_low_mm_s"] = low
    if mx is not None:
        out["limit_max_mm_s"] = mx
    if ppv_mm_s is not None:
        out["ratio"] = ppv_mm_s / lim
        out["exceeds"] = ppv_mm_s > lim
    return out


# ---------------------------------------------------------------------------
# Continuous vibration (sec:vibration-environment, fig:continuous-vibration)
# ---------------------------------------------------------------------------

@tool("vibration_continuous_attenuation", chapters="22", book_ref="fig:continuous-vibration",
      summary="Continuous (TBM or train) vibration at a slant distance: geometric spreading and material damping",
      params={"ppv_ref_mm_s": {"type": "number", "exclusiveMinimum": 0,
                               "description": "peak particle velocity at the reference distance (mm/s)"},
              "d_ref_m": {"type": "number", "exclusiveMinimum": 0, "description": "reference distance (m)"},
              "slant_distance_m": {"type": "number", "exclusiveMinimum": 0,
                                   "description": "SLANT distance from the source to the receiver (m), not the "
                                                  "horizontal offset: sqrt(offset^2 + depth^2) for a source at depth"},
              "n": {"type": "number", "minimum": 0,
                    "description": "geometric spreading exponent: about 0.5 for surface waves, 1 for body waves "
                                   "from a point source"},
              "damping_per_m": {"type": "number", "minimum": 0, "default": None,
                                "description": "material damping coefficient beta (1/m); 0 for undamped. Give this "
                                               "OR frequency_hz, loss_factor and wave_speed_m_s"},
              "frequency_hz": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "dominant frequency f (Hz), to form beta = pi f eta / C_w"},
              "loss_factor": {"type": "number", "exclusiveMinimum": 0, "default": None,
                              "description": "loss factor eta (-), to form beta"},
              "wave_speed_m_s": {"type": "number", "exclusiveMinimum": 0, "default": None,
                                 "description": "wave speed C_w (m/s), to form beta"}},
      returns={"ppv_mm_s": "peak particle velocity at the receiver (mm/s)", "ratio": "v/v_ref (-)",
               "damping_per_m": "beta used (1/m)"})
def vibration_continuous_attenuation(ppv_ref_mm_s, d_ref_m, slant_distance_m, n, damping_per_m=None,
                                     frequency_hz=None, loss_factor=None, wave_speed_m_s=None):
    """Attenuation of continuous vibration (Chapter 22): v = v_ref (d/d_ref)^(-n) exp(-beta (d - d_ref)), with d the
    slant distance, n the spreading exponent and beta = pi f eta / C_w the material damping. The constants are to
    be fitted to measurements from the early drive; beta = 0.012 /m in the book's figure is illustrative only.
    Units mm/s, m, Hz, m/s."""
    trio = [frequency_hz, loss_factor, wave_speed_m_s]
    if damping_per_m is not None and any(v is not None for v in trio):
        raise ToolError("give either damping_per_m or frequency_hz, loss_factor and wave_speed_m_s, not both")
    if damping_per_m is None:
        if not all(v is not None for v in trio):
            raise ToolError("material damping not given: state beta (damping_per_m, 0 for undamped) or all of "
                            "frequency_hz, loss_factor and wave_speed_m_s")
        damping_per_m = math.pi * frequency_hz * loss_factor / wave_speed_m_s
    v = float(vibration.attenuation(ppv_ref_mm_s, slant_distance_m, d_ref_m, n, damping_per_m))
    notes = []
    if not 0.5 <= n <= 1.0:
        notes.append(f"n = {n:g} lies outside the 0.5 (surface waves) to 1 (body waves) of the book")
    if slant_distance_m < d_ref_m:
        notes.append("receiver closer than the reference distance: extrapolation towards the source")
    return {"ppv_mm_s": v, "ratio": v / ppv_ref_mm_s, "damping_per_m": damping_per_m, "notes": notes}


_VDV_BAND = {"residential": (0.2, 0.4), "office": (0.4, 0.8)}


@tool("vibration_dose_estimate", chapters="22", book_ref="sec:vibration-environment",
      summary="Estimated vibration dose value VDV = 1.4 a_w,rms t^(1/4) (BS 6472-1) and the 16 h day screen",
      params={"a_wrms_m_s2": {"type": "number", "exclusiveMinimum": 0,
                              "description": "frequency-weighted RMS acceleration a_w,rms (m/s^2), not velocity"},
              "exposure_h": {"type": "number", "exclusiveMinimum": 0,
                             "description": "exposure time (hours; converted to seconds inside)"},
              "occupancy": {"type": "string", "enum": list(_VDV_BAND), "default": None,
                            "description": "residential or office, for the 16 h day screen"},
              "crest_factor": {"type": "number", "exclusiveMinimum": 0, "default": None,
                               "description": "crest factor of the signal; the estimate needs it below about 6"}},
      returns={"vdv_m_s175": "estimated vibration dose value (m/s^1.75)", "band_low_m_s175": "lower end of the "
               "adverse-comment range (m/s^1.75)", "band_high_m_s175": "upper end (m/s^1.75)",
               "screen": "below_band, within_band or above_band"})
def vibration_dose_estimate(a_wrms_m_s2, exposure_h, occupancy=None, crest_factor=None):
    """Estimated VDV of BS 6472-1 for steady vibration (Chapter 22): VDV = 1.4 a_w,rms t^(1/4), t in seconds. Over
    a 16 h day adverse comment in a residence is improbable below 0.2-0.4 m/s^1.75; offices take twice these values.
    Valid only for a crest factor below about 6; above it the dose must be computed from the time history."""
    if crest_factor is not None and crest_factor >= 6.0:
        raise ToolError(f"crest factor {crest_factor:g}: the estimate 1.4 a_rms t^(1/4) holds only below about 6; "
                        "compute the VDV from the measured time history")
    vdv = float(vibration.evdv(a_wrms_m_s2, exposure_h * 3600.0))
    out = {"vdv_m_s175": vdv, "notes": []}
    if occupancy is not None:
        lo, hi = _VDV_BAND[occupancy]
        out.update(band_low_m_s175=lo, band_high_m_s175=hi,
                   screen="below_band" if vdv < lo else ("within_band" if vdv <= hi else "above_band"))
        if abs(exposure_h - 16.0) > 1e-9:
            out["notes"].append("the comment ranges are for a 16 h day; the dose here covers the stated exposure")
    if crest_factor is None:
        out["notes"].append("crest factor not given: the estimate assumes it is below about 6")
    return out


# ---------------------------------------------------------------------------
# Blast damage and the disturbance factor (sec:perimeter-damage, fig:disturbance-strength)
# ---------------------------------------------------------------------------

@tool("blast_damage_strength_gain", chapters="22", book_ref="fig:disturbance-strength",
      summary="Rock mass strength and modulus at two disturbance factors D, and the gain from better blasting",
      params={"sigma_ci_mpa": {"type": "number", "exclusiveMinimum": 0,
                               "description": "intact uniaxial compressive strength sigma_ci (MPa)"},
              "mi": {"type": "number", "exclusiveMinimum": 0, "description": "Hoek-Brown intact constant m_i (-)"},
              "gsi": {"type": "number", "minimum": 5, "maximum": 100, "description": "Geological Strength Index"},
              "d_base": {"type": "number", "minimum": 0, "maximum": 1,
                         "description": "disturbance factor of the reference practice, a fraction: 0.8 for "
                                        "uncontrolled production blasting (tab:Dfactor)"},
              "d_improved": {"type": "number", "minimum": 0, "maximum": 1,
                             "description": "disturbance factor of the alternative, a fraction: 0.5 for controlled "
                                            "blasting with a smooth profile, 0 for TBM excavation"},
              "ei_gpa": {"type": "number", "exclusiveMinimum": 0, "default": None,
                         "description": "intact modulus E_i (GPa), for the rock mass modulus (optional)"}},
      returns={"scm_base_mpa": "sigma_cm = sigma_ci s^a at d_base (MPa)", "scm_improved_mpa": "sigma_cm at "
               "d_improved (MPa)", "strength_gain_pct": "increase of sigma_cm from d_base to d_improved (%)",
               "mb_base": "m_b at d_base", "s_base": "s at d_base", "mb_improved": "m_b at d_improved",
               "s_improved": "s at d_improved", "a_hb": "a (-)", "em_base_gpa": "E_m at d_base (GPa)",
               "em_improved_gpa": "E_m at d_improved (GPa)", "modulus_gain_pct": "increase of E_m (%)"})
def blast_damage_strength_gain(sigma_ci_mpa, mi, gsi, d_base, d_improved, ei_gpa=None):
    """What perimeter control is worth in rock mass strength (Chapter 22): generalised Hoek-Brown m_b, s and a at
    two disturbance factors, sigma_cm = sigma_ci s^a, and, with E_i, the generalised Hoek-Diederichs modulus.
    Book values of D: 0 TBM, 0.5 controlled blasting, 0.8 production blasting, 1.0 very poor blasting. D describes
    the blast damage zone (a few tens of centimetres to more than a metre), not the whole rock mass."""
    hb0, hb1 = rock.hb_constants(gsi, mi, d_base), rock.hb_constants(gsi, mi, d_improved)
    s0, s1 = rock.rock_mass_ucs(sigma_ci_mpa, hb0), rock.rock_mass_ucs(sigma_ci_mpa, hb1)
    out = {"scm_base_mpa": s0, "scm_improved_mpa": s1, "strength_gain_pct": (s1 / s0 - 1) * 100,
           "mb_base": hb0.mb, "s_base": hb0.s, "mb_improved": hb1.mb, "s_improved": hb1.s, "a_hb": hb0.a,
           "notes": ["D applies to the blast damage zone only; use D = 0 beyond it",
                     "sigma_cm here is the uniaxial rock mass strength sigma_ci s^a, not the Hoek global strength"]}
    if sigma_ci_mpa > 400:
        out["notes"].append(f"sigma_ci = {sigma_ci_mpa:g} MPa is beyond the strongest intact rock: check whether "
                            "the value was given in kPa")
    if d_improved > d_base:
        out["notes"].append("d_improved exceeds d_base: the 'gain' is a loss (more disturbance than the reference)")
    if ei_gpa is not None:
        e0, e1 = rock.modulus_hd_generalised(ei_gpa, gsi, d_base), rock.modulus_hd_generalised(ei_gpa, gsi, d_improved)
        out.update(em_base_gpa=e0, em_improved_gpa=e1, modulus_gain_pct=(e1 / e0 - 1) * 100)
    return out


# ---------------------------------------------------------------------------
# The round: powder factor, drilling factor, charge per delay (sec:explosives-design)
# ---------------------------------------------------------------------------

@tool("blast_round_factors", chapters="22", book_ref="sec:explosives-design",
      summary="Powder factor (kg/m3), drilling factor (m/m3), pull efficiency and charge per delay of a blast round",
      params={"face_area_m2": {"type": "number", "exclusiveMinimum": 0, "description": "excavated face area (m2)"},
              "hole_depth_m": {"type": "number", "exclusiveMinimum": 0, "description": "drilled depth of the round (m)"},
              "pull_m": {"type": "number", "exclusiveMinimum": 0,
                         "description": "advance actually pulled by the round (m)"},
              "charged_holes": {"type": "integer", "minimum": 1, "description": "number of charged holes"},
              "charge_per_hole_kg": {"type": "number", "exclusiveMinimum": 0,
                                     "description": "explosive per charged hole (kg); mean value"},
              "relief_holes": {"type": "integer", "minimum": 0, "default": 0,
                               "description": "empty relief holes of the cut (drilled, not charged)"},
              "max_holes_per_delay": {"type": "integer", "minimum": 1, "default": 1,
                                      "description": "largest number of holes firing on one delay (1 with "
                                                     "electronic detonators, one hole per delay)"}},
      returns={"rock_volume_m3": "volume broken per round, area x pull (m3)", "total_charge_kg": "explosive per "
               "round (kg)", "powder_factor_kg_m3": "specific charge (kg/m3)", "drilled_length_m": "metres drilled "
               "per round (m)", "drilling_factor_m_per_m3": "metres drilled per cubic metre (m/m3)",
               "pull_efficiency_pct": "pull / hole depth (%)", "charge_per_delay_kg": "largest charge per delay (kg)"})
def blast_round_factors(face_area_m2, hole_depth_m, pull_m, charged_holes, charge_per_hole_kg, relief_holes=0,
                        max_holes_per_delay=1):
    """Specific charge (powder factor) = explosive mass / rock volume broken, and drilling factor = metres drilled /
    rock volume (Chapter 22), with the volume taken as face area x pull. Also the pull efficiency and the charge per
    delay, which governs vibration. Empirical rules are starting points calibrated by trial rounds."""
    if pull_m > hole_depth_m:
        raise ToolError(f"pull {pull_m:g} m exceeds the drilled depth {hole_depth_m:g} m: a round cannot pull more "
                        "than was drilled")
    if max_holes_per_delay > charged_holes:
        raise ToolError("more holes on one delay than charged holes in the round")
    vol = face_area_m2 * pull_m
    q = charged_holes * charge_per_hole_kg
    drilled = (charged_holes + relief_holes) * hole_depth_m
    notes = []
    if pull_m < hole_depth_m:
        notes.append("persistent under-pull usually indicates a cut problem")
    return {"rock_volume_m3": vol, "total_charge_kg": q, "powder_factor_kg_m3": q / vol, "drilled_length_m": drilled,
            "drilling_factor_m_per_m3": drilled / vol, "pull_efficiency_pct": pull_m / hole_depth_m * 100,
            "charge_per_delay_kg": charge_per_hole_kg * max_holes_per_delay, "notes": notes}


# ---------------------------------------------------------------------------
# Perimeter control and round diagnosis (sec:perimeter-damage, sec:blast-round)
# ---------------------------------------------------------------------------

_PERIM = {
    "smooth_blasting": ("last", "perimeter fired last on its own delay, after the cut and stoping holes (in "
                                "fig:blast-round the lifters follow on the final delay), with closely spaced, lightly "
                                "charged holes"),
    "presplitting": ("first", "perimeter fired first, creating a fracture plane that reflects the later blast energy"),
    "cushion_blasting": ("not_stated", "decoupled charges with an air or water annulus reduce the shock at the wall"),
}
_SYMPTOM = {"under_pull": ("cut", "if the cut does not pull, the round does not pull"),
            "overbreak": ("perimeter", "persistent overbreak indicates a perimeter (contour) problem")}


@tool("blast_perimeter_control", chapters="22", book_ref="sec:perimeter-damage",
      summary="Perimeter control technique (firing order, principle) and which part of a round a symptom points to",
      params={"technique": {"type": "string", "enum": list(_PERIM), "default": None,
                            "description": "smooth_blasting, presplitting or cushion_blasting"},
              "symptom": {"type": "string", "enum": list(_SYMPTOM), "default": None,
                          "description": "persistent under_pull or persistent overbreak"}},
      returns={"perimeter_fires": "when the contour fires relative to the round: first, last or not_stated",
               "principle": "how the technique works", "round_part": "part of the round the symptom points to: "
               "cut or perimeter", "reason": "the book's reasoning"})
def blast_perimeter_control(technique=None, symptom=None):
    """Perimeter control and round diagnosis from Chapter 22. Smooth blasting fires the perimeter last on its own
    delay (last of the cut, stoping and contour sequence; the lifters may follow); presplitting fires it first, ahead
    of the round; cushion blasting uses decoupled charges. All rely on decoupling (charge
    diameter well below the hole). Persistent under-pull points to the cut, persistent overbreak to the perimeter.
    A round's delays run cut, stoping, contour, lifters (fig:blast-round)."""
    if technique is None and symptom is None:
        raise ToolError("give a perimeter technique, a symptom, or both")
    out = {"notes": ["all perimeter techniques depend on decoupling; they do not help where joint spacing approaches "
                     "the hole spacing, since the break then follows the joints"]}
    if technique is not None:
        out["perimeter_fires"], out["principle"] = _PERIM[technique]
    if symptom is not None:
        out["round_part"], out["reason"] = _SYMPTOM[symptom]
    return out


# ---------------------------------------------------------------------------
# Productivity (sec:productivity-urban)
# ---------------------------------------------------------------------------

_OPS = ["drilling", "charging", "blasting", "ventilating", "mucking", "scaling", "supporting"]


@tool("excavation_cycle_advance", chapters="22", book_ref="sec:productivity-urban",
      summary="Drill-and-blast cycle time, advance rate and the operation that governs the cycle",
      params={**{f"{op}_h": {"type": "number", "minimum": 0, "description": f"duration of {op} per cycle (hours)"}
                 for op in _OPS},
              "pull_m": {"type": "number", "exclusiveMinimum": 0,
                         "description": "round length actually pulled per cycle (m), not the drilled length"},
              "working_hours_per_day_h": {"type": "number", "exclusiveMinimum": 0, "maximum": 24, "default": None,
                                          "description": "working hours per day (h), for the daily advance"}},
      returns={"cycle_h": "cycle time (h)", "advance_m_per_h": "advance rate (m/h)", "advance_m_per_d": "advance per "
               "working day (m/d)", "cycles_per_d": "cycles per working day", "governing_operation": "operation with "
               "the longest duration", "governing_share_pct": "its share of the cycle (%)"})
def excavation_cycle_advance(drilling_h, charging_h, blasting_h, ventilating_h, mucking_h, scaling_h, supporting_h,
                             pull_m, working_hours_per_day_h=None):
    """Cycle time is the sum of drilling, charging, blasting, ventilating, mucking, scaling and supporting; the
    advance rate is the pulled round length divided by the cycle time (Chapter 22). The rate improves by shortening
    the operation that dominates the sum, rarely the blast. Programme rates by ground class should come from
    comparable projects, not from theoretical operation times."""
    a = locals()
    dur = {op: a[f"{op}_h"] for op in _OPS}
    cycle = sum(dur.values())
    if cycle <= 0:
        raise ToolError("every operation has zero duration: no cycle to evaluate")
    gov = max(dur, key=dur.get)
    out = {"cycle_h": cycle, "advance_m_per_h": pull_m / cycle, "governing_operation": gov,
           "governing_share_pct": dur[gov] / cycle * 100, "notes": []}
    if working_hours_per_day_h is not None:
        out["cycles_per_d"] = working_hours_per_day_h / cycle
        out["advance_m_per_d"] = pull_m * working_hours_per_day_h / cycle
        out["notes"].append("daily advance assumes continuous cycling across shifts, fractional cycles counted (an "
                            "extension of the book's rate = pull / cycle time)")
    return out


# ---------------------------------------------------------------------------
# Judgement: method family and analysis approach (sec:construction-method-families, tables)
# ---------------------------------------------------------------------------

# criterion -> (family, text, True if it is one of sec:blast-round's reasons for drill and blast in particular)
_FAMILY_CRITERIA = {
    "short_drive": ("conventional", "short drive where machine mobilisation cannot be amortised", True),
    "variable_geometry": ("conventional", "complex or variable geometry (caverns, junctions, niches, shafts)", True),
    "very_hard_abrasive_rock": ("conventional", "very hard or abrasive rock where cutter costs become prohibitive",
                                True),
    "shape_changes_along_length": ("conventional", "excavation shape changes along its length", True),
    "variable_ground": ("conventional", "variable ground: shape, round length, sequence and support adjusted as "
                                        "conditions change", False),
    "observational_control_central": ("conventional", "observational control is central to the project", False),
    "long_repetitive_alignment": ("mechanised", "repetitive geometry and long alignment, consistent production",
                                  False),
    "shallow_urban_station_box": ("cut_and_cover", "station box on a shallow urban alignment", False),
    "water_crossing": ("immersed_tube", "crossing beneath a river, estuary or harbour", False),
}


@tool("excavation_method_family", chapters="22", book_ref="sec:construction-method-families",
      summary="Screen the construction method families (conventional/drill and blast, mechanised, cut and cover, "
              "immersed tube)",
      params={k: {"type": "boolean", "default": False, "description": v[1]} for k, v in _FAMILY_CRITERIA.items()},
      returns={"families_indicated": "families whose book criteria are met, most criteria first",
               "leading_family": "conventional, mechanised, cut_and_cover or immersed_tube with most criteria met, "
                                 "or null on a tie",
               "conventional_excavation": "for conventional: drill_and_blast where a sec:blast-round criterion is "
                                          "met, else 'drill_and_blast or roadheader'",
               "criteria_met": "criteria met, by family"})
def excavation_method_family(short_drive=False, variable_geometry=False, very_hard_abrasive_rock=False,
                             shape_changes_along_length=False, variable_ground=False,
                             observational_control_central=False, long_repetitive_alignment=False,
                             shallow_urban_station_box=False, water_crossing=False):
    """Screens the conditions under which Chapter 22 says each method family is the usual or economic choice:
    conventional tunnelling (excavated by drill and blast, roadheader or excavator) for complex geometry, caverns,
    variable ground and observational control, and drill and blast in particular for short drives, variable
    geometry, very hard or abrasive rock and shapes that change along the drive; mechanised tunnelling for long,
    repetitive alignments; cut and cover for shallow urban station boxes; immersed tubes for river, estuary and
    harbour crossings. Returns the screen, not the decision."""
    a = locals()
    met: dict[str, list[str]] = {}
    blast = False
    for k, (fam, text, db) in _FAMILY_CRITERIA.items():
        if a[k]:
            met.setdefault(fam, []).append(text)
            blast = blast or db
    if not met:
        raise ToolError("no condition given: state the drive length, geometry, rock and setting to screen")
    order = sorted(met, key=lambda f: -len(met[f]))
    lead = order[0] if len(order) == 1 or len(met[order[0]]) > len(met[order[1]]) else None
    notes = [] if lead else ["criteria of several families tie: the choice is a judgement on the dominant condition"]
    out = {"families_indicated": order, "leading_family": lead, "criteria_met": met, "notes": notes}
    if "conventional" in met:
        out["conventional_excavation"] = "drill_and_blast" if blast else "drill_and_blast or roadheader"
    return out


# criterion -> (philosophy, text)
_PHIL_CRITERIA = {
    "soft_ground_complete_ring": ("natm", "soft ground in which a smooth profile and a complete load-bearing ring "
                                          "can be formed"),
    "support_from_measured_deformation": ("natm", "support type and quantity adjusted from observed deformation and "
                                                  "pressure, controlled deformation behind the face"),
    "hard_jointed_rock": ("nmt", "harder jointed rock"),
    "blasted_with_overbreak": ("nmt", "drill-and-blast or hard-rock machine excavation, with overbreak"),
    "single_shell_bolts_sprayed_concrete": ("nmt", "rock bolts and fibre-reinforced sprayed concrete (Sfr, RRS) as "
                                                   "construction and long-term support, a single shell"),
    "advance_core_controls_stability": ("adeco_rs", "poor or deformable ground where extrusion and preconvergence "
                                                    "of the advance core decide stability"),
    "support_timing_and_stiffness": ("ccm", "deciding when, and how stiffly, to support from the ground reaction, "
                                            "support characteristic and longitudinal profile"),
}


@tool("excavation_design_philosophy", chapters="22", book_ref="sec:design-philosophies",
      summary="Screen the design philosophies (NATM, NMT, ADECO-RS, convergence-confinement) by ground and support",
      params={k: {"type": "boolean", "default": False, "description": v[1]} for k, v in _PHIL_CRITERIA.items()},
      returns={"philosophies_indicated": "philosophies whose book criteria are met, most criteria first",
               "leading_philosophy": "natm, nmt, adeco_rs or ccm with most criteria met, or null on a tie",
               "criteria_met": "criteria met, by philosophy"})
def excavation_design_philosophy(soft_ground_complete_ring=False, support_from_measured_deformation=False,
                                 hard_jointed_rock=False, blasted_with_overbreak=False,
                                 single_shell_bolts_sprayed_concrete=False, advance_core_controls_stability=False,
                                 support_timing_and_stiffness=False):
    """Screens the ground and support conditions Chapter 22 associates with each design philosophy: NATM for soft
    ground with a complete load-bearing ring and support adjusted from measured deformation; NMT for harder jointed
    rock, blasted with overbreak, with bolts and fibre-reinforced sprayed concrete as a single shell; ADECO-RS where
    the advance core (extrusion, preconvergence) decides stability; convergence-confinement for the timing and
    stiffness of support. In practice they are combined along a tunnel; returns the screen, not the decision."""
    a = locals()
    met: dict[str, list[str]] = {}
    for k, (ph, text) in _PHIL_CRITERIA.items():
        if a[k]:
            met.setdefault(ph, []).append(text)
    if not met:
        raise ToolError("no condition given: state the ground, the excavation and the support concept to screen")
    order = sorted(met, key=lambda p: -len(met[p]))
    lead = order[0] if len(order) == 1 or len(met[order[0]]) > len(met[order[1]]) else None
    notes = ["the philosophies are combined in practice: classification-based support in competent rock, NATM or "
             "convergence-confinement in weak zones, face reinforcement where the advance core controls stability"]
    if not lead:
        notes.append("criteria of several philosophies tie: the choice is a judgement on the dominant condition")
    return {"philosophies_indicated": order, "leading_philosophy": lead, "criteria_met": met, "notes": notes}


_MECH = {
    "weak_rock_squeezing": ("Squeezing charts; RMR, Q and GSI screening",
                            "Plasticity-based closed-form solutions", "2D or 3D continuum models"),
    "structurally_controlled": ("Decision trees and joint-block checks",
                                "Limit-equilibrium checks for blocks and wedges",
                                "Discontinuum or hybrid models where joint geometry governs"),
    "brittle": ("Spalling depth and brittle strain criteria", "Elastic stress concentration around the opening",
                "Continuum, discontinuum or combined finite-discrete element models for stress-driven damage"),
}
_COND = {
    "jointed_block_failure": "Rock mass classification using RMR and Q, supported by joint assessment and local "
                             "block checks",
    "fractured_general_failure": "Ground pressure assessment, classification methods and deformation-based checks",
    "high_stress_burst_spalling": "Stress analysis, shape optimisation, destress or yielding support where required",
    "squeezing_swelling": "Ground pressure and displacement analysis, convergence-confinement, numerical modelling "
                          "and staged support",
}


@tool("excavation_design_matrix", chapters="22", book_ref="tab:method-by-mechanism",
      summary="Analysis methods by failure mechanism and support design approach by rock condition (Chapter 22 tables)",
      params={"mechanism": {"type": "string", "enum": list(_MECH), "default": None,
                            "description": "governing mechanism: weak_rock_squeezing, structurally_controlled, "
                                           "brittle"},
              "rock_condition": {"type": "string", "enum": list(_COND), "default": None,
                                 "description": "rock quality and failure type: jointed_block_failure, "
                                                "fractured_general_failure, high_stress_burst_spalling, "
                                                "squeezing_swelling"}},
      returns={"empirical": "empirical method", "analytical": "analytical method", "numerical": "numerical method",
               "support_approach": "support design approach"})
def excavation_design_matrix(mechanism=None, rock_condition=None):
    """Table tab:method-by-mechanism (empirical, analytical and numerical methods for weak-rock shear or squeezing,
    structurally controlled instability, brittle failure) and Table tab:support-approach-selection (support design
    approach by rock quality and failure type), Chapter 22. A classification chart alone cannot resolve brittle
    damage under high stress, a squeezing zone or face control in weak ground."""
    if mechanism is None and rock_condition is None:
        raise ToolError("give a failure mechanism, a rock condition, or both")
    out = {"notes": []}
    if mechanism is not None:
        out["empirical"], out["analytical"], out["numerical"] = _MECH[mechanism]
    if rock_condition is not None:
        out["support_approach"] = _COND[rock_condition]
    return out
