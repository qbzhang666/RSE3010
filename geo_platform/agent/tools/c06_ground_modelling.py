"""Chapter 6: three-dimensional ground modelling.

Variogram models (spherical and exponential, as in fig:variogram-model), the experimental semivariance of the
variogram definition, simple kriging at one point from a few boreholes (the method of fig:kriging-simulation; the
standard ordinary-kriging system is offered as well, which goes beyond what the chapter prints), 1D conditional
simulation along a reach (lower panel of fig:kriging-simulation), the probability that a contact lies above a
level with the confidence classes of fig:contact-probability, the data support against decision resolution of
fig:support-scale, and the four model types of sec:model-types.

The book computes its figures in tools/figs/f2.py (support_scale, variogram, kriging_simulation,
contact_probability). The variogram, the simple kriging and the conditional simulation reimplement its expressions;
geomodel_contact_probability is the analytic Gaussian equivalent of the probability f2.py estimates from 200
Matern-5/2 conditional simulations (the two agree for a Gaussian field). Not covered: implicit scalar-field
modelling of contacts (fig:implicit-scalar-field), which the book shows as a schematic without a calculation.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import ToolError, tool

MAX_POINTS = 20          # kriging is offered for small inputs only (a few boreholes)

_MODELS = ("spherical", "exponential")

VARIOGRAM = {
    "model": {"type": "string", "enum": list(_MODELS), "default": "spherical",
              "description": "variogram model: spherical (reaches the sill at the range) or exponential "
                             "(practical range: 95 per cent of the structured part at the range)"},
    "range_m": {"type": "number", "exclusiveMinimum": 0,
                "description": "range a (m): the spherical model reaches the sill at a; for the exponential model a "
                               "is the practical range (95 per cent of sill minus nugget)"},
    "sill": {"type": "number", "exclusiveMinimum": 0, "default": 1.0,
             "description": "total sill, equal to the VARIANCE of the field (property unit squared), not the "
                            "standard deviation; 1 for a normalised variogram"},
    "nugget": {"type": "number", "minimum": 0, "default": 0.0,
               "description": "nugget c0 in the same units as the sill (an absolute value, not a percentage); "
                              "must not exceed the sill"},
}


def _check_vario(sill: float, nugget: float) -> None:
    if nugget > sill:
        raise ToolError(f"nugget {nugget:g} exceeds the sill {sill:g}: the sill is the total variance and includes "
                        "the nugget; give the nugget as an absolute value no larger than the sill")


def _gamma(h, model: str, range_m: float, sill: float, nugget: float):
    """Semivariance gamma(h); gamma(0) = 0 (the nugget is a jump at the origin), as in f2.py."""
    h = np.abs(np.asarray(h, float))
    r = h / range_m
    if model == "spherical":
        g = np.where(r < 1.0, nugget + (sill - nugget) * (1.5 * r - 0.5 * r ** 3), sill)
    else:
        g = nugget + (sill - nugget) * (1.0 - np.exp(-3.0 * r))
    return np.where(h == 0, 0.0, g)


@tool("variogram_model", chapters="6", book_ref="sec:geostatistics",
      summary="Semivariance, covariance and correlation of a spherical or exponential variogram at a separation",
      params={"h_m": {"type": "number", "minimum": 0, "description": "separation h between two points (m)"},
              **VARIOGRAM},
      returns={"gamma": "semivariance gamma(h) (property unit squared)",
               "gamma_over_sill": "gamma(h)/sill (-)",
               "structured_fraction": "(gamma - nugget)/(sill - nugget): share of the structured part reached (-)",
               "covariance": "C(h) = sill - gamma(h) (property unit squared)",
               "correlation": "C(h)/sill (-)", "h_over_range": "h/a (-)"})
def variogram_model(h_m, range_m, model="spherical", sill=1.0, nugget=0.0):
    """Variogram model of Chapter 6 (fig:variogram-model). Spherical: gamma = c0 + (s - c0)(1.5 h/a - 0.5 (h/a)^3)
    for h < a and s beyond. Exponential: gamma = c0 + (s - c0)(1 - exp(-3h/a)), a the practical range at which the
    structured part reaches 95 per cent. gamma(0) = 0; the nugget c0 is the jump as h tends to zero. The sill s is the
    variance of the field (sd squared). Valid inside one stationary domain only."""
    _check_vario(sill, nugget)
    g = float(_gamma(h_m, model, range_m, sill, nugget))
    part = sill - nugget
    frac = (g - nugget) / part if (part > 0 and h_m > 0) else (0.0 if h_m == 0 else 1.0)
    notes = []
    if h_m >= range_m and model == "spherical":
        notes.append("beyond the range: the two points are effectively independent")
    if model == "exponential" and h_m >= range_m:
        notes.append("exponential model: approaches the sill asymptotically; a is the practical range")
    return {"gamma": g, "gamma_over_sill": g / sill, "structured_fraction": frac, "covariance": sill - g,
            "correlation": (sill - g) / sill, "h_over_range": h_m / range_m, "notes": notes}


def _coords(x, y, n_name: str):
    x = np.asarray(x, float)
    if y is None:
        return x[:, None]
    y = np.asarray(y, float)
    if len(y) != len(x):
        raise ToolError(f"{n_name}: y_m has {len(y)} entries but x_m has {len(x)}")
    return np.column_stack([x, y])


@tool("variogram_experimental", chapters="6", book_ref="sec:geostatistics",
      summary="Experimental semivariance of a few measurements at one lag: half the mean squared difference",
      params={"x_m": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 30,
                      "description": "positions of the measurements along a line, or plan x (m)"},
              "y_m": {"type": "array", "items": {"type": "number"}, "maxItems": 30, "default": None,
                      "description": "plan y of the measurements (m); omit for a line"},
              "values": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 30,
                         "description": "measured property Z at each position (its own unit)"},
              "lag_m": {"type": "number", "exclusiveMinimum": 0, "description": "lag h (m)"},
              "tolerance_m": {"type": "number", "minimum": 0, "default": None,
                              "description": "lag tolerance (m); a pair counts when h - tol < d <= h + tol "
                                             "(half-open). Default h/2 of this lag; give half the lag SPACING "
                                             "for every lag so adjacent classes do not overlap"}},
      returns={"gamma": "experimental semivariance at the lag (unit squared)", "n_pairs": "pairs in the lag class",
               "mean_lag_m": "mean separation of those pairs (m)", "sample_variance": "variance of the values"})
def variogram_experimental(x_m, values, lag_m, y_m=None, tolerance_m=None):
    """Experimental variogram of Chapter 6: gamma(h) = 1/2 E[(Z(x+h) - Z(x))^2], estimated as half the mean of the
    squared differences over all pairs whose separation d satisfies h - tol < d <= h + tol (default tol h/2). The sample
    variance is returned for comparison with the sill. Small data sets only (at most 30 values); one domain only."""
    if len(values) != len(x_m):
        raise ToolError(f"values has {len(values)} entries but x_m has {len(x_m)}")
    p = _coords(x_m, y_m, "variogram_experimental")
    z = np.asarray(values, float)
    tol = 0.5 * lag_m if tolerance_m is None else tolerance_m
    sq, d_used = [], []
    for i in range(len(z)):
        for j in range(i + 1, len(z)):
            d = float(np.linalg.norm(p[i] - p[j]))
            if abs(d - lag_m) <= 1e-9 or (lag_m - tol + 1e-9 < d <= lag_m + tol + 1e-9):
                sq.append((z[i] - z[j]) ** 2)
                d_used.append(d)
    if not sq:
        raise ToolError(f"no pair of measurements is separated by {lag_m:g} +/- {tol:g} m; choose a lag the data "
                        "support or widen the tolerance")
    notes = [] if len(sq) >= 3 else [f"only {len(sq)} pair(s) at this lag: the estimate is unreliable"]
    return {"gamma": 0.5 * float(np.mean(sq)), "n_pairs": len(sq), "mean_lag_m": float(np.mean(d_used)),
            "sample_variance": float(np.var(z, ddof=1)) if len(z) > 1 else 0.0, "notes": notes}


SILL_REQUIRED = {"type": "number", "exclusiveMinimum": 0,
                 "description": "total sill, equal to the VARIANCE of the field in the property's own unit squared "
                                "(sd 8 -> sill 64), not the standard deviation; required, since a normalised sill "
                                "of 1 would give the kriging sd in units of the field's sd"}


def _check_domains(domains, n: int) -> None:
    if domains is None:
        return
    if len(domains) != n:
        raise ToolError(f"domains has {len(domains)} entries but there are {n} boreholes")
    kinds = sorted({d.strip().lower() for d in domains})
    if len(kinds) > 1:
        raise ToolError(f"boreholes come from {len(kinds)} domains ({', '.join(kinds)}): one variogram cannot "
                        "describe ground across a domain boundary (fault, weathering front); krige or simulate "
                        "inside each domain separately (Chapter 6, sec:geostatistics)")


DOMAINS = {"type": "array", "items": {"type": "string"}, "maxItems": MAX_POINTS, "default": None,
           "description": "geotechnical domain of each borehole, if known (e.g. 'weathered', 'fresh'); all must "
                          "be the same domain"}


@tool("kriging_point", chapters="6", book_ref="sec:geostatistics",
      summary="Simple (known mean, the book's method) or ordinary kriging estimate and kriging sd at one point",
      params={"x_m": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": MAX_POINTS,
                      "description": "borehole positions: chainage along the alignment or plan x (m)"},
              "y_m": {"type": "array", "items": {"type": "number"}, "maxItems": MAX_POINTS, "default": None,
                      "description": "plan y of the boreholes (m); omit for positions along a line"},
              "values": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": MAX_POINTS,
                         "description": "observed property at each borehole (its own unit, e.g. GSI or contact "
                                        "elevation in m)"},
              "x0_m": {"type": "number", "description": "chainage or plan x of the point to estimate (m)"},
              "y0_m": {"type": "number", "default": None, "description": "plan y of the point (m), if y_m is given"},
              **VARIOGRAM,
              "sill": SILL_REQUIRED,
              "method": {"type": "string", "enum": ["ordinary", "simple"], "default": "ordinary",
                         "description": "simple kriging (known mean; needs mean_value), the method of the book's "
                                        "fig:kriging-simulation; or ordinary kriging (unknown mean, weights sum to "
                                        "1), the standard textbook system, beyond what the chapter prints"},
              "mean_value": {"type": "number", "default": None,
                             "description": "known mean of the field (simple kriging only)"},
              "domains": DOMAINS},
      returns={"estimate": "kriged value at the point (property unit)",
               "kriging_variance": "kriging variance (unit squared)", "kriging_sd": "kriging standard deviation",
               "weights": "kriging weight of each borehole (-)", "sum_weights": "sum of the weights (-)",
               "lagrange": "Lagrange multiplier (ordinary kriging)",
               "nearest_m": "distance to the nearest borehole (m)"})
def kriging_point(x_m, values, x0_m, range_m, sill, model="spherical", nugget=0.0, y_m=None, y0_m=None,
                  method="ordinary", mean_value=None, domains=None):
    """Kriging of Chapter 6 (sec:geostatistics): a weighted average of the observations with weights from the
    variogram. Simple kriging (known mean m, as in fig:kriging-simulation) solves C w = c_0, estimate m + w'(z - m),
    variance = sill - w'c_0. Ordinary kriging (standard system, not printed in the chapter) solves
    [Gamma 1; 1' 0][w; mu] = [gamma_0; 1], variance = w'gamma_0 + mu. The estimate honours the data and reverts
    toward the mean away from them. One stationary domain only: data from different domains are refused. The sill
    is the variance (sd squared) in the property's unit."""
    n = len(values)
    if len(x_m) != n:
        raise ToolError(f"values has {n} entries but x_m has {len(x_m)}")
    _check_domains(domains, n)
    _check_vario(sill, nugget)
    if (y_m is None) != (y0_m is None):
        raise ToolError("give both y_m for the boreholes and y0_m for the point, or neither")
    if method == "simple" and mean_value is None:
        raise ToolError("simple kriging needs the known mean (mean_value); use ordinary kriging if it is unknown")
    p = _coords(x_m, y_m, "kriging_point")
    p0 = np.array([x0_m] if y0_m is None else [x0_m, y0_m], float)
    z = np.asarray(values, float)
    notes = []
    # coincident boreholes: identical values are merged, different values are contradictory
    keep = []
    for i in range(n):
        dup = [j for j in keep if np.linalg.norm(p[i] - p[j]) < 1e-9]
        if dup:
            if abs(z[i] - z[dup[0]]) > 1e-9:
                raise ToolError(f"two observations at the same location carry different values ({z[dup[0]]:g} and "
                                f"{z[i]:g}): with a zero-separation semivariance of 0 the system is contradictory")
            notes.append(f"duplicate observation {i} merged")
            continue
        keep.append(i)
    idx = np.array(keep)
    pk, zk = p[idx], z[idx]
    m = len(idx)
    D = np.linalg.norm(pk[:, None, :] - pk[None, :, :], axis=2)
    d0 = np.linalg.norm(pk - p0, axis=1)
    G = _gamma(D, model, range_m, sill, nugget)
    g0 = _gamma(d0, model, range_m, sill, nugget)
    lag = None
    if method == "ordinary":
        A = np.ones((m + 1, m + 1))
        A[:m, :m] = G
        A[m, m] = 0.0
        b = np.append(g0, 1.0)
        sol = np.linalg.solve(A, b)
        wk, lag = sol[:m], float(sol[m])
        est = float(wk @ zk)
        var = float(wk @ g0 + lag)
    else:
        C = sill - G
        c0 = sill - g0
        wk = np.linalg.solve(C, c0)
        est = float(mean_value + wk @ (zk - mean_value))
        var = float(sill - wk @ c0)
    var = max(var, 0.0)
    w = np.zeros(n)
    w[idx] = wk
    if d0.min() >= range_m:
        notes.append("the point is beyond the range of every borehole: the estimate reverts to the mean "
                     + ("of the data" if method == "ordinary" else "given"))
    if p.shape[1] == 1 and (x0_m < p[:, 0].min() or x0_m > p[:, 0].max()):
        notes.append("extrapolation beyond the outermost borehole")
    notes.append("kriging smooths: the estimated field has less variability than the ground; use conditional "
                 "simulation where the design depends on extremes")
    out = {"estimate": est, "kriging_variance": var, "kriging_sd": math.sqrt(var), "weights": [float(v) for v in w],
           "sum_weights": float(w.sum()), "nearest_m": float(d0.min()), "notes": notes}
    if lag is not None:
        out["lagrange"] = lag
    return out


MAX_GRID = 1001


@tool("kriging_conditional_simulation", chapters="6", book_ref="sec:geostatistics",
      summary="1D conditional simulation along a reach from a few boreholes: ensemble statistics of the weakest "
              "value, exceedance probabilities and the smoothing of kriging",
      params={"x_m": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": MAX_POINTS,
                      "description": "borehole chainages along the alignment (m)"},
              "values": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": MAX_POINTS,
                         "description": "observed property at each borehole (its own unit, e.g. GSI)"},
              "mean_value": {"type": "number", "description": "known mean of the field (simple-kriging conditioning)"},
              **VARIOGRAM,
              "sill": SILL_REQUIRED,
              "x_start_m": {"type": "number", "description": "start chainage of the reach (m)"},
              "x_end_m": {"type": "number", "description": "end chainage of the reach (m)"},
              "step_m": {"type": "number", "exclusiveMinimum": 0, "default": 2.0,
                         "description": "grid spacing along the reach (m); at most 1001 grid points"},
              "threshold": {"type": "number", "default": None,
                            "description": "property value of concern (e.g. GSI 35): probability of falling below"},
              "x0_m": {"type": "number", "default": None, "description": "chainage of a point to report (m)"},
              "n_realisations": {"type": "integer", "minimum": 50, "maximum": 5000, "default": 1000,
                                 "description": "number of realisations"},
              "seed": {"type": "integer", "minimum": 0, "default": 1, "description": "random seed (reproducible)"},
              "domains": DOMAINS},
      returns={"kriged_min": "minimum of the kriged estimate over the reach (property unit)",
               "reach_min_p50": "median over realisations of the minimum along the reach (property unit)",
               "reach_min_p05": "5th percentile of the minimum along the reach (property unit)",
               "p_reach_min_below_threshold": "probability that the reach contains a value below threshold (-)",
               "kriged_field_sd": "standard deviation of the kriged estimate along the reach (property unit)",
               "realisation_field_sd": "mean over realisations of their sd along the reach (property unit)",
               "variability_ratio": "kriged_field_sd / realisation_field_sd (-), the smoothing of kriging",
               "x0_kriged": "kriged estimate at x0 (property unit)", "x0_kriging_sd": "kriging sd at x0",
               "x0_sim_mean": "ensemble mean at x0", "x0_sim_sd": "ensemble sd at x0",
               "p_x0_below_threshold": "fraction of realisations below threshold at x0 (-)",
               "n_grid": "grid points along the reach"})
def kriging_conditional_simulation(x_m, values, mean_value, range_m, sill, x_start_m, x_end_m, model="spherical",
                                   nugget=0.0, step_m=2.0, threshold=None, x0_m=None, n_realisations=1000, seed=1,
                                   domains=None):
    """Conditional simulation of Chapter 6 (sec:geostatistics, lower panel of fig:kriging-simulation): Gaussian
    realisations of a stationary 1D field along a reach, each honouring the boreholes and reproducing the variogram,
    drawn from the simple-kriging mean and covariance as in the book's figure script. Use it where the design depends
    on extremes (the weakest zone) rather than on the mean, which kriging smooths away. Returns statistics of the
    weakest value along the reach and at a point; results are seeded and vary as 1/sqrt(n_realisations)."""
    n = len(values)
    if len(x_m) != n:
        raise ToolError(f"values has {n} entries but x_m has {len(x_m)}")
    _check_domains(domains, n)
    _check_vario(sill, nugget)
    if x_end_m <= x_start_m:
        raise ToolError(f"x_end_m ({x_end_m:g}) must exceed x_start_m ({x_start_m:g})")
    n_grid = int(math.floor((x_end_m - x_start_m) / step_m + 1e-9)) + 1
    if n_grid > MAX_GRID:
        raise ToolError(f"{n_grid} grid points exceed {MAX_GRID}: increase step_m or shorten the reach")
    xo = np.asarray(x_m, float)
    zo = np.asarray(values, float)
    if len(np.unique(xo)) != n:
        raise ToolError("two boreholes share a chainage: merge identical observations or remove contradictory ones")
    xs = x_start_m + step_m * np.arange(n_grid)
    if x0_m is not None:
        if not (x_start_m <= x0_m <= x_end_m):
            raise ToolError(f"x0_m ({x0_m:g}) lies outside the reach {x_start_m:g}-{x_end_m:g} m")
        xs = np.unique(np.append(xs, x0_m))

    def cov(d):
        return sill - _gamma(d, model, range_m, sill, nugget)

    Koo = cov(xo[:, None] - xo[None, :])
    Kso = cov(xs[:, None] - xo[None, :])
    Kss = cov(xs[:, None] - xs[None, :])
    w = np.linalg.solve(Koo, Kso.T)
    mu = mean_value + w.T @ (zo - mean_value)
    C = Kss - Kso @ w
    C = 0.5 * (C + C.T)
    vals, vecs = np.linalg.eigh(C)
    L = vecs * np.sqrt(np.clip(vals, 0, None))
    rng = np.random.default_rng(seed)
    sims = mu[:, None] + L @ rng.standard_normal((len(mu), n_realisations))
    mins = sims.min(axis=0)
    real_sd = float(np.mean(sims.std(axis=0)))
    out = {"n_grid": int(len(xs)), "kriged_min": float(mu.min()),
           "reach_min_p50": float(np.percentile(mins, 50)), "reach_min_p05": float(np.percentile(mins, 5)),
           "kriged_field_sd": float(mu.std()), "realisation_field_sd": real_sd,
           "variability_ratio": float(mu.std()) / real_sd if real_sd > 0 else None}
    notes = [f"{n_realisations} realisations, seed {seed}: Monte Carlo results vary as 1/sqrt(n)",
             "valid inside one stationary domain only; the mean and sill are those of that domain"]
    if threshold is not None:
        out["p_reach_min_below_threshold"] = float(np.mean(mins < threshold))
    if x0_m is not None:
        i = int(np.argmin(np.abs(xs - x0_m)))
        out.update({"x0_kriged": float(mu[i]), "x0_kriging_sd": float(math.sqrt(max(C[i, i], 0.0))),
                    "x0_sim_mean": float(sims[i].mean()), "x0_sim_sd": float(sims[i].std())})
        if threshold is not None:
            out["p_x0_below_threshold"] = float(np.mean(sims[i] < threshold))
    if np.all((xo < x_start_m) | (xo > x_end_m)):
        notes.append("no borehole lies inside the reach")
    out["notes"] = notes
    return out


_CONF = (("high", 0.0, 1.0), ("moderate", 1.0, 3.0), ("low", 3.0, math.inf))


def _confidence(sd_m: float) -> str:
    if sd_m < 1.0:
        return "high"
    if sd_m <= 3.0:
        return "moderate"
    return "low"


@tool("geomodel_confidence_class", chapters="6", book_ref="fig:contact-probability",
      summary="Confidence class (high, moderate, low) of a modelled contact from its standard deviation",
      params={"sd_m": {"type": "number", "minimum": 0,
                       "description": "standard deviation of the estimated contact elevation (m), not the variance"}},
      returns={"confidence_class": "high, moderate or low", "lower_m": "lower bound of the class (m)",
               "upper_m": "upper bound of the class (m), null if unbounded"})
def geomodel_confidence_class(sd_m):
    """Confidence classification along the alignment (Chapter 6, sec:uncertainty-representation and
    fig:contact-probability): high where the standard deviation of the estimated contact is below 1 m, moderate
    from 1 to 3 m, low above 3 m. The criteria are those of the book's figure; a project should state its own."""
    c = _confidence(sd_m)
    lo, hi = {k: (a, b) for k, a, b in _CONF}[c]
    return {"confidence_class": c, "lower_m": lo, "upper_m": hi if math.isfinite(hi) else None,
            "notes": ["criteria: high < 1 m, moderate 1-3 m, low > 3 m (fig:contact-probability)"]}


@tool("geomodel_contact_probability", chapters="6", book_ref="sec:uncertainty-representation",
      summary="Probability that a modelled contact lies above a given elevation, with the 5 and 95 per cent levels",
      params={"contact_z_m": {"type": "number",
                              "description": "estimated (kriged) contact ELEVATION (m, positive up), not a depth"},
              "sd_m": {"type": "number", "minimum": 0,
                       "description": "standard deviation of the contact elevation (m), e.g. the kriging sd"},
              "level_z_m": {"type": "number",
                            "description": "ELEVATION of the level of interest (m, positive up), e.g. the crown; "
                                           "a depth below ground must be converted to an elevation"}},
      returns={"p_contact_above": "probability that the contact lies above the level (-)",
               "p_contact_below": "probability that the contact lies below the level (-)",
               "p_rock_at_level": "probability of rock (the unit below the contact) at the level (-)",
               "z_p05_m": "elevation the contact exceeds with 5 per cent probability (m)",
               "z_p95_m": "elevation the contact exceeds with 95 per cent probability (m)",
               "confidence_class": "high, moderate or low from sd"})
def geomodel_contact_probability(contact_z_m, sd_m, level_z_m):
    """Probability of lithology at a level (Chapter 6, fig:contact-probability): with the contact elevation Gaussian
    about its kriged value (as in the book's conditional simulations, whose proportion this reproduces
    analytically), P(contact above z) = 1 - Phi((z - mu)/s). sd = 0 only at a borehole.
    The unit below the contact (rock in the figure) is present at z when the contact lies above z. Elevations,
    positive up; convert depths first. Returns the 5 and 95 per cent levels and the confidence class."""
    notes = ["analytic Gaussian equivalent of the proportion of conditional simulations in fig:contact-probability"]
    if sd_m == 0:
        p = 1.0 if contact_z_m > level_z_m else 0.0
        notes.append("sd = 0 is valid only AT a borehole that proves the contact; a missing sd is not zero: a single "
                     "modelled surface carries no probability information (sec:uncertainty-representation), so "
                     "ask for the sd or the realisations instead")
        z05 = z95 = contact_z_m
    else:
        t = (level_z_m - contact_z_m) / sd_m
        p = 0.5 * math.erfc(t / math.sqrt(2.0))
        k = 1.6448536269514722
        z05, z95 = contact_z_m + k * sd_m, contact_z_m - k * sd_m
    return {"p_contact_above": p, "p_contact_below": 1.0 - p, "p_rock_at_level": p, "z_p05_m": z05,
            "z_p95_m": z95, "confidence_class": _confidence(sd_m), "notes": notes}


_SOURCES = {"laboratory_specimen": (0.04, 0.12), "borehole_core": (0.05, 0.1), "tbm_advance": (1.0, 2.0),
            "mapped_face": (5.0, 15.0), "seismic_refraction": (10.0, 100.0)}
_DECISIONS = {"construction_control": (0.5, 3.0), "detailed_design": (0.5, 5.0), "reference_design": (2.0, 10.0),
              "route_selection": (500.0, 10000.0)}


@tool("geomodel_support_scale", chapters="6", book_ref="fig:support-scale",
      summary="Compare the support length of a data source with the resolution a decision needs",
      params={"source": {"type": "string", "enum": list(_SOURCES), "description": "data source"},
              "decision": {"type": "string", "enum": list(_DECISIONS), "description": "decision the model serves"}},
      returns={"source_lo_m": "source support, lower (m)", "source_hi_m": "source support, upper (m)",
               "decision_lo_m": "decision resolution, lower (m)", "decision_hi_m": "decision resolution, upper (m)",
               "orders_finer": "log10 of decision/source characteristic length (geometric means) (-)",
               "relation": "finer, overlapping or coarser", "matching_sources": "sources overlapping the decision"})
def geomodel_support_scale(source, decision):
    """Data support against decision resolution (Chapter 6, fig:support-scale, indicative ranges of
    sec:data-support and sec:model-resolution). Returns both ranges, how many orders of magnitude finer the source
    is than the decision (geometric means), whether the ranges overlap, and which sources overlap the decision.
    Point data are one to two orders finer than design and construction decisions (four or more against route
    selection); dense indirect data define geometry, sparse direct data assign properties."""
    s_lo, s_hi = _SOURCES[source]
    d_lo, d_hi = _DECISIONS[decision]
    orders = math.log10(math.sqrt(d_lo * d_hi) / math.sqrt(s_lo * s_hi))
    rel = "overlapping" if (s_hi >= d_lo and s_lo <= d_hi) else ("finer" if s_hi < d_lo else "coarser")
    match = [k for k, (a, b) in _SOURCES.items() if b >= d_lo and a <= d_hi]
    return {"source_lo_m": s_lo, "source_hi_m": s_hi, "decision_lo_m": d_lo, "decision_hi_m": d_hi,
            "orders_finer": orders, "relation": rel, "matching_sources": match, "notes": []}


_MODEL_TYPES = {
    "geological": "interprets units, contacts and structures",
    "hydrogeological": ("adds aquifers, aquitards, heads and boundaries; its flow domains need not share the "
                        "geological unit boundaries (one unit may hold several flow domains, a permeable fault "
                        "may connect units)"),
    "ground": "attaches material behaviour and design parameters",
    "design": "the idealisation actually meshed and solved",
}


@tool("geomodel_model_types", chapters="6", book_ref="sec:model-types",
      summary="The four models a project carries (geological, hydrogeological, ground, design) and what each holds",
      params={"model": {"type": "string", "enum": list(_MODEL_TYPES), "default": None,
                        "description": "one model type; omit for all four"}},
      returns={"models": "model type -> what it holds"})
def geomodel_model_types(model=None):
    """Model types of Chapter 6 (sec:model-types): the geological model interprets units, contacts and structures;
    the hydrogeological model adds aquifers, aquitards, heads and boundaries; the ground model attaches material
    behaviour and design parameters; the design model is the idealisation meshed and solved. Each has its own
    tolerance; building them as one object passes the finest requirement to every user."""
    keys = [model] if model else list(_MODEL_TYPES)
    return {"models": {k: _MODEL_TYPES[k] for k in keys},
            "notes": ["keep the four distinct: each has a different tolerance (a contact misplaced by 5 m may "
                      "suit route selection and not a segment ring's design load)"]}
