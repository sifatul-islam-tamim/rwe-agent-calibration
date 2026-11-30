"""Python re-implementation of OHDSI EmpiricalCalibration (v3.1.4, non-legacy).

Null:   logRr_i ~ N(mu, sd^2 + se_i^2), fitted by maximum likelihood.
Error:  logRr_i ~ N(a + b*t_i, (c + d*|t_i|)^2 + se_i^2), t_i = true log effect.
CI:     bounds x solve (mean(x) - logRr) / sqrt(sd(x)^2 + se^2) = -z.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats

MAX_ABS_LOG_RR = np.log(100)


def _clean(log_rr, se, *extra):
    log_rr = np.asarray(log_rr, float)
    se = np.asarray(se, float)
    keep = np.isfinite(log_rr) & np.isfinite(se) & (np.abs(log_rr) <= MAX_ABS_LOG_RR)
    return (log_rr[keep], se[keep]) + tuple(np.asarray(e, float)[keep] for e in extra)


def _neg_ll(mean, sd, log_rr, se):
    var = sd ** 2 + se ** 2
    return float(np.sum(0.5 * np.log(2 * np.pi * var) + (log_rr - mean) ** 2 / (2 * var)))


def fit_null(log_rr, se_log_rr) -> tuple[float, float]:
    """Return (mean, sd) of the empirical null distribution."""
    log_rr, se = _clean(log_rr, se_log_rr)
    if log_rr.size == 0:
        return (np.nan, np.nan)

    def f(theta):
        return _neg_ll(theta[0], np.exp(theta[1]), log_rr, se)

    best = None
    for start_sd in (0.01, 0.1, 0.5, 1.0):  # multi-start: sd can sit at ~0
        r = optimize.minimize(f, x0=[np.mean(log_rr), np.log(start_sd)], method="Nelder-Mead",
                              options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000})
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0]), float(np.exp(best.x[1]))


def calibrate_p(null, log_rr, se_log_rr, two_sided=True):
    mean, sd = null
    log_rr = np.asarray(log_rr, float)
    se = np.asarray(se_log_rr, float)
    denom = np.sqrt(sd ** 2 + se ** 2)
    p_upper = stats.norm.cdf((mean - log_rr) / denom)
    p_lower = stats.norm.cdf((log_rr - mean) / denom)
    p = 2 * np.minimum(p_upper, p_lower) if two_sided else p_upper
    return np.where(np.isfinite(log_rr) & np.isfinite(se), p, np.nan)


def fit_systematic_error_model(log_rr, se_log_rr, true_log_rr):
    """Return (meanIntercept, meanSlope, sdIntercept, sdSlope)."""
    log_rr, se, t = _clean(log_rr, se_log_rr, true_log_rr)

    def f(theta):
        mean = theta[0] + theta[1] * t
        sd = theta[2] + theta[3] * np.abs(t)
        if np.any(sd < 0):
            return 1e10
        return _neg_ll(mean, sd, log_rr, se)

    best = None
    for x0 in ([0, 1, 0.1, 0], [0, 1, 0.01, 0.01], [0, 1, 0.3, 0.1]):
        r = optimize.minimize(f, x0=x0, method="Nelder-Mead",
                              options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 40000})
        if best is None or r.fun < best.fun:
            best = r
    return tuple(float(v) for v in best.x)


def calibrate_ci(log_rr, se_log_rr, model, ci_width=0.95):
    """Return arrays (logRr, logLb95Rr, logUb95Rr, seLogRr) calibrated with the error model."""
    a, b, c, d = model
    z = stats.norm.ppf((1 - ci_width) / 2)  # negative

    def solve(lr, s, zz):
        g = lambda x: zz + (a + b * x - lr) / np.sqrt((c + d * abs(x)) ** 2 + s ** 2)
        lo, hi = -100.0, 100.0
        if np.sign(g(lo)) == np.sign(g(hi)):
            return np.nan
        return optimize.brentq(g, lo, hi, xtol=1e-12)

    out = []
    for lr, s in zip(np.asarray(log_rr, float), np.asarray(se_log_rr, float)):
        if not (np.isfinite(lr) and np.isfinite(s)):
            out.append((np.nan,) * 4)
            continue
        est = solve(lr, s, 0.0)
        lb = solve(lr, s, -z)
        ub = solve(lr, s, z)
        out.append((est, lb, ub, (ub - lb) / (2 * stats.norm.ppf(1 - (1 - ci_width) / 2))))
    arr = np.array(out)
    return arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]


def in_calibrated_ci(log_rr, se_log_rr, model, theta, ci_width=0.95):
    """True where `theta` lies in the calibrated confidence set.

    The set is {x : |log_rr - (a + b x)| <= z * sqrt((c + d|x|)^2 + se^2)}. When |b| < z d it is unbounded
    and may be a union of two rays, so membership is tested directly rather than through interval bounds.
    """
    a, b, c, d = model
    z = stats.norm.ppf(1 - (1 - ci_width) / 2)
    lr, s, th = (np.asarray(v, float) for v in (log_rr, se_log_rr, theta))
    return np.abs(lr - (a + b * th)) <= z * np.sqrt((c + d * np.abs(th)) ** 2 + s ** 2)


def se_from_ci(hr, lo, hi):
    """Standard error of log(hr) implied by a symmetric 95 % CI on the log scale."""
    return (np.log(hi) - np.log(lo)) / (2 * 1.959963984540054)
