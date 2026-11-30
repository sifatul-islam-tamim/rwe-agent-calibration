"""Outcome-level and cluster-bootstrap analyses of the agent runs (added after review; see docs/LOG.md 2026-11-15).

Usage: python src/robustness.py <analysis_dir> [resamples]
Reads <analysis_dir>/runs_calibrated.csv (written by analyze.py) and writes <analysis_dir>/robustness.json with:
  cluster_boot   per comparison and pooled, primary and sensitivity: point estimate and 95 % cluster-bootstrap interval
                 (outcomes resampled with replacement within each comparison; the leave-one-out calibration of each
                 run is held fixed) for raw and calibrated type-I error, coverage and power, and for raw minus
                 calibrated type-I error
  outcome_level  one estimate per control (the complete run with the median log HR; the lower of the two middle runs
                 when the count is even), recalibrated leave-one-outcome-out; raw and calibrated metrics
  genuine_runs   runs not from duplicated cohorts, scored under the primary calibration (fitted with them)
  g3_subset      controls with >= 5 complete runs, scored under the calibration fitted on the whole comparison
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from analyze import loo_calibrate, operating  # noqa: E402

RNG = np.random.default_rng(20261117)


def rates(d):
    """Raw and calibrated rates from complete runs with fixed calibration columns."""
    d = d[d.complete]
    t = np.log(d.true_rr)
    lo, hi = np.log(d.ci_low), np.log(d.ci_high)
    sig, cov = (lo > 0) | (hi < 0), (lo <= t) & (t <= hi)
    cs, cc, nc = d.cal_sig.astype(bool), d.cal_cover.astype(bool), d.true_rr == 1
    out = {"type1_raw": sig[nc].mean(), "type1_cal": cs[nc].mean(), "cover_raw": cov.mean(), "cover_cal": cc.mean(),
           "power_raw": sig[~nc].mean(), "power_cal": cs[~nc].mean()}
    out["type1_diff"] = out["type1_raw"] - out["type1_cal"]
    return out


def boot(d, n):
    """Point estimates and cluster-bootstrap intervals; resampling is by outcome within each comparison."""
    groups = {p: {b: g for b, g in gp.groupby("base")} for p, gp in d.groupby("pair")}
    draws = []
    for _ in range(n):
        parts = []
        for bases in groups.values():
            keys = list(bases)
            parts += [bases[keys[i]] for i in RNG.integers(0, len(keys), len(keys))]
        draws.append(rates(pd.concat(parts)))
    draws = pd.DataFrame(draws)
    est = rates(d)
    return {k: [round(float(est[k]), 3)] + [round(float(x), 3) for x in np.nanpercentile(draws[k], [2.5, 97.5])] for k in est}


def summary(g):
    raw, cal = operating(g), operating(g, calibrated=True)
    return {"n_complete": int(g.complete.sum()), "type1_raw": raw["type1"], "type1_cal": cal["type1"],
            "cover_raw": raw["coverage_all"], "cover_cal": cal["coverage_all"], "power_raw": raw["power_pc"],
            "power_cal": cal["power_pc"], "unbounded": cal["unbounded"]}


def median_run(g):
    g = g[g.complete].sort_values("log_rr")
    return g.iloc[[(len(g) - 1) // 2]] if len(g) else g


def main():
    an = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    r = pd.read_csv(f"{an}/runs_calibrated.csv")
    sens = pd.concat([loo_calibrate(g.assign(complete=g.complete & ~g.dup_cohort)) for _, g in r.groupby("pair")])
    rep = {"cluster_boot": {}, "outcome_level": {}, "genuine_runs": {}, "g3_subset": {}}
    for label, d in (("primary", r), ("sensitivity", sens)):
        rep["cluster_boot"][label] = {p: boot(g, n) for p, g in d.groupby("pair")}
        rep["cluster_boot"][label]["pooled"] = boot(d, n)
        one = pd.concat([median_run(g) for _, g in d.groupby(["pair", "base"])])
        rep["outcome_level"][label] = {p: summary(loo_calibrate(g)) for p, g in one.groupby("pair")}
    for p, g in r.groupby("pair"):
        rep["genuine_runs"][p] = summary(g[~g.dup_cohort])
        per = g[g.complete & (g.true_rr == 1)].groupby("base").size()
        rep["g3_subset"][p] = {"outcomes": int((per >= 5).sum()), **summary(g[g.base.isin(per[per >= 5].index)])}
    json.dump(rep, open(f"{an}/robustness.json", "w"), indent=1, default=float)
    print(json.dumps(rep, indent=1, default=lambda x: round(float(x), 3)))


if __name__ == "__main__":
    main()
