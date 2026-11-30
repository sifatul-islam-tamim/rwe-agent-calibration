"""Exploratory stress test: does calibration still work when the test bed's confounding departs from its assumptions?

Usage: python src/stress_calibration.py <base.duckdb> <v2_dir> <out_dir> [replicates]
Re-draws the simulated events of test bed 2 (as testbed_mc.py does) under four scenarios, analyses every control
once per replicate with two fixed analyses, and applies leave-one-outcome-out calibration (analyze.loo_calibrate).

Scenarios
  as_built        the stored per-outcome coefficients; positive controls injected using s and u (as test bed 2)
  heterogeneous   beta_k ~ N(0.25, 0.30) and gamma_k ~ N(0.20, 0.30), re-drawn per replicate (bias varies in size
                  and sign across outcomes)
  measured_pc     stored coefficients; positive-control events injected from measured covariates only, at
                  (RR - 1) * (lam0 + c * exp(beta * s) * mean(exp(gamma * u))), so the label RR is approximate
  both            heterogeneous and measured_pc together
Analyses
  crude           Cox model with treatment only (the agent's estimates were close to this)
  s_adjusted      Cox model with treatment and s (adjustment for the recorded confounders)
One estimate per control per replicate, so there is no pseudo-replication.
"""
import json
import os
import sys
from multiprocessing import Pool

import duckdb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

sys.path.insert(0, "src")
from analyze import loo_calibrate, operating  # noqa: E402
from cohorts import new_user_cohorts, add_outcome, TAR_START  # noqa: E402
from controls import WASHOUT  # noqa: E402
from testbed_mc import first_event  # noqa: E402

SCENARIOS = ["as_built", "heterogeneous", "measured_pc", "both"]
HET_BETA, HET_GAMMA = (0.25, 0.30), (0.20, 0.30)
Z = 1.959963984540054


def prepare(base_db, v2):
    """Per comparison: the helper cohort with s, u and follow-up, and each control's real event days."""
    meta = json.load(open(os.path.join(v2, "truth", "tasks_meta.json")))
    lat = pd.read_parquet(os.path.join(v2, "truth", "latent.parquet"))
    con = duckdb.connect(base_db, read_only=True)
    out = []
    for p in meta["pairs"]:
        coh = new_user_cohorts(con, p["t"], p["c"], p["indication"], washout=WASHOUT).sort_values("person_id").reset_index(drop=True)
        coh = coh.merge(lat[lat.pair == p["id"]][["person_id", "s", "u"]], on="person_id")
        fu_all = add_outcome(con, coh[["person_id", "index_date", "treatment"]], "__none__").set_index("person_id").time
        ctrl = []
        for o in p["outcomes"]:
            real = add_outcome(con, coh, o["code"]).merge(coh[["person_id", "s", "u"]], on="person_id")
            ctrl.append({"code": o["code"], "true_rr": o["true_rr"], "beta": o["beta"], "gamma": o["gamma"],
                         "sim_null": o["sim_null"], "person_id": real.person_id.values,
                         "real_day": np.where(real.event == 1, real.time, np.inf), "real_events": real.event.values,
                         "real_time": real.time.values, "fu": real.person_id.map(fu_all).values.astype(float),
                         "t": real.treatment.values, "s": real.s.values, "u": real.u.values})
        out.append((p["id"], ctrl))
    con.close()
    return out


def estimate(rng, c, scenario):
    """One re-draw of control c under the scenario; returns {analysis: (log HR, SE)}."""
    het = scenario in ("heterogeneous", "both")
    beta = rng.normal(*HET_BETA) if het else c["beta"]
    gamma = rng.normal(*HET_GAMMA) if het else c["gamma"]
    w = np.exp(beta * c["s"] + gamma * c["u"])
    k = c["sim_null"] / (w * c["fu"]).sum()
    lam0 = c["real_events"].sum() / c["real_time"].sum()
    rate = k * w
    if c["true_rr"] > 1:
        base = lam0 + (k * np.exp(beta * c["s"]) * np.exp(gamma * c["u"]).mean() if scenario in ("measured_pc", "both") else rate)
        rate = rate + np.where(c["t"] == 1, (c["true_rr"] - 1) * base, 0.0)
    day = np.minimum(c["real_day"], first_event(rng, rate, c["fu"]))
    ev = np.isfinite(day)
    d = pd.DataFrame({"time": np.where(ev, day, c["fu"]), "event": ev.astype(int), "treatment": c["t"], "s": c["s"]})
    d = d[d.time >= TAR_START]
    res = {}
    for name, cols in (("crude", ["time", "event", "treatment"]), ("s_adjusted", ["time", "event", "treatment", "s"])):
        row = CoxPHFitter().fit(d[cols], "time", "event").summary.loc["treatment"]
        res[name] = (row["coef"], row["se(coef)"])
    return res


def metrics(df):
    """Raw and leave-one-out calibrated operating characteristics for one replicate of one analysis."""
    df = df.assign(complete=True, base=df.outcome, hr=np.exp(df.log_rr), ci_low=np.exp(df.log_rr - Z * df.se),
                   ci_high=np.exp(df.log_rr + Z * df.se)).reset_index(drop=True)
    g = loo_calibrate(df)
    raw, cal = operating(g), operating(g, calibrated=True)
    return {"type1_raw": raw["type1"][0], "type1_cal": cal["type1"][0], "cover_raw": raw["coverage_all"][0],
            "cover_cal": cal["coverage_all"][0], "power_raw": raw["power_pc"][0], "power_cal": cal["power_pc"][0],
            "unbounded": cal["unbounded"]}


def run(args):
    scenario, base_db, v2, reps, seed = args
    rng = np.random.default_rng(seed)
    data = prepare(base_db, v2)
    rows = []
    for r in range(reps):
        for pair, ctrl in data:
            est = {a: [] for a in ("crude", "s_adjusted")}
            for c in ctrl:
                for a, (lr, se) in estimate(rng, c, scenario).items():
                    est[a].append({"outcome": c["code"], "true_rr": c["true_rr"], "log_rr": lr, "se": se})
            for a, e in est.items():
                rows.append({"scenario": scenario, "analysis": a, "pair": pair, "rep": r, **metrics(pd.DataFrame(e))})
        print(scenario, "replicate", r + 1, "of", reps, flush=True)
    return rows


def main():
    base_db, v2, out = sys.argv[1:4]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    os.makedirs(out, exist_ok=True)
    jobs = [(s, base_db, v2, reps, 20261116 + i) for i, s in enumerate(SCENARIOS)]
    with Pool(len(jobs)) as pool:
        rows = [r for part in pool.map(run, jobs) for r in part]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "stress_reps.csv"), index=False)
    summ = df.groupby(["scenario", "analysis", "pair"], sort=False).agg(["mean", "std"]).drop(columns="rep").round(3)
    summ.to_csv(os.path.join(out, "stress_summary.csv"))
    print(summ.to_string())


if __name__ == "__main__":
    main()
