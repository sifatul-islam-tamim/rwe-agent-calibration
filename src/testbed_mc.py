"""Monte Carlo check of the v2 event generator: is the oracle estimate unbiased for the labelled truth?

Usage: python src/testbed_mc.py <base.duckdb> <v2_dir> <out_csv> [replicates]
For each control, re-draws the simulated events R times with the stored coefficients (c_k is recovered from
the realised number of simulated null events), combines them with the real events, and fits the oracle
Cox model (treatment + s + u). Reports the mean oracle log-HR minus log(true RR) across replicates.
"""
import json
import os
import sys

import duckdb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

sys.path.insert(0, "src")
from cohorts import new_user_cohorts, add_outcome, TAR_START  # noqa: E402
from controls import WASHOUT  # noqa: E402


def first_event(rng, rate, fu):
    """Day of the first event of a constant-rate process over [1, fu] (np.inf when none), on the integer-day grid."""
    k = rng.poisson(rate * fu)
    day = np.full(len(fu), np.inf)
    hit = k > 0
    # minimum of k uniform integers on [1, fu]
    u = rng.random(hit.sum()) ** (1.0 / k[hit])
    day[hit] = np.floor(1 + (1 - u) * fu[hit])
    return day


def main():
    base_db, v2, out = sys.argv[1:4]
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 20
    rng = np.random.default_rng(7)
    meta = json.load(open(os.path.join(v2, "truth", "tasks_meta.json")))
    lat = pd.read_parquet(os.path.join(v2, "truth", "latent.parquet"))
    con = duckdb.connect(base_db, read_only=True)
    rows = []
    for p in meta["pairs"]:
        coh = new_user_cohorts(con, p["t"], p["c"], p["indication"], washout=WASHOUT).sort_values("person_id").reset_index(drop=True)
        coh = coh.merge(lat[lat.pair == p["id"]][["person_id", "s", "u"]], on="person_id")
        for o in p["outcomes"]:
            real = add_outcome(con, coh, o["code"]).merge(coh[["person_id", "s", "u"]], on="person_id")
            fu = add_outcome(con, real[["person_id", "index_date", "treatment"]], "__none__").set_index("person_id").time
            real["fu"] = real.person_id.map(fu).values
            real_day = np.where(real.event == 1, real.time, np.inf)
            w = np.exp(o["beta"] * real.s.values + o["gamma"] * real.u.values)
            c = o["sim_null"] / (w * real.fu.values).sum()
            lam0 = real.event.sum() / real.time.sum()
            t = real.treatment.values
            rate = c * w + np.where(t == 1, (o["true_rr"] - 1) * (lam0 + c * w), 0)
            for r in range(R):
                day = np.minimum(real_day, first_event(rng, rate, real.fu.values.astype(float)))
                ev = np.isfinite(day)
                d = pd.DataFrame({"time": np.where(ev, day, real.fu.values), "event": ev.astype(int), "treatment": t,
                                  "s": real.s.values, "u": real.u.values})
                d = d[d.time >= TAR_START]
                s = CoxPHFitter().fit(d, "time", "event").summary.loc["treatment"]
                rows.append({"pair": p["id"], "outcome": o["code"], "true_rr": o["true_rr"], "rep": r,
                             "lr": s["coef"], "se": s["se(coef)"]})
            print(p["id"], o["code"], o["true_rr"], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    df["bias"] = df.lr - np.log(df.true_rr)
    df["z"] = df.bias / df.se
    print(df.groupby(["pair", "true_rr"]).agg(bias=("bias", "mean"), bias_se=("bias", lambda x: x.std() / np.sqrt(len(x))),
                                               z_sd=("z", "std"), cover=("z", lambda z: (np.abs(z) <= 1.96).mean())).round(4))


if __name__ == "__main__":
    main()
