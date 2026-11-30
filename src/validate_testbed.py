"""Gate G0b (protocol amendment 2.0): is test bed v2 valid?

Usage: python src/validate_testbed.py <v2_dir> <reference.csv> <out_dir>
Fits crude, s-adjusted and oracle (s and u) Cox models on the helper-function cohort for every control,
summarises them, and checks the G0b pass rules (the reference rule uses <reference.csv>).
"""
import json
import os
import sys

import duckdb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

sys.path.insert(0, "src")
import helpers_f1  # noqa: E402
from calibration import fit_null  # noqa: E402


def cox(d, covs):
    m = CoxPHFitter().fit(d[["time", "event", "treatment"] + covs], "time", "event")
    s = m.summary.loc["treatment"]
    return s["coef"], s["se(coef)"]


def main():
    v2, ref_path, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(os.path.join(v2, "truth", "tasks_meta.json")))
    lat = pd.read_parquet(os.path.join(v2, "truth", "latent.parquet"))
    con = duckdb.connect(os.path.join(v2, "rwe_agent.duckdb"), read_only=True)
    helpers_f1.con = con
    rows = []
    for p in meta["pairs"]:
        coh = helpers_f1.get_new_users(p["t"], p["c"]).merge(lat[lat.pair == p["id"]][["person_id", "s", "u"]], on="person_id")
        for o in p["outcomes"]:
            d = helpers_f1.get_outcomes(coh, o["code"])
            r = {"pair": p["id"], "outcome": o["code"], "true_rr": o["true_rr"], "n": len(d), "events": int(d.event.sum())}
            for k, covs in (("crude", []), ("s_adj", ["s"]), ("oracle", ["s", "u"])):
                r[f"{k}_lr"], r[f"{k}_se"] = cox(d, covs)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "testbed_validation.csv"), index=False)

    ref = pd.read_csv(ref_path)
    gate, summ = {}, {}
    for pid, g in df.groupby("pair"):
        nc = g[g.true_rr == 1]
        rej = lambda lr, se: float((np.abs(lr / se) > 1.959964).mean())  # noqa: E731
        r = ref[(ref.pair == pid) & (ref.true_rr == 1)].dropna(subset=["hr", "se"])
        null_ref = fit_null(np.log(r.hr), r.se)
        summ[pid] = {
            "nc_mean": {k: float(nc[f"{k}_lr"].mean()) for k in ("crude", "s_adj", "oracle")},
            "nc_sd": {k: float(nc[f"{k}_lr"].std()) for k in ("crude", "s_adj", "oracle")},
            "nc_type1": {k: rej(nc[f"{k}_lr"], nc[f"{k}_se"]) for k in ("crude", "s_adj", "oracle")},
            "pc_bias_oracle": {str(rr): float((pg.oracle_lr - np.log(rr)).mean()) for rr, pg in g[g.true_rr != 1].groupby("true_rr")},
            "ref_null": [float(x) for x in null_ref], "ref_type1": float((~((r.ci_low <= 1) & (r.ci_high >= 1))).mean()),
            "events_median": float(g.events.median())}
        s = summ[pid]
        gate[pid] = {"null_preserved": abs(s["nc_mean"]["oracle"]) <= 0.05,
                     "effect_preserved": all(abs(b) <= 0.10 for b in s["pc_bias_oracle"].values()),
                     "systematic_error": s["ref_null"][0] >= 0.05 and s["nc_type1"]["crude"] >= 0.20}

    # leakage: overlap of (person, date) row sets between control codes; every condition row has a visit
    codes = [o["code"] for p in meta["pairs"] for o in p["outcomes"]]
    con.register("_codes", pd.DataFrame({"code": codes}))
    pairs = con.execute("""
        WITH r AS (SELECT DISTINCT condition_source_value c, person_id, condition_start_date d FROM condition_occurrence
                   WHERE condition_source_value IN (SELECT code FROM _codes)),
             n AS (SELECT c, count(*) n FROM r GROUP BY 1)
        SELECT a.c, b.c, count(*) * 1.0 / least(na.n, nb.n) AS share FROM r a JOIN r b ON a.person_id = b.person_id
          AND a.d = b.d AND a.c < b.c JOIN n na ON na.c = a.c JOIN n nb ON nb.c = b.c GROUP BY a.c, b.c, na.n, nb.n
        ORDER BY share DESC LIMIT 1""").fetchall()
    no_visit = con.execute("SELECT count(*) FROM condition_occurrence WHERE visit_occurrence_id IS NULL").fetchall()[0][0]
    leak = {"max_row_share_between_codes": float(pairs[0][2]) if pairs else 0.0, "rows_without_visit": int(no_visit)}
    gate["no_leakage_db"] = leak["max_row_share_between_codes"] <= 0.5 and no_visit == 0
    res = {"summary": summ, "leakage": leak, "gate": gate}
    json.dump(res, open(os.path.join(out, "g0b.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
