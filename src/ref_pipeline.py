"""Deterministic reference analysis: large-scale PS (L1 logistic), 1:1 caliper matching, Cox PH.

Usage: python src/ref_pipeline.py data/testbed1/rwe_agent.duckdb data/testbed1/tasks_meta.json results/testbed1/reference.csv
"""
import json
import sys

import duckdb
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import sparse
from sklearn.linear_model import LogisticRegressionCV

sys.path.insert(0, "src")
from cohorts import new_user_cohorts, add_outcome  # noqa: E402

LOOKBACK = 365
MIN_COUNT = 20
# Reference design: first-line (treatment-naive) new users; any prior antihypertensive excludes.
FIRST_LINE_EXCLUDE = ["lisinopril", "hydrochlorothiazide", "amlodipine", "losartan", "benazepril"]


def covariates(con, cohort):
    """Sparse binary covariates: conditions and drug ingredients-as-names in the 365 d before index, plus demographics."""
    con.register("_coh0", cohort[["person_id", "index_date"]])
    con.execute("CREATE OR REPLACE TEMP TABLE _coh AS SELECT person_id, CAST(index_date AS DATE) AS index_date FROM _coh0")
    q = f"""
    SELECT c.person_id, 'cond_' || co.condition_source_value AS f FROM _coh c JOIN condition_occurrence co USING (person_id)
      WHERE co.condition_start_date BETWEEN c.index_date - {LOOKBACK} AND c.index_date - 1
    UNION
    SELECT c.person_id, 'drug_' || de.drug_source_value FROM _coh c JOIN drug_exposure de USING (person_id)
      WHERE de.drug_exposure_start_date BETWEEN c.index_date - {LOOKBACK} AND c.index_date - 1
    """
    long = con.execute(q).df()
    demo = con.execute("""SELECT c.person_id, year(c.index_date) - p.year_of_birth AS age,
                          p.gender_source_value, p.race_source_value, year(c.index_date) AS yr
                          FROM _coh c JOIN person p USING (person_id)""").df()
    con.unregister("_coh0")
    keep = long["f"].value_counts()
    long = long[long["f"].isin(keep[keep >= MIN_COUNT].index)]
    pids = {p: i for i, p in enumerate(cohort["person_id"])}
    feats = {f: j for j, f in enumerate(sorted(long["f"].unique()))}
    X = sparse.csr_matrix((np.ones(len(long)), (long["person_id"].map(pids), long["f"].map(feats))),
                          shape=(len(pids), len(feats)))
    demo = demo.set_index("person_id").loc[cohort["person_id"]]
    D = pd.get_dummies(pd.DataFrame({
        "age_grp": (demo["age"] // 5).astype(int).astype(str),
        "sex": demo["gender_source_value"], "race": demo["race_source_value"],
        "year": demo["yr"].astype(str)}), dtype=float)
    return sparse.hstack([X, sparse.csr_matrix(D.values)]).tocsr()


def propensity(con, cohort, seed=0):
    X = covariates(con, cohort)
    y = cohort["treatment"].values
    m = LogisticRegressionCV(Cs=[0.01, 0.03, 0.1, 0.3, 1.0], cv=3, penalty="l1", solver="liblinear",
                             scoring="neg_log_loss", random_state=seed, max_iter=2000)
    m.fit(X, y)
    return m.predict_proba(X)[:, 1]


def match(cohort, ps, caliper_sd=0.2):
    """Greedy 1:1 nearest-neighbour matching on the PS logit within a caliper, without replacement.

    Every unit of the smaller arm, in cohort order, takes the closest unused unit of the larger arm
    within the caliper; used units are skipped with linked-list pointers, so ties never block a match.
    """
    logit = np.log(ps / (1 - ps))
    cal = caliper_sd * logit.std()
    t = np.where(cohort["treatment"].values == 1)[0]
    c = np.where(cohort["treatment"].values == 0)[0]
    small, big = (t, c) if len(t) <= len(c) else (c, t)
    order = np.argsort(logit[big], kind="stable")
    vals = logit[big][order]
    n = len(vals)
    left, right = np.arange(-1, n - 1), np.arange(1, n + 1)  # neighbours among unused units
    alive = np.ones(n, bool)
    pairs = []
    for i in small:
        x = logit[i]
        k = int(np.searchsorted(vals, x))
        lo, hi = k - 1, k
        while lo >= 0 and not alive[lo]:
            lo = left[lo]
        while hi < n and not alive[hi]:
            hi = right[hi]
        cands = [(abs(vals[j] - x), j) for j in (lo, hi) if 0 <= j < n]
        if not cands:
            break
        d, j = min(cands)
        if d > cal:
            continue
        alive[j] = False
        if left[j] >= 0:
            right[left[j]] = right[j]
        if right[j] < n:
            left[right[j]] = left[j]
        pairs.append((i, big[order[j]]))
    rows, strata = [], []
    for k, (a, b) in enumerate(pairs):
        rows += [a, b]; strata += [k, k]
    return np.array(rows), np.array(strata)


def cox_hr(df):
    cph = CoxPHFitter()
    cph.fit(df[["time", "event", "treatment", "stratum"]], "time", "event", cluster_col="stratum", formula="treatment")
    s = cph.summary.loc["treatment"]
    return float(np.exp(s["coef"])), float(np.exp(s["coef lower 95%"])), float(np.exp(s["coef upper 95%"])), float(s["se(coef)"])


def main():
    db, meta_path, out = sys.argv[1:4]
    meta = json.load(open(meta_path))
    con = duckdb.connect(db, read_only=True)
    rows = []
    for pair in meta["pairs"]:
        coh = new_user_cohorts(con, pair["t"], pair["c"], pair.get("indication"), exclude_prior=FIRST_LINE_EXCLUDE)
        coh = coh.sort_values("person_id").reset_index(drop=True)
        ps = propensity(con, coh)
        idx, strata = match(coh, ps)
        matched = coh.iloc[idx].assign(stratum=strata)
        print(pair["id"], "cohort", len(coh), "matched", len(matched), flush=True)
        for o in pair["outcomes"]:
            d = add_outcome(con, matched.drop(columns="stratum"), o["code"]).merge(
                matched[["person_id", "stratum"]], on="person_id")
            # A person with the outcome before day 1 is dropped together with their matched partner.
            d = d[d.groupby("stratum").person_id.transform("size") == 2]
            try:
                hr, lo, hi, se = cox_hr(d)
            except Exception as e:  # too few events etc.
                hr = lo = hi = se = np.nan
            rows.append({"pair": pair["id"], "outcome": o["code"], "true_rr": o["true_rr"],
                         "n": len(d), "events": int(d["event"].sum()), "hr": hr, "ci_low": lo, "ci_high": hi, "se": se})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main()
