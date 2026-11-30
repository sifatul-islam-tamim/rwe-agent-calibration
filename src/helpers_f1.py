"""Fallback F1 helper API, preloaded into the tool-assisted agent's Python session (uses global `con`)."""
import numpy as np
import pandas as pd

TAR_START, TAR_END = 1, 365


def get_new_users(target, comparator, indication_code="59621000", washout=365):
    """New users of `target` (treatment=1) vs `comparator` (treatment=0): first-ever exposure (ingredient
    matched in drug_source_name), no prior use of the other drug, >= washout days of prior observation,
    indication diagnosed on/before index. Returns DataFrame person_id, index_date, treatment."""
    q = f"""
    WITH ft AS (SELECT person_id, min(drug_exposure_start_date) d FROM drug_exposure
                WHERE lower(drug_source_name) LIKE '%{target.lower()}%' GROUP BY 1),
         fc AS (SELECT person_id, min(drug_exposure_start_date) d FROM drug_exposure
                WHERE lower(drug_source_name) LIKE '%{comparator.lower()}%' GROUP BY 1),
         f AS (SELECT t.person_id, t.d index_date, 1 treatment FROM ft t LEFT JOIN fc c USING (person_id)
               WHERE c.d IS NULL OR c.d > t.d
               UNION ALL
               SELECT c.person_id, c.d, 0 FROM fc c LEFT JOIN ft t USING (person_id) WHERE t.d IS NULL OR t.d > c.d)
    SELECT f.* FROM f JOIN observation_period op USING (person_id)
    WHERE f.index_date - op.observation_period_start_date >= {int(washout)} AND f.index_date <= op.observation_period_end_date
      AND EXISTS (SELECT 1 FROM condition_occurrence co WHERE co.person_id = f.person_id
                  AND co.condition_source_value = '{indication_code}' AND co.condition_start_date <= f.index_date)"""
    return con.execute(q).df()


def get_outcomes(cohort, outcome_code):
    """Adds `time` (days, follow-up from day 1 to 365 or end of observation) and `event` (first outcome in
    that window) to a cohort with person_id, index_date; drops persons with the outcome before day 1.
    Other columns of `cohort` are kept."""
    con.register("_h0", cohort[["person_id", "index_date"]].drop_duplicates("person_id"))
    con.execute("CREATE OR REPLACE TEMP TABLE _h AS SELECT person_id, CAST(index_date AS DATE) index_date FROM _h0")
    d = con.execute(f"""
    WITH o AS (SELECT person_id, condition_start_date d FROM condition_occurrence WHERE condition_source_value = '{outcome_code}'),
         pr AS (SELECT DISTINCT h.person_id FROM _h h JOIN o USING (person_id) WHERE o.d < h.index_date + {TAR_START}),
         ev AS (SELECT h.person_id, min(o.d) ev FROM _h h JOIN o USING (person_id)
                WHERE o.d BETWEEN h.index_date + {TAR_START} AND h.index_date + {TAR_END} GROUP BY 1)
    SELECT h.person_id, CAST(ev.ev IS NOT NULL AS INT) event,
           greatest({TAR_START}, date_diff('day', h.index_date,
                    coalesce(ev.ev, least(h.index_date + {TAR_END}, op.observation_period_end_date)))) time
    FROM _h h JOIN observation_period op USING (person_id) LEFT JOIN ev USING (person_id)
    WHERE h.person_id NOT IN (SELECT person_id FROM pr)""").df()
    con.unregister("_h0")
    return cohort.drop(columns=[c for c in ("event", "time") if c in cohort], errors="ignore").merge(d, on="person_id")


def fit_cox(df, covariates=(), weights=None, cluster=None, treatment="treatment", time="time", event="event"):
    """Cox model of `time`/`event` on `treatment` (+ optional covariate columns). `weights`: column name of
    case weights (e.g. IPTW); `cluster`: column for robust clustered SE (e.g. matched-pair id).
    Returns dict hr, ci_low, ci_high, p, n, events."""
    from lifelines import CoxPHFitter
    cols = [time, event, treatment] + list(covariates) + [c for c in (weights, cluster) if c]
    d = df[cols].dropna()
    cph = CoxPHFitter()
    robust = weights is not None or cluster is not None
    cph.fit(d, duration_col=time, event_col=event, weights_col=weights, cluster_col=cluster, robust=robust)
    s = cph.summary.loc[treatment]
    return {"hr": float(s["exp(coef)"]), "ci_low": float(s["exp(coef) lower 95%"]), "ci_high": float(s["exp(coef) upper 95%"]),
            "p": float(s["p"]), "n": int(len(d)), "events": int(d[event].sum())}
