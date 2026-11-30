"""Reference cohort definitions (active-comparator new-user design) on the OMOP-shaped DuckDB."""
import duckdb
import pandas as pd

WASHOUT_DAYS = 365
TAR_START, TAR_END = 1, 365


def new_user_cohorts(con, t_ingr, c_ingr, indication_code=None, washout=WASHOUT_DAYS, exclude_prior=()):
    """One row per eligible person: person_id, index_date, treatment (1=T, 0=C).

    New user = first-ever exposure to any product whose name contains the ingredient; requires
    `washout` days of prior observation, no prior/same-day exposure to the other ingredient, and
    (optionally) the indication condition on or before the index date.
    """
    ind = ""
    if indication_code:
        ind = f"""AND EXISTS (SELECT 1 FROM condition_occurrence co WHERE co.person_id = f.person_id
                   AND co.condition_source_value = '{indication_code}' AND co.condition_start_date <= f.index_date)"""
    excl = ""
    if exclude_prior:
        conds = " OR ".join(f"lower(de.drug_source_name) LIKE '%{x.lower()}%'" for x in exclude_prior)
        excl = f"""AND NOT EXISTS (SELECT 1 FROM drug_exposure de WHERE de.person_id = f.person_id
                    AND de.drug_exposure_start_date < f.index_date AND ({conds}))"""
    q = f"""
    WITH first_t AS (
      SELECT person_id, min(drug_exposure_start_date) AS index_date FROM drug_exposure
      WHERE lower(drug_source_name) LIKE '%{t_ingr.lower()}%' GROUP BY person_id),
    first_c AS (
      SELECT person_id, min(drug_exposure_start_date) AS index_date FROM drug_exposure
      WHERE lower(drug_source_name) LIKE '%{c_ingr.lower()}%' GROUP BY person_id),
    f AS (
      SELECT t.person_id, t.index_date, 1 AS treatment FROM first_t t
      LEFT JOIN first_c c USING (person_id) WHERE c.index_date IS NULL OR c.index_date > t.index_date
      UNION ALL
      SELECT c.person_id, c.index_date, 0 FROM first_c c
      LEFT JOIN first_t t USING (person_id) WHERE t.index_date IS NULL OR t.index_date > c.index_date)
    SELECT f.* FROM f JOIN observation_period op USING (person_id)
    WHERE f.index_date - op.observation_period_start_date >= {washout}
      AND f.index_date <= op.observation_period_end_date {ind} {excl}
    """
    return con.execute(q).df()


def add_outcome(con, cohort, outcome_code):
    """Add time (days) and event for first outcome in [index+TAR_START, index+TAR_END]; drop prior-outcome persons."""
    con.register("_coh0", cohort[["person_id", "index_date", "treatment"]])
    con.execute("CREATE OR REPLACE TEMP TABLE _coh AS SELECT person_id, CAST(index_date AS DATE) AS index_date, treatment FROM _coh0")
    q = f"""
    WITH o AS (SELECT person_id, condition_start_date AS d FROM condition_occurrence
               WHERE condition_source_value = '{outcome_code}'),
    prior AS (SELECT DISTINCT c.person_id FROM _coh c JOIN o USING (person_id) WHERE o.d < c.index_date + {TAR_START}),
    ev AS (SELECT c.person_id, min(o.d) AS ev_date FROM _coh c JOIN o USING (person_id)
           WHERE o.d BETWEEN c.index_date + {TAR_START} AND c.index_date + {TAR_END} GROUP BY c.person_id)
    SELECT c.person_id, c.index_date, c.treatment,
           least(c.index_date + {TAR_END}, op.observation_period_end_date) AS end_date, ev.ev_date
    FROM _coh c JOIN observation_period op USING (person_id) LEFT JOIN ev USING (person_id)
    WHERE c.person_id NOT IN (SELECT person_id FROM prior)
    """
    d = con.execute(q).df()
    con.unregister("_coh0")
    d["event"] = d["ev_date"].notna().astype(int)
    stop = d["ev_date"].where(d["event"] == 1, d["end_date"])
    d["time"] = (pd.to_datetime(stop) - pd.to_datetime(d["index_date"])).dt.days.clip(lower=TAR_START)
    return d[d["time"] >= TAR_START]
