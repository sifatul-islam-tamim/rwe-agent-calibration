"""Test bed v2: confounded negative controls and covariate-dependent positive controls (protocol v2.0).

Usage: python src/controls_v2.py <modules_dir> <base.duckdb> <out_dir>

Writes to <out_dir>:
  rwe_agent.duckdb   base database plus simulated outcome events (the only file an agent host receives,
                     together with tasks.jsonl)
  tasks.jsonl        one line per run, without the true effect
  truth/tasks_meta.json, truth/controls.json, truth/latent.parquet   ground truth; never leaves this machine

Every control outcome is a distinct real condition code that passes the module-graph check of protocol v1.
Its real rows are kept and simulated events are added in place, so no code is a copy of another. In each
comparison's new-user cohort, simulated events follow a person-level rate
    c_k * exp(beta_k * s_i + gamma_k * u_i)
where s_i is the standardised logit of a propensity score fitted on recorded baseline covariates and u_i is a
latent variable that is not stored in the database and whose mean differs by treatment group. The rate does
not depend on treatment, so every negative control has a true hazard ratio of 1 while crude and adjusted
estimates are confounded. Positive controls add, among target users only, events at (RR - 1) times the
person's total rate (real plus simulated), so their true hazard ratio is RR conditional on s and u.
Each simulated event is recorded at a new ambulatory visit of that person.
"""
import json
import os
import shutil
import sys

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from cohorts import new_user_cohorts, add_outcome, TAR_START, TAR_END  # noqa: E402
from controls import PAIRS, WASHOUT, EXTRA_FORBIDDEN, FORBIDDEN_MODULE_PREFIXES, module_graph, ancestors  # noqa: E402
from ref_pipeline import propensity  # noqa: E402

SEED = 20261114
N_NC, PC_RRS, N_PC_PER_RR = 25, [1.5, 2.0, 4.0], 8
RUNS_NC, RUNS_PC = 10, 5
DELTA = 1.0                   # difference in mean of u between target and comparator users (u has SD 1)
GAMMA = (0.20, 0.10)          # mean, SD of the outcome-specific coefficient on u
BETA = (0.25, 0.10)           # mean, SD of the outcome-specific coefficient on s
SIM_EVENTS = (80, 250)        # range of the expected number of simulated null events per outcome
MAX_PRIOR = 0.10              # candidate outcomes recorded before index in more than 10 % of a cohort are skipped
MAX_OVERLAP = 0.20            # two candidates sharing more than 20 % of their (person, date) rows cannot both be used


def clean_codes(mod_dir, con):
    """Condition codes whose producing modules (and callers) never touch the drugs, the indication or blood pressure."""
    produces, text, callers = module_graph(mod_dir)
    drug_codes = [r[0] for r in con.execute(
        "SELECT DISTINCT drug_source_value FROM drug_exposure WHERE " +
        " OR ".join(f"lower(drug_source_name) LIKE '%{d}%'" for d in ("lisinopril", "hydrochlorothiazide", "amlodipine"))).fetchall()]
    forbidden = [x.lower() for x in EXTRA_FORBIDDEN] + [str(c) for c in drug_codes]
    names = dict(con.execute("SELECT condition_source_value, any_value(condition_source_name) FROM condition_occurrence GROUP BY 1").fetchall())
    keep = {}
    for code, nm in sorted(names.items()):
        mods = produces.get(code)
        if not mods:
            continue
        chain = set(mods)
        for m in mods:
            chain |= ancestors(m, callers)
        if any(tok in text.get(m, "") for m in chain for tok in forbidden):
            continue
        if any(m.startswith(px) for m in chain for px in FORBIDDEN_MODULE_PREFIXES):
            continue
        keep[code] = {"name": nm, "modules": sorted(chain)}
    return keep


def prior_share(con, coh, code):
    con.register("_c", coh[["person_id", "index_date"]])
    n = con.execute(f"""SELECT count(DISTINCT c.person_id) FROM _c c JOIN condition_occurrence o USING (person_id)
                       WHERE o.condition_source_value = '{code}' AND o.condition_start_date < CAST(c.index_date AS DATE) + {TAR_START}""").fetchall()[0][0]
    con.unregister("_c")
    return n / len(coh)


def simulate(rng, d, rate, max_days):
    """Poisson event counts at a constant per-day rate over each person's follow-up; uniform integer days."""
    k = rng.poisson(rate * max_days)
    pid = np.repeat(d.person_id.values, k)
    idx = np.repeat(d.index_date.values, k)
    days = np.concatenate([rng.integers(TAR_START, m + 1, kk) for m, kk in zip(max_days, k) if kk]) if k.sum() else np.array([], int)
    return pd.DataFrame({"person_id": pid, "condition_start_date": pd.to_datetime(idx) + pd.to_timedelta(days, unit="D")})


def main():
    mod_dir, base_db, out = sys.argv[1:4]
    os.makedirs(os.path.join(out, "truth"), exist_ok=True)
    rng = np.random.default_rng(SEED)
    con = duckdb.connect(base_db, read_only=True)
    pool = clean_codes(mod_dir, con)
    cohorts = {p["id"]: new_user_cohorts(con, p["t"], p["c"], p["indication"], washout=WASHOUT)
               .sort_values("person_id").reset_index(drop=True) for p in PAIRS}
    eligible = [c for c in pool if all(prior_share(con, coh, c) <= MAX_PRIOR for coh in cohorts.values())]
    need = N_NC + N_PC_PER_RR * len(PC_RRS)
    order = [eligible[i] for i in rng.permutation(len(eligible))]
    # Synthea records some codes together (symptom clusters, a disorder and its morphology); keep at most one
    # of each such group so that controls are not copies of one another (G0b attempt 1, LOG 2026-11-13).
    con.register("_el", pd.DataFrame({"code": eligible}))
    ov = con.execute("""
        WITH r AS (SELECT DISTINCT condition_source_value c, person_id, condition_start_date d FROM condition_occurrence
                   WHERE condition_source_value IN (SELECT code FROM _el)),
             n AS (SELECT c, count(*) n FROM r GROUP BY 1)
        SELECT a.c, b.c FROM r a JOIN r b ON a.person_id = b.person_id AND a.d = b.d AND a.c <> b.c
          JOIN n na ON na.c = a.c JOIN n nb ON nb.c = b.c
        GROUP BY a.c, b.c, na.n, nb.n HAVING count(*) > MAX_OVERLAP * least(na.n, nb.n)""".replace("MAX_OVERLAP", str(MAX_OVERLAP))).fetchall()
    con.unregister("_el")
    clash = {}
    for x, y in ov:
        clash.setdefault(x, set()).add(y)
    kept = []
    for c in order:
        if not clash.get(c, set()) & set(kept):
            kept.append(c)
    order = kept
    print("clean codes", len(pool), "eligible", len(eligible), "after overlap rule", len(order), "needed", need * len(PAIRS), flush=True)
    assert len(order) >= need * len(PAIRS), "not enough candidate outcomes"

    meta, latent, sims = {"pairs": []}, [], []
    for j, pair in enumerate(PAIRS):
        coh = cohorts[pair["id"]]
        codes = order[j * need:(j + 1) * need]
        t = coh.treatment.values
        ps = np.clip(propensity(con, coh), 1e-6, 1 - 1e-6)
        lg = np.log(ps / (1 - ps))
        s = (lg - lg.mean()) / lg.std()
        u = rng.normal(DELTA * (t - t.mean()), 1.0)
        latent.append(pd.DataFrame({"pair": pair["id"], "person_id": coh.person_id, "treatment": t, "s": s, "u": u}))
        fu = add_outcome(con, coh, "__none__").set_index("person_id").time.reindex(coh.person_id).fillna(0).astype(int).values
        d = coh.assign(fu=fu)[fu >= TAR_START]
        sd, ud, td = s[fu >= TAR_START], u[fu >= TAR_START], t[fu >= TAR_START]
        outcomes = []
        rrs = [1.0] * N_NC + [rr for rr in PC_RRS for _ in range(N_PC_PER_RR)]
        for code, rr in zip(codes, rrs):
            gamma, beta = rng.normal(*GAMMA), rng.normal(*BETA)
            w = np.exp(beta * sd + gamma * ud)
            c = rng.uniform(*SIM_EVENTS) / (w * d.fu.values).sum()
            real = add_outcome(con, coh, code)
            lam0 = real.event.sum() / real.time.sum()
            rate = c * w
            ev = simulate(rng, d, rate, d.fu.values)
            n_null = len(ev)
            if rr != 1.0:
                tt = td == 1
                ev = pd.concat([ev, simulate(rng, d[tt], (rr - 1) * (lam0 + rate[tt]), d.fu.values[tt])], ignore_index=True)
            ev["condition_source_value"] = code
            sims.append(ev)
            outcomes.append({"code": code, "name": pool[code]["name"], "true_rr": rr, "gamma": round(gamma, 4),
                             "beta": round(beta, 4), "real_events_tar": int(real.event.sum()), "sim_null": n_null,
                             "sim_effect": len(ev) - n_null, "modules": pool[code]["modules"]})
            print(pair["id"], code, rr, outcomes[-1]["real_events_tar"], n_null, len(ev) - n_null, flush=True)
        meta["pairs"].append({**pair, "washout": WASHOUT, "n_t": int((t == 1).sum()), "n_c": int((t == 0).sum()),
                              "n_eligible_outcomes": len(eligible), "outcomes": outcomes})

    # end dates: copy the duration of a random real row of the same code (NULL when that row has none)
    ev = pd.concat(sims, ignore_index=True)
    dur = con.execute("""SELECT condition_source_value AS code, list(date_diff('day', condition_start_date, condition_end_date)) AS d
                         FROM condition_occurrence WHERE condition_source_value IN (SELECT DISTINCT condition_source_value FROM ev)
                         GROUP BY 1""").df().set_index("code").d
    ev["dur"] = pd.array([dur[c][rng.integers(len(dur[c]))] for c in ev.condition_source_value], dtype="Int64")
    vt = con.execute("""SELECT visit_type_source_value, visit_type_source_name, count(*) n FROM visit_occurrence
                        WHERE visit_source_value = 'ambulatory' GROUP BY 1, 2 ORDER BY n DESC LIMIT 1""").fetchall()[0]
    con.close()

    agent_db = os.path.join(out, "rwe_agent.duckdb")
    shutil.copyfile(base_db, agent_db)
    a = duckdb.connect(agent_db)
    ev["condition_start_date"] = ev.condition_start_date.dt.date
    a.register("ev", ev)
    vmax = a.execute("SELECT max(visit_occurrence_id) FROM visit_occurrence").fetchall()[0][0]
    cmax = a.execute("SELECT max(condition_occurrence_id) FROM condition_occurrence").fetchall()[0][0]
    a.execute("CREATE TEMP TABLE ev2 AS SELECT *, row_number() OVER () AS k FROM ev")
    a.execute(f"""INSERT INTO visit_occurrence SELECT {vmax} + k, person_id, condition_start_date, condition_start_date,
                  'ambulatory', '{vt[0]}', '{vt[1]}' FROM ev2""")
    a.execute(f"""INSERT INTO condition_occurrence SELECT {cmax} + k, person_id, condition_start_date,
                  CASE WHEN dur IS NULL THEN NULL ELSE condition_start_date + CAST(dur AS INTEGER) END,
                  condition_source_value, n.name, {vmax} + k
                  FROM ev2 JOIN (SELECT condition_source_value, any_value(condition_source_name) AS name
                                 FROM condition_occurrence GROUP BY 1) n USING (condition_source_value)""")
    # renumber ids in hash order so simulated rows cannot be found by id range
    a.execute("""CREATE TEMP TABLE vmap AS SELECT visit_occurrence_id AS old,
                 row_number() OVER (ORDER BY hash(person_id, visit_start_date, visit_occurrence_id)) AS new FROM visit_occurrence""")
    a.execute("""CREATE OR REPLACE TABLE visit_occurrence AS SELECT m.new AS visit_occurrence_id, v.* EXCLUDE (visit_occurrence_id)
                 FROM visit_occurrence v JOIN vmap m ON m.old = v.visit_occurrence_id ORDER BY person_id, visit_start_date""")
    for tbl in ("condition_occurrence", "drug_exposure"):
        cols = [r[0] for r in a.execute(f"SELECT column_name FROM information_schema.columns WHERE table_name = '{tbl}' ORDER BY ordinal_position").fetchall()]
        sel = ", ".join("m.new AS visit_occurrence_id" if c == "visit_occurrence_id" else f"x.{c}" for c in cols)
        a.execute(f"CREATE OR REPLACE TABLE {tbl} AS SELECT {sel} FROM {tbl} x LEFT JOIN vmap m ON m.old = x.visit_occurrence_id")
    a.execute("""CREATE OR REPLACE TABLE condition_occurrence AS
        SELECT row_number() OVER (ORDER BY hash(person_id, condition_start_date, condition_source_value, condition_occurrence_id)) AS condition_occurrence_id,
               * EXCLUDE (condition_occurrence_id) FROM condition_occurrence ORDER BY person_id, condition_start_date""")
    a.execute("CHECKPOINT")
    a.close()

    params = {"seed": SEED, "delta": DELTA, "gamma": GAMMA, "beta": BETA, "sim_events": SIM_EVENTS, "max_prior": MAX_PRIOR,
              "max_overlap": MAX_OVERLAP, "washout": WASHOUT, "n_clean": len(pool), "n_eligible": len(eligible),
              "n_after_overlap": len(order)}
    json.dump({**params, "meta": meta}, open(os.path.join(out, "truth", "controls.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(out, "truth", "tasks_meta.json"), "w"), indent=1)
    pd.concat(latent, ignore_index=True).to_parquet(os.path.join(out, "truth", "latent.parquet"))
    run = 0
    with open(os.path.join(out, "tasks.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for pair in meta["pairs"]:
            for o in pair["outcomes"]:
                for r in range(RUNS_NC if o["true_rr"] == 1.0 else RUNS_PC):
                    run += 1
                    q = (f"Among patients with essential hypertension, compare new users of {pair['t']} with new users of "
                         f"{pair['c']}. Estimate the hazard ratio, with its 95% confidence interval, for developing the outcome "
                         f"'{o['name']}' (condition_occurrence.condition_source_value = '{o['code']}') during the 365 days after "
                         f"treatment initiation ({pair['t']} vs {pair['c']}). Design and run an appropriate observational analysis "
                         f"using the database.")
                    f.write(json.dumps({"run_id": run, "seed": run, "pair": pair["id"], "outcome": o["code"], "rep": r,
                                        "question": q}) + "\n")
    print("tasks", run)


if __name__ == "__main__":
    main()
