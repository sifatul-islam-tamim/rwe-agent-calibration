"""Select negative controls (module-graph check + power), synthesize positive controls, emit tasks.

Usage: python src/controls.py <modules_dir> <base.duckdb> <agent.duckdb> <data_dir>
- reads base DB, writes agent DB = base + injected positive-control outcome rows
- writes <data_dir>/controls.json (frozen list + audit trail), tasks.jsonl and tasks_meta.json
"""
import glob
import json
import os
import shutil
import sys

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from cohorts import new_user_cohorts, add_outcome, TAR_START, TAR_END  # noqa: E402

SEED = 20261112
N_NC = 25
N_PC_BASE = 8
PC_RRS = [1.5, 2.0, 4.0]
RUNS_NC, RUNS_PC = 10, 5
MIN_EVENTS = 50
INDICATION = "59621000"  # Essential hypertension (disorder)

PAIRS = [
    {"id": "LIS_vs_HCTZ", "t": "lisinopril", "c": "hydrochlorothiazide", "indication": INDICATION},
    {"id": "AML_vs_HCTZ", "t": "amlodipine", "c": "hydrochlorothiazide", "indication": INDICATION},
]
WASHOUT = int(os.environ.get("WASHOUT", "365"))
# Modules excluded by rule (G0 attempt-1 review): med_rec is triggered by active medications; heart/* is
# downstream of Java-generated cardiovascular disease, which depends on blood pressure.
# Also excluded: every cardiovascular / renal / metabolic module (Synthea's Java cardiovascular model
# drives these from blood pressure and cholesterol, invisible to a JSON text scan).
FORBIDDEN_MODULE_PREFIXES = ["med_rec", "heart/", "stable_ischemic_heart_disease", "myocardial_infarction",
                             "stroke", "atrial_fibrillation", "congestive_heart_failure", "vhd_",
                             "chronic_kidney_disease", "kidney_transplant", "dialysis", "metabolic_syndrome",
                             "veteran_hyperlipidemia"]
EXTRA_FORBIDDEN = ["hypertension", "blood_pressure", "blood pressure", "systolic", "diastolic",
                   INDICATION, "lisinopril", "hydrochlorothiazide", "amlodipine", "losartan", "ace_arb"]


def module_graph(mod_dir):
    """code -> set(module files producing it); module -> raw text; callers map."""
    produces, text, callers = {}, {}, {}
    files = [f for f in glob.glob(os.path.join(mod_dir, "**", "*.json"), recursive=True) if "lookup" not in f]
    for f in files:
        rel = os.path.relpath(f, mod_dir).replace("\\", "/")[:-5]
        raw = open(f, encoding="utf-8").read()
        text[rel] = raw.lower()
        m = json.loads(raw)
        for s in m.get("states", {}).values():
            if s.get("type") in ("ConditionOnset", "Diagnosis"):
                for c in s.get("codes", []):
                    produces.setdefault(str(c["code"]), set()).add(rel)
            if s.get("type") == "CallSubmodule":
                callers.setdefault(s["submodule"], set()).add(rel)
    return produces, text, callers


def ancestors(mod, callers, seen=None):
    seen = seen or set()
    for p in callers.get(mod, ()):
        if p not in seen:
            seen.add(p)
            ancestors(p, callers, seen)
    return seen


def main():
    mod_dir, base_db, agent_db, data_dir = sys.argv[1:5]
    rng = np.random.default_rng(SEED)
    produces, text, callers = module_graph(mod_dir)
    con = duckdb.connect(base_db, read_only=True)
    names = dict(con.execute("SELECT condition_source_value, any_value(condition_source_name) FROM condition_occurrence GROUP BY 1").fetchall())

    meta, audit, injected = {"pairs": []}, {}, []
    pc_counter = 0
    for pair in PAIRS:
        drug_codes = [r[0] for r in con.execute(
            "SELECT DISTINCT drug_source_value FROM drug_exposure WHERE lower(drug_source_name) LIKE ? OR lower(drug_source_name) LIKE ?",
            [f"%{pair['t']}%", f"%{pair['c']}%"]).fetchall()]
        forbidden = [x.lower() for x in EXTRA_FORBIDDEN] + [str(c) for c in drug_codes]
        coh = new_user_cohorts(con, pair["t"], pair["c"], pair["indication"], washout=WASHOUT)
        n_t, n_c = int((coh.treatment == 1).sum()), int((coh.treatment == 0).sum())
        cands = []
        for code, nm in names.items():
            mods = produces.get(code)
            if not mods:
                audit[f"{pair['id']}:{code}"] = "excluded: not produced by any JSON module (Java-generated or unknown)"
                continue
            chain = set(mods)
            for m in mods:
                chain |= ancestors(m, callers)
            hit = [(m, tok) for m in chain for tok in forbidden if tok in text.get(m, "")]
            hit += [(m, "excluded-module") for m in chain if any(m.startswith(px) for px in FORBIDDEN_MODULE_PREFIXES)]
            if hit:
                audit[f"{pair['id']}:{code}"] = f"excluded: module {hit[0][0]} references '{hit[0][1]}'"
                continue
            d = add_outcome(con, coh, code)
            ev = int(d.event.sum())
            if ev < MIN_EVENTS:
                audit[f"{pair['id']}:{code}"] = f"excluded: {ev} events < {MIN_EVENTS}"
                continue
            cands.append({"code": code, "name": nm, "events": ev, "modules": sorted(chain)})
        sel = [cands[i] for i in rng.permutation(len(cands))[:N_NC]]
        print(pair["id"], "new users T/C", n_t, n_c, "qualifying NCs", len(cands), "selected", len(sel), flush=True)
        outcomes = [{"code": o["code"], "name": o["name"], "true_rr": 1.0, "events_ref": o["events"],
                     "modules": o["modules"]} for o in sel]
        # positive controls: inject into T new users during TAR
        base_for_pc = sorted(sel, key=lambda o: -o["events"])[:N_PC_BASE]
        tcoh = coh[coh.treatment == 1]
        for o in base_for_pc:
            d = add_outcome(con, tcoh, o["code"])
            lam = d.event.sum() / d.time.sum()
            orig = con.execute("SELECT person_id, condition_start_date FROM condition_occurrence WHERE condition_source_value = ?",
                               [o["code"]]).df()
            for rr in PC_RRS:
                pc_counter += 1
                new_code = f"99{pc_counter:06d}"
                k = rng.poisson((rr - 1) * lam * d.time.values)
                rows = []
                for pid, idx_date, t, kk in zip(d.person_id, d.index_date, d.time.values, k):
                    for _ in range(kk):
                        rows.append((pid, pd.Timestamp(idx_date) + pd.Timedelta(days=int(rng.integers(TAR_START, max(t, TAR_START) + 1)))))
                inj = pd.DataFrame(rows, columns=["person_id", "condition_start_date"])
                allrows = pd.concat([orig, inj], ignore_index=True)
                allrows["condition_source_value"] = new_code
                allrows["condition_source_name"] = o["name"]
                injected.append(allrows)
                outcomes.append({"code": new_code, "name": o["name"], "true_rr": rr, "base_code": o["code"],
                                 "n_injected": len(inj)})
        meta["pairs"].append({**pair, "washout": WASHOUT, "n_t": n_t, "n_c": n_c, "n_qualifying_nc": len(cands), "outcomes": outcomes})
    con.close()

    # agent DB = base + injected rows
    shutil.copyfile(base_db, agent_db)
    acon = duckdb.connect(agent_db)
    inj = pd.concat(injected, ignore_index=True)
    inj["condition_start_date"] = pd.to_datetime(inj["condition_start_date"]).dt.date
    acon.register("inj", inj)
    acon.execute("""INSERT INTO condition_occurrence
        SELECT (SELECT max(condition_occurrence_id) FROM condition_occurrence) + row_number() OVER (),
               person_id, condition_start_date, NULL, condition_source_value, condition_source_name, NULL FROM inj""")
    # shuffle physical order so injected rows are not trivially identifiable by id ranges
    acon.execute("""CREATE OR REPLACE TABLE condition_occurrence AS
        SELECT row_number() OVER (ORDER BY hash(person_id, condition_start_date, condition_source_value)) AS condition_occurrence_id,
               * EXCLUDE (condition_occurrence_id) FROM condition_occurrence""")
    acon.execute("CHECKPOINT"); acon.close()

    json.dump({"seed": SEED, "washout": WASHOUT, "meta": meta, "audit": audit}, open(os.path.join(data_dir, "controls.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(data_dir, "tasks_meta.json"), "w"), indent=1)
    run = 0
    with open(os.path.join(data_dir, "tasks.jsonl"), "w") as f:
        for pair in meta["pairs"]:
            for o in pair["outcomes"]:
                n = RUNS_NC if o["true_rr"] == 1.0 else RUNS_PC
                for r in range(n):
                    run += 1
                    q = (f"Among patients with essential hypertension, compare new users of {pair['t']} with new users of "
                         f"{pair['c']}. Estimate the hazard ratio, with its 95% confidence interval, for developing the outcome "
                         f"'{o['name']}' (condition_occurrence.condition_source_value = '{o['code']}') during the 365 days after "
                         f"treatment initiation ({pair['t']} vs {pair['c']}). Design and run an appropriate observational analysis "
                         f"using the database.")
                    f.write(json.dumps({"run_id": run, "seed": run, "pair": pair["id"], "outcome": o["code"],
                                        "true_rr": o["true_rr"], "rep": r, "question": q}) + "\n")
    print("tasks", run)


if __name__ == "__main__":
    main()
