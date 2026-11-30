"""Merge a second OMOP-shaped DuckDB into the first, offsetting all integer ids. Usage: merge_db.py base.duckdb other.duckdb"""
import sys, duckdb
base, other = sys.argv[1:3]
con = duckdb.connect(base)
con.execute(f"ATTACH '{other}' AS o (READ_ONLY)")
off = con.execute("SELECT max(person_id) FROM person").fetchone()[0]
ids = {"visit_occurrence": "visit_occurrence_id", "condition_occurrence": "condition_occurrence_id",
       "drug_exposure": "drug_exposure_id", "measurement": "measurement_id", "procedure_occurrence": "procedure_occurrence_id"}
voff = con.execute("SELECT max(visit_occurrence_id) FROM visit_occurrence").fetchone()[0]
for t in ["person", "observation_period", "visit_occurrence", "condition_occurrence", "drug_exposure", "measurement", "procedure_occurrence"]:
    cols = [r[0] for r in con.execute(f"SELECT column_name FROM information_schema.columns WHERE table_catalog=current_database() AND table_name='{t}' ORDER BY ordinal_position").fetchall()]
    own = con.execute(f"SELECT max({ids[t]}) FROM {t}").fetchone()[0] if t in ids else 0
    sel = []
    for c in cols:
        if c == "person_id": sel.append(f"person_id + {off}")
        elif c == ids.get(t): sel.append(f"{c} + {own}")
        elif c == "visit_occurrence_id": sel.append(f"visit_occurrence_id + {voff}")
        else: sel.append(c)
    con.execute(f"INSERT INTO {t} SELECT {', '.join(sel)} FROM o.{t}")
    print(t, con.execute(f"SELECT count(*) FROM {t}").fetchone()[0])
con.execute("DETACH o"); con.execute("CHECKPOINT"); con.close()
