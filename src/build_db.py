"""Build an OMOP-CDM-shaped DuckDB database from Synthea CSV output.

Usage: python src/build_db.py data/synthea_out/csv data/rwe_base.duckdb

Codes are source codes (SNOMED CT conditions, RxNorm drugs, LOINC measurements); no Athena
vocabulary is used. Person and visit identifiers are re-keyed to integers.
"""
import sys
import duckdb

src, dst = sys.argv[1], sys.argv[2]
con = duckdb.connect(dst)
con.execute("SET preserve_insertion_order=false")
csv = lambda name: f"read_csv('{src}/{name}.csv', header=true, all_varchar=true)"

con.execute(f"""
CREATE OR REPLACE TABLE _pid AS
SELECT Id AS uuid, row_number() OVER (ORDER BY Id) AS person_id FROM {csv('patients')};

CREATE OR REPLACE TABLE person AS
SELECT k.person_id,
       CASE p.GENDER WHEN 'M' THEN 'MALE' WHEN 'F' THEN 'FEMALE' END AS gender_source_value,
       CAST(p.BIRTHDATE AS DATE) AS birth_date,
       year(CAST(p.BIRTHDATE AS DATE)) AS year_of_birth,
       p.RACE AS race_source_value,
       p.ETHNICITY AS ethnicity_source_value,
       CAST(p.DEATHDATE AS DATE) AS death_date
FROM {csv('patients')} p JOIN _pid k ON k.uuid = p.Id;

CREATE OR REPLACE TABLE _enc AS
SELECT Id AS uuid, row_number() OVER (ORDER BY Id) AS visit_occurrence_id FROM {csv('encounters')};

CREATE OR REPLACE TABLE visit_occurrence AS
SELECT v.visit_occurrence_id, k.person_id,
       CAST(substr(e.START,1,10) AS DATE) AS visit_start_date,
       CAST(substr(e.STOP,1,10) AS DATE) AS visit_end_date,
       e.ENCOUNTERCLASS AS visit_source_value,
       e.CODE AS visit_type_source_value,
       e.DESCRIPTION AS visit_type_source_name
FROM {csv('encounters')} e JOIN _pid k ON k.uuid = e.PATIENT JOIN _enc v ON v.uuid = e.Id;

CREATE OR REPLACE TABLE condition_occurrence AS
SELECT row_number() OVER () AS condition_occurrence_id, k.person_id,
       CAST(c.START AS DATE) AS condition_start_date,
       CAST(c.STOP AS DATE) AS condition_end_date,
       c.CODE AS condition_source_value,
       c.DESCRIPTION AS condition_source_name,
       v.visit_occurrence_id
FROM {csv('conditions')} c JOIN _pid k ON k.uuid = c.PATIENT LEFT JOIN _enc v ON v.uuid = c.ENCOUNTER;

CREATE OR REPLACE TABLE drug_exposure AS
SELECT row_number() OVER () AS drug_exposure_id, k.person_id,
       CAST(substr(m.START,1,10) AS DATE) AS drug_exposure_start_date,
       CAST(substr(m.STOP,1,10) AS DATE) AS drug_exposure_end_date,
       m.CODE AS drug_source_value,
       m.DESCRIPTION AS drug_source_name,
       TRY_CAST(m.DISPENSES AS INTEGER) AS quantity_dispenses,
       m.REASONCODE AS indication_source_value,
       m.REASONDESCRIPTION AS indication_source_name,
       v.visit_occurrence_id
FROM {csv('medications')} m JOIN _pid k ON k.uuid = m.PATIENT LEFT JOIN _enc v ON v.uuid = m.ENCOUNTER;

CREATE OR REPLACE TABLE procedure_occurrence AS
SELECT row_number() OVER () AS procedure_occurrence_id, k.person_id,
       CAST(substr(pr.START,1,10) AS DATE) AS procedure_date,
       pr.CODE AS procedure_source_value, pr.DESCRIPTION AS procedure_source_name
FROM {csv('procedures')} pr JOIN _pid k ON k.uuid = pr.PATIENT;
""")

# Numeric measurements only, restricted to the 40 most frequent LOINC codes (vitals and common labs).
con.execute(f"""
CREATE OR REPLACE TABLE _obs AS
SELECT PATIENT, DATE, CODE, DESCRIPTION, VALUE, UNITS FROM {csv('observations')} WHERE TYPE = 'numeric';
CREATE OR REPLACE TABLE _topcodes AS
SELECT CODE FROM _obs GROUP BY CODE ORDER BY count(*) DESC LIMIT 40;
CREATE OR REPLACE TABLE measurement AS
SELECT row_number() OVER () AS measurement_id, k.person_id,
       CAST(substr(o.DATE,1,10) AS DATE) AS measurement_date,
       o.CODE AS measurement_source_value, o.DESCRIPTION AS measurement_source_name,
       TRY_CAST(o.VALUE AS DOUBLE) AS value_as_number, o.UNITS AS unit_source_value
FROM _obs o JOIN _pid k ON k.uuid = o.PATIENT WHERE o.CODE IN (SELECT CODE FROM _topcodes);
DROP TABLE _obs; DROP TABLE _topcodes;
""")

# Observation period: first to last recorded encounter (or death).
con.execute("""
CREATE OR REPLACE TABLE observation_period AS
SELECT v.person_id,
       min(v.visit_start_date) AS observation_period_start_date,
       least(max(coalesce(v.visit_end_date, v.visit_start_date)),
             coalesce(any_value(p.death_date), DATE '9999-12-31')) AS observation_period_end_date
FROM visit_occurrence v JOIN person p USING (person_id) GROUP BY v.person_id;
DROP TABLE _pid; DROP TABLE _enc;
""")
for t in ["person", "observation_period", "visit_occurrence", "condition_occurrence",
          "drug_exposure", "measurement", "procedure_occurrence"]:
    print(t, con.execute(f"SELECT count(*) FROM {t}").fetchone()[0])
con.execute("CHECKPOINT")
con.close()
