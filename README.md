# Negative-control calibration of estimates from autonomous real-world-evidence agents

Code, protocol, agent transcripts and results of a study on negative-control calibration of an autonomous code agent. A manuscript is in preparation.

An open-weight code agent (Qwen2.5-Coder-14B-Instruct, 4-bit AWQ) answers comparative-effectiveness questions on a Synthea-derived OMOP-style database: lisinopril versus hydrochlorothiazide and amlodipine versus hydrochlorothiazide among new users with hypertension. Its hazard-ratio estimates for negative and positive controls are scored before and after empirical calibration, and compared with a fixed propensity-score-matched reference pipeline, in two synthetic test beds:
- **Test bed 1** uses real outcomes with no causal path from treatment as negative controls, and injected positive controls.
- **Test bed 2** simulates control events that depend on recorded covariates and on an unrecorded confounder, and keeps the true effects off the machine that runs the agent.

All agent results are descriptive: the pre-specified feasibility gates G1 and G3 failed, and the validity gate of test bed 2 (G0b) failed twice. Each gate decision is recorded in [`docs/LOG.md`](docs/LOG.md).

## Layout
| Path | Contents |
|---|---|
| `paper/figures/` | Figures: `fig0_overview.png` (study design), `testbed2/` (main) and `testbed1/` (supplementary) |
| `docs/PROTOCOL.md` | Study protocol fixed before any agent run (gates G0–G3, hypotheses H1–H3), with amendment 2.0 for test bed 2 (gate G0b, hypothesis H4) |
| `docs/LOG.md` | Dated log of runs and every deviation from the protocol |
| `src/` | Database build, control selection and simulation, test-bed validation, reference pipeline, agent harness, calibration, analysis, robustness and stress-test scripts, figures |
| `execution/` | How the agent runs were executed on a cloud GPU host (2 × T4), with the commands in `execution/README.md`: `runs.csv` lists the eight runs; `jobs/` holds the job script of each run; `runner_versions/` holds the agent-runner version each earlier run used (test bed 2 used `src/agent_runner.py`); `make_job.sh` builds a job; `orchestrate.py` runs long jobs in 5-hour chunks; `datasets/` holds the dataset metadata |
| `data/testbed1/` | Controls and task files of test bed 1 (the pilots used its `tasks_pilot.jsonl`) |
| `data/testbed2/` | Task file of test bed 2 and its truth (`truth/`: true effects, per-outcome coefficients and the latent confounder) |
| `data/testbed2_attempt1/` | The first build of test bed 2, which failed gate G0b |
| `results/` | Reference estimates, agent results and full transcripts, and analysis outputs (see below) |
| `tools/synthea_res/` | Synthea module files used for the module-graph check (Apache 2.0; Synthea licence in `tools/synthea_res/LICENSE`) |

Folder names were made descriptive on 2026-11-24. The protocol and the log entries written before that date use the earlier names; the mapping is in `docs/LOG.md`.

### Results
- `results/testbed1/`: the merged 700-run output of test bed 1, the reference estimates (`reference.csv`; `reference_before_matching_fix.csv` is the output before the matching correction logged on 2026-11-13) and the analysis (`metrics.json`, `runs_calibrated.csv`, `describe.json`).
- `results/testbed2/`: the merged 740-run output of test bed 2, the reference estimates, the gate-G0b and Monte Carlo checks, the analysis (`metrics.json`, `runs_calibrated.csv`, `describe.json`, `robustness.json`) and the exploratory stress test (`stress/`).
- `results/testbed2_attempt1/`: outputs of the failed first G0b attempt.
- `results/pilot_7b/`, `results/pilot_7b_helpers/` and `results/pilot_14b_helpers/`: the pilots. The 14B pilot without helpers did not finish and left no output.
- `results/gate_g2/`: the calibration cross-check against the R package.

`results.jsonl` holds one line per run (HR, interval, stated method, status, turns). `transcripts.jsonl` holds the full conversation of each run, including every code block the agent wrote and every execution output it saw.

## Files not in this repository
The DuckDB databases are too large for GitHub:

| File | Size | SHA-256 |
|---|---|---|
| `data/rwe_base.duckdb` | 650 MB | built in step 2 below |
| `data/testbed1/rwe_agent.duckdb` | 703 MB | `f6515c4b51176379e6aea6ade44af1a5b5d4961209422b45192f650f4b02876b` |
| `data/testbed2/rwe_agent.duckdb` | 834 MB | `b38a5186af955f1c27533ee3f74a199ee197b859cfa303af8ec8e6980f7c9414` |

They are available from the author and can be rebuilt with the commands below. Rebuilding reproduces the persons, but not necessarily which records receive injected or simulated events, because some selection steps read rows without a fixed order. The published hashes identify the databases the results were computed on.

The Synthea jar (`tools/synthea-with-dependencies.jar`, release `master-branch-latest` of 2026-10-21, 188 MB) is also not included. Its checksum is in `docs/LOG.md`. Use that exact build, because the upstream `master-branch-latest` tag moves.

## What can be re-run from this repository alone
These commands need only the files here:
```
python src/analyze.py results/testbed1/results.jsonl results/testbed1/reference.csv data/testbed1/tasks_meta.json results/testbed1 results/testbed1/transcripts.jsonl
python src/describe_runs.py results/testbed1 results/testbed1/transcripts.jsonl > results/testbed1/describe.json
python src/figures.py results/testbed1 results/testbed1/reference.csv paper/figures/testbed1

python src/analyze.py results/testbed2/results.jsonl results/testbed2/reference.csv data/testbed2/truth/tasks_meta.json results/testbed2 results/testbed2/transcripts.jsonl
python src/describe_runs.py results/testbed2 results/testbed2/transcripts.jsonl > results/testbed2/describe.json
python src/robustness.py results/testbed2
python src/audit_access.py results/testbed2/transcripts.jsonl
python src/figures.py results/testbed2 results/testbed2/reference.csv paper/figures/testbed2
python src/fig_overview.py paper/figures
```
Together they regenerate, from the stored agent outputs, the analysis outputs and the figures; the last command draws the study-design diagram.

Re-running the following needs the databases:
- the test-bed construction;
- the reference pipeline;
- gate G0b and the Monte Carlo check;
- the stress test.

## Environment
- **Local.** Python 3.12 with `pip install -r requirements.txt`. R 4.6.0 with EmpiricalCalibration 3.1.4 is used for the cross-check only. Java 17+ is needed for Synthea.
- **Agent runs (cloud GPU host, 2 × T4).** Python 3.11, vLLM 0.7.3, transformers 4.48.3, duckdb 2.0.0, lifelines 0.30.0, statsmodels 0.14.4, scikit-learn 1.5.2, pandas 2.2.3, numpy < 2.1, scipy 1.14.1. Each job script in `execution/jobs/` installs all of these. The model revision was not pinned: the jobs downloaded `Qwen/Qwen2.5-Coder-14B-Instruct-AWQ` from Hugging Face on the run dates.

All commands run from the repository root unless stated otherwise.

## Agent runs
`execution/runs.csv` lists each run: model, whether the helper functions were used, the runner version, concurrency, number of runs and where its results are. Each job is rebuilt from `execution/jobs/` and `execution/runner_versions/` with `execution/make_job.sh`, and the rebuilt job scripts match the executed ones in code and embedded runner. `execution/README.md` explains how to build, submit and resume the jobs and how the chunk outputs were merged.

## Reproducing test bed 1
1. **Synthetic data.** From `data/`, run `bash ../src/run_synthea.sh`. It generates two batches of 30,000 living persons (seeds 20261112 and 20261113, reference date 20261112, CSV only, 15 years of history).
2. **Database.** `merge_db.py` writes into its first argument, so build the base under its final name and merge the second batch into it once.
   ```
   python src/build_db.py data/synthea_out/csv data/rwe_base.duckdb
   python src/build_db.py data/synthea_out2/csv data/rwe_2.duckdb
   python src/merge_db.py data/rwe_base.duckdb data/rwe_2.duckdb
   ```
3. **Controls and tasks.** This writes `data/testbed1/controls.json`, `tasks_meta.json`, `tasks.jsonl` and the agent database `data/testbed1/rwe_agent.duckdb` (base plus positive-control rows), then splits the tasks for the GPU host.
   ```
   python src/controls.py tools/synthea_res/modules data/rwe_base.duckdb data/testbed1/rwe_agent.duckdb data/testbed1
   python src/split_tasks.py data/testbed1/tasks.jsonl execution/datasets/testbed1
   ```
4. **Reference analysis.**
   ```
   python src/ref_pipeline.py data/testbed1/rwe_agent.duckdb data/testbed1/tasks_meta.json results/testbed1/reference.csv
   ```
5. **Calibration cross-check (gate G2).**
   ```
   mkdir -p results/gate_g2
   Rscript src/g2_check.R results/gate_g2
   python src/g2_compare.py
   ```
6. **Agent runs.** Copy `data/testbed1/rwe_agent.duckdb` into `execution/datasets/testbed1/`, then build, submit and merge the jobs `testbed1_lisinopril` and `testbed1_amlodipine` as described in `execution/README.md`. The merged output is `results/testbed1/results.jsonl` and `transcripts.jsonl`.
7. **Analysis and figures.** See "What can be re-run from this repository alone".

## Reproducing test bed 2
`data/testbed2/truth/` must never be copied to the machine that runs the agent.

1. **Controls, database and tasks.** This writes `data/testbed2/`: the database, `tasks.jsonl` (without true effects) and `truth/`.
   ```
   python src/controls_v2.py tools/synthea_res/modules data/rwe_base.duckdb data/testbed2
   ```
2. **Reference analysis and gate G0b.**
   ```
   python src/ref_pipeline.py data/testbed2/rwe_agent.duckdb data/testbed2/truth/tasks_meta.json results/testbed2/reference.csv
   python src/validate_testbed.py data/testbed2 results/testbed2/reference.csv results/testbed2
   python src/testbed_mc.py data/rwe_base.duckdb data/testbed2 results/testbed2/testbed_mc.csv 20
   ```
3. **Agent runs.** Split the tasks. No pilot file is written, because the tasks carry no true effects.
   ```
   python src/split_tasks.py data/testbed2/tasks.jsonl execution/datasets/testbed2
   ```
   Copy `data/testbed2/rwe_agent.duckdb` into `execution/datasets/testbed2/`, then build, submit and merge the jobs `testbed2_lisinopril` and `testbed2_amlodipine` as described in `execution/README.md`. The merged output is `results/testbed2/results.jsonl` and `transcripts.jsonl`.
4. **Analysis.** See "What can be re-run from this repository alone". Then run the exploratory stress test, which uses four worker processes and takes a few hours on a laptop:
   ```
   python src/stress_calibration.py data/rwe_base.duckdb data/testbed2 results/testbed2/stress 20
   ```

## Licence and citation
The code and documentation are released under the MIT licence (`LICENSE`). The Synthea module files in `tools/synthea_res/` are copyright The MITRE Corporation and are redistributed under the Apache License 2.0 (`tools/synthea_res/LICENSE` and `NOTICE`). To cite this work, see `CITATION.cff`.
