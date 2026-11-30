# Running the agent jobs

The agent runs were executed as Kaggle notebook jobs on two NVIDIA T4 GPUs. Each job builds a Python 3.11 environment with vLLM 0.7.3, runs the agent on one task file and stops starting new runs after 5 hours, the session limit; long runs were continued in chunks.

| Path | Contents |
|---|---|
| `runs.csv` | The eight runs: job name, Kaggle mode identifier, model, helpers, runner version, concurrency, number of runs, dataset and results folder |
| `jobs/` | The job script of each run, with the runner and helpers left as placeholders |
| `runner_versions/` | The runner version each pilot and test-bed-1 run used (test bed 2 used `src/agent_runner.py`) |
| `make_job.sh` | Builds a job: fills the placeholders and writes `build/<mode>/run.py` and `kernel-metadata.json` |
| `orchestrate.py` | Submits jobs, waits for each 5-hour chunk, saves its output and resubmits until every run is done |
| `datasets/` | Metadata of the two datasets the jobs read (database and task files) |
| `kernel-metadata.json` | Template for the job metadata |

Building the jobs of all eight runs reproduces the job scripts that were executed, in code and in the embedded runner. Replace `YOUR_KAGGLE_USERNAME` in `kernel-metadata.json` and in `datasets/*/dataset-metadata.json` before submitting anything. All commands below run from the repository root unless stated otherwise.

## Test bed 1
1. Split the tasks (step 3 of the main README does this) and copy `data/testbed1/rwe_agent.duckdb` into `datasets/testbed1/`. Upload that folder as the private dataset `rwe-agent-data`.
2. Build and submit the two jobs:
   ```
   bash execution/make_job.sh testbed1_lisinopril
   bash execution/make_job.sh testbed1_amlodipine
   kaggle kernels push -p execution/build/full-lis
   kaggle kernels push -p execution/build/full-aml
   ```
3. To continue after a chunk, publish the job's `results.jsonl` and `transcripts.jsonl` as the dataset `rwe-agent-resume-<mode>`, add it to `dataset_sources` in the job's `kernel-metadata.json` and submit again; completed run_ids are skipped. `orchestrate.py` automates this (see test bed 2).
4. Download the output of each comparison's last chunk, for example
   ```
   kaggle kernels output YOUR_KAGGLE_USERNAME/rwe-agent-full-lis -p execution/runs/full-lis/chunk2
   ```
   and merge them, lisinopril first:
   ```
   cat execution/runs/full-lis/chunk2/out_full-lis/results.jsonl execution/runs/full-aml/chunk2/out_full-aml/results.jsonl > results/testbed1/results.jsonl
   cat execution/runs/full-lis/chunk2/out_full-lis/transcripts.jsonl execution/runs/full-aml/chunk2/out_full-aml/transcripts.jsonl > results/testbed1/transcripts.jsonl
   ```

## Test bed 2
`data/testbed2/truth/` must never be copied to the machine that runs the agent.

1. Split the tasks (step 3 of the main README) and copy `data/testbed2/rwe_agent.duckdb` into `datasets/testbed2/`. Upload that folder as the private dataset `rwe-agent-data-v2`.
2. Build the jobs, then run the orchestrator from `execution/`, with `KAGGLE_CONFIG_DIR` pointing to the folder that holds your `kaggle.json`:
   ```
   bash execution/make_job.sh testbed2_lisinopril
   bash execution/make_job.sh testbed2_amlodipine
   cd execution
   python orchestrate.py 2026-11-14T00:10 370 v2-lis v2-aml
   ```
   The first argument is the earliest submission time in UTC. The script submits each job and waits for each 5-hour chunk, saves the chunk's output under `execution/runs/<mode>/chunk<n>/`, publishes that output as a resume dataset and submits the next chunk, and stops when all 370 runs per comparison are done. Its state is in `execution/runs/state.json`.
3. Merge the last chunk of each comparison (chunk 2 in our runs):
   ```
   cat execution/runs/v2-lis/chunk2/out_v2-lis/results.jsonl execution/runs/v2-aml/chunk2/out_v2-aml/results.jsonl > results/testbed2/results.jsonl
   cat execution/runs/v2-lis/chunk2/out_v2-lis/transcripts.jsonl execution/runs/v2-aml/chunk2/out_v2-aml/transcripts.jsonl > results/testbed2/transcripts.jsonl
   ```
