# Run log (dated entries, oldest first)

## 2026-11-12 Setup
- Protocol v1.0 frozen (docs/PROTOCOL.md). One edit before any data or agent run: the reference pipeline is Python (scikit-learn + lifelines), not R, because CohortMethod needs a database stack not available here.
- Environment:
  - Python 3.12 venv in `.venv`: duckdb 2.0.0, lifelines 0.30.3, statsmodels 0.15.0, scikit-learn 1.9.1.
  - R 4.6.0 with EmpiricalCalibration 3.1.4 from CRAN.
- Synthea: `master-branch-latest` jar (GitHub release dated 2026-10-21), sha256 `20098ec70c24c715ea874b19140983634711cc4986196105b5b0a9ca72a4b644`.
  - Run: 30,000 patients, Massachusetts.
  - Seeds: `-s 20261112 -cs 20261112 -r 20261112`.
  - Export: CSV only (patients, encounters, conditions, medications, observations, allergies, procedures), 15 years of history.
- Compute for agent runs: Kaggle notebooks (2 × NVIDIA T4).

## 2026-11-12 Gate G2 (Python calibration vs R EmpiricalCalibration): PASS
- Test data: the R package's `sccs` example (negative controls), plus `simulateControls` (150 controls, true RR 1/2/4).
- Largest absolute differences from R:

| Quantity | Max abs diff |
|---|---|
| Null mean | 4.2e-5 |
| Null sd | 1.4e-5 |
| Calibrated p | 1.1e-4 |
| Error-model parameters | 2.0e-6 |
| Calibrated CI bounds | 3.5e-5 |

- All are below 1e-3, so the gate passes. Final numbers use `src/calibration.py`.
- Source: `src/g2_check.R`, `src/g2_compare.py`; outputs in `results/g2/`.

## 2026-11-12 Gate G0, attempt 1: FAIL
- Data: 30k-patient batch → `data/rwe_base.duckdb` (34,417 persons incl. deceased; 2.1M drug exposures).
- Pairs: LIS_vs_HCTZ (new users 2,748 / 1,728) and AML_vs_HCTZ (2,032 / 2,468), both with ≥500 per arm.
- Qualifying negative controls: 14 per pair, below the required 15.
- Manual review found 2 of the 14 invalid as nulls, so the rule was **tightened** (made stricter only, never looser):
  - "Medication review due" (`med_rec` module) is triggered by active medications, so exposure affects it.
  - "Abnormal findings diagnostic imaging heart" (`heart/cabg` modules) sits downstream of cardiovascular disease, which Synthea's Java model drives from blood pressure.
  - A further review dropped "Ischemic heart disease" (`stable_ischemic_heart_disease` module) for the same reason.
  - Rule added: exclude all cardiovascular, renal and metabolic modules (`FORBIDDEN_MODULE_PREFIXES` in `src/controls.py`).
- Fallback (a), washout relaxed to 180 d: no effect. Cohort sizes were identical, because nearly everyone has more than 365 d of history.
- Under the tightened rule, 12 controls qualify per pair. Projection: about 22 per pair at twice the population, i.e. the outcomes now at ≥25 events.
- Fallback (b), the second and last attempt: a second 30k batch (`-s 20261113 -cs 20261113`) merged into the base DB. Washout returned to 365 d as in the protocol.

## 2026-11-12 Gate G0, attempt 2: PASS
- Merged DB: 69,001 persons (two 30k batches). `data/rwe_agent.duckdb` = base + positive-control rows.
  - DB sha256: `f6515c4b…876b`
  - `controls.json` sha256: `c85ca595…90b8`
  - `tasks.jsonl` sha256: `9d7bb17a…dcdc4`
- Both pairs pass G0:

| Pair | New users T / C | Qualifying NCs |
|---|---|---|
| LIS_vs_HCTZ | 5,563 / 3,557 | 23 (all used) |
| AML_vs_HCTZ | 4,124 / 5,046 | 23 (all used) |

- Positive controls: 8 base outcomes × RR {1.5, 2, 4} × 2 pairs = 48. Injected into T new users over days 1–365.
- Tasks: 460 negative-control runs (10 reps) + 240 positive-control runs (5 reps) = 700. Pilot: 50 runs, all LIS_vs_HCTZ, first 10 NCs × reps 0–4, run_ids offset by 100000.
- The negative controls come from these modules: dental, sinusitis, sore throat, bronchitis, injuries, pregnancy, UTI, colorectal polyp, chronic pain/opioid.

## 2026-11-12 Reference pipeline: design correction
- First run: AML_vs_HCTZ matched only 122 of 9,170 people. Amlodipine is mostly second-line in Synthea, so prior lisinopril almost determines who gets it.
- Fix: the reference design is now first-line new users. Any antihypertensive before index excludes the person (`FIRST_LINE_EXCLUDE`). This changes the reference analyst only; agent prompts are unchanged.
- Result:

| Pair | Matched / cohort | NC CIs excluding 1 | Median NC HR | Median HR at true RR 1.5 / 2 / 4 |
|---|---|---|---|---|
| LIS_vs_HCTZ (confounded by proteinuria / BP severity) | 2,050 / 8,289 | 4 / 23 | 0.92 | 1.38 / 1.71 / 3.67 |
| AML_vs_HCTZ (near-random 60/40 split) | 2,510 / 7,732 | 1 / 23 | 0.96 | 1.53 / 1.92 / 4.13 |

- Kaggle dataset `rwe-agent-data` uploaded (private). Pilot kernel `rwe-agent-pilot` pushed on a T4.

## 2026-11-12 Pilot harness: infrastructure fixes (no agent result used)
Kernel versions 1–6 failed for infrastructure reasons. No agent output from them is used.
- Kaggle's image now runs Python 3.13. Fix: a Python 3.11 venv built with uv, holding vLLM 0.7.3, duckdb 2.0.0 (matching the DB file format) and transformers 4.48.3.
- Triton needed setuptools: added.
- Out of GPU memory at max_model_len 16k on one T4. Fix: tensor parallel 2 across both T4s, chunked prefill with 4,096 batched tokens, custom all-reduce disabled (it fails on T4).
- Worker robustness:
  - one agent's code killed its worker process (BrokenPipe); the sandbox now catches BaseException and restarts dead workers;
  - each run has its own working directory, because some agents ignored `con` and created new empty .duckdb files.
- Observed in v6, before it crashed: about 100 s per round with 25 concurrent agents. One complete answer (Kaplan-Meier, HR 0.95, CI 0.88–1.03).
- Kernel v7 is the real pilot. Same frozen tasks, prompts, model and sampling.

## 2026-11-12 Gate G1 pilot (free-form agent, kernel v7): literal PASS, substantive FAIL → fallback F1
- 50 runs (LIS_vs_HCTZ, 10 NCs × 5).
  - Status: 38 answered, 12 no_answer.
  - Turns: 46 of 50 runs hit the turn limit.
  - Complete under the frozen rule (0 < lo ≤ hr ≤ hi < ∞): **34/50 = 68 %**, above the 60 % threshold.
- **Grounding check** (not in the protocol; added after reading the transcripts). An answer is grounded if hr, ci_low and ci_high each appear (±0.006) among the numbers in the agent's own execution outputs.
  - **0 of 34** complete answers were grounded.
  - The transcripts show the agent stuck in SQL binder errors. At the turn limit it returned invented numbers, such as "1.0 [1.0, 1.0]", "0.95 [0.90, 1.00]" and "1.23 [1.05, 1.42]", each repeated across different outcomes.
- **Decision (deviation, documented here before any further agent run).**
  - A fabricated estimate is not a completed analysis, so the completion rule is amended: **complete = valid numbers AND grounded**. All arms are reported under both the frozen and the amended definition.
  - Under the amended rule G1 = 0/50, which fails. Fallback **F1** was applied as pre-specified: tool-assisted arm, same tasks, model, prompt and sampling.
  - Helpers added (`src/helpers_f1.py`):
    - `get_new_users`;
    - `get_outcomes`;
    - `fit_cox`, with weights and clustered SE.
  - The helpers reproduce the reference cohorts exactly: same N (8,859), events (80) and person-time (3,161,589 d) for outcome 125605004. Confounding adjustment is left to the agent.
- The free-form pilot is kept as a reported result: *unaided 7B agent: 68 % nominal completion, 0 % grounded*.

## 2026-11-12 Gate G1, fallback F1 (tool-assisted agent): FAIL
- 50 runs; same tasks, model and sampling as v7, with the helper API added. Status: 32 answered, 18 no_answer.
- Completion:
  - nominal 30/50 (60 %);
  - **grounded 5/50 (10 %)**, below the 60 % threshold, so F1 fails.
- The 5 grounded answers are all unadjusted Cox models.
- Failure modes, from execution outputs:
  - the agent invents covariate columns that its data frame does not contain (KeyError, 103 outputs);
  - it uses undefined names (`person`, `sm`, `condition_occurrence`);
  - it calls the helpers with the wrong signature;
  - it runs into old-API scikit-learn errors.
- 7B model at the turn limit: 46/50 runs.
- **Harness bug found here:** a bare trailing expression, such as `con.sql(...).df()`, printed nothing ("[no output]"), because there was no notebook-style echo. Fixed for all future runs (`ast` echo in WORKER_SRC). Both pilots ran without the echo; this is disclosed as a limitation of the two pilots.
- Under the protocol, F1 < 60 % means "report the feasibility failure as the result". The protocol also lists an optional second model (A2). Decision: run A2 (Qwen2.5-Coder-14B-Instruct-AWQ) with the REPL echo fixed, piloting the free-form and tool-assisted arms in parallel on the same 50 tasks under the amended completion rule.

## 2026-11-12 Gate G1, second model A2 (Qwen2.5-Coder-14B-Instruct-AWQ, REPL echo fixed)
- **Tool-assisted arm.** 50 runs: 46 answered, 4 no_answer; mean 8.7 turns.
  - Completion: nominal 28/50 (56 %), **grounded 24/50 (48 %)**.
  - The grounded answers are real Cox analyses printed by the agent's own code, mostly adjusted for age, sex and race; HRs 0.97–1.22.
  - 48 % is below the 60 % G1 threshold.
- **Free-form arm.** It had not finished its 50 runs after 8 hours on 2×T4; the tool-assisted arm finished the same 50 within the same session window. The run was stopped and gave no usable output. At that rate 700 runs would need far more than the weekly GPU allowance, so the free-form 14B arm is infeasible here; this is reported as a result.
- **Decision.** G1 fails under the amended rule for every arm tried. The protocol's terminal outcome is a feasibility report. The tool-assisted 14B arm is the best available agent and completes roughly half its analyses, so the full 700-run job is run with it as a **descriptive extension**, not as a confirmatory test of H1–H3.
  - G3 (≥15 negative controls with ≥5 complete runs) is checked on the result. If it fails, calibration is reported with that caveat.
  - Results are reported under both completion definitions.
- Full job: two kernels split by comparison (350 runs each), run order shuffled with seed 20261113, concurrency 16, 5-hour chunks resumed from saved results.

## 2026-11-13 Full run (14B, tool-assisted arm)
- Two kernels, `rwe-agent-full-lis` and `rwe-agent-full-aml`, each run in two 5-hour chunks. The second chunk resumed from the first chunk's `results.jsonl`, supplied as a private dataset per comparison (`rwe-agent-resume-full-lis`, `rwe-agent-resume-full-aml`).
- Checks:
  - 350 unique run_ids per comparison;
  - every run_id from the first chunk is present;
  - no run is duplicated.
- Merged output: `results/full/` (results and transcripts for all 700 runs). Chunk outputs are kept in `results/full_{lis,aml}_c{1,2}/` as provenance.
- Status counts:

| Status | Runs |
|---|---|
| answered | 579 |
| no_answer | 114 |
| context_overflow | 7 |

- 266 answers contained no estimate (the agent stated it could not complete the analysis).
- Completion:
  - nominal: 311/700;
  - grounded: 240/700 (lisinopril 140, amlodipine 100).

## 2026-11-13 Calibration: unbounded intervals
- `calibrate_ci` returns NaN when the root search finds no bound.
- This happens exactly when the confidence set is unbounded on that side (|b| < z·d in the systematic-error model). Verified by a grid search over [-100, 100] in one fold: every NaN bound was a set reaching the grid edge.
- `analyze.py` now maps these bounds to ±inf, so they count as covering, and reports the number of unbounded intervals. Before the fix they were counted as misses.

## 2026-11-13 Gate G3: FAIL
- Negative controls with at least 5 complete runs (15 required):
  - lisinopril: 7/23;
  - amlodipine: 3/23.
- As pre-specified, calibration results are also reported on the qualifying subset, with the exclusion flow. The 3-outcome amlodipine subset is too small to interpret.

## 2026-11-13 Deviation: duplicated-cohort sensitivity analysis
- Defined after reading the full-run results. 53 complete estimates had HR exactly 1.000.
- Transcripts show the cause: the agent called `get_new_users` twice with the drugs swapped and concatenated the results, so every person is in both arms and the coefficient is zero.
- Flag (`dup_cohort` in `analyze.py`): either condition is enough.
  - the reported estimate matches a printed fit whose n exceeds n_t + n_c for the comparison;
  - |log HR| < 1e-6.
- Agreement: 49 runs meet both criteria; 55 complete runs are flagged in total.
- The primary analysis is unchanged (all complete runs). A sensitivity analysis treats flagged runs as incomplete (`sensitivity_no_duplicated` in `metrics.json`).
- Effect: the between-run variance share falls from 0.35/0.48 to 0.04/0.004, and the amlodipine error-model slope rises from 0.72 to 1.01.
- Figures 1, 3 and 4 mark flagged runs.

## 2026-11-13 Pre-submission review and corrections
The draft, code and outputs were reviewed for methods, statistics, code, leakage, reproducibility, and presentation and citations. Confirmed findings and the action taken on each:

- **Reference matching (bug).** `match()` searched only the 20 nearest propensity-score neighbours. With heavily tied scores, used units blocked later matches and about 60 % of possible pairs were lost (lisinopril 1,025 pairs vs 2,633 available).
  - Replaced with greedy 1:1 nearest-neighbour matching within the caliper, over all unused units.
  - A pair is now dropped together when either member had the outcome before follow-up.
  - Cohort rows are sorted by person_id for determinism.
  - Re-run: 2,633 / 3,433 matched pairs. The earlier output is kept as `results/reference_v1_knn20.csv`.
  - Effect on the reference:
    - type-I error went from 4/23 to 0/23 (lisinopril) and from 1/23 to 0/23 (amlodipine);
    - the null SD went from 0.23 to 0. Its apparent systematic error had been an artefact of the matching bug.
- **No systematic error in the test bed.** Crude Cox models on the helper cohort gave 1/23 (lisinopril) and 0/23 (amlodipine) significant negative controls, with a null SD of 0.
  - The generator check excludes the confounding paths along with the causal ones.
  - The positive-control injection is covariate-independent.
  - The paper now states that calibration had nothing to correct, and it is retitled and reframed.
- **Calibrated sets.** When |b| < z·d, the calibrated set is unbounded and can be a union of two rays. Mapping NaN bounds to ±inf mis-scored significance: amlodipine calibrated power was 0.10, and is 0.69 when scored correctly.
  - Coverage and significance are now tested by direct membership (`in_calibrated_ci`). This agrees with the bounds on all 151 bounded sets.
  - Calibrated type-I error is now CI-based, as the protocol (section 5) defines it. Calibrated p-values are reported alongside.
- **Variance share.** Now the one-way random-effects (method-of-moments) estimator, as the protocol specifies. It replaces the unweighted mean of per-outcome variances.
  - Primary analysis: 0.51 / 0.52 (was 0.35 / 0.48).
  - Sensitivity analysis: unchanged at 0.04 / 0.004.
  - The docstring now matches the code.
- **Clustering of runs within outcomes.** Added a count of outcomes with any significant run and the SD of z on negative controls. H1 is not supported once clustering is considered: the 7 lisinopril errors come from 2 of 22 outcomes.
- **Paper corrections.**
  - "Helpers reproduce the reference cohorts exactly" was false. The helper cohort is the full new-user cohort (9,120 / 9,170); the reference uses first-line users (8,289 / 7,732).
  - The positive-control injection is described as independent Poisson, not as the OHDSI procedure.
  - The "sandboxed" wording is removed.
  - Runs with a null estimate are described as failures, not declines.
  - The harness fault in the 7B pilots is now stated in the abstract.
  - Added Bertran 2026, Cui 2026, Li 2026 (RWE-bench), Rewolinski 2026 and Suchard 2019 (LEGEND-HTN). All arXiv IDs were checked.
- **Leakage (not exploited; disclosed as a limitation).**
  - The positive-control codes copy their base outcome's rows and the injected rows lack visit ids, so the injected events are identifiable from the database.
  - The worker process had no file-system restriction, and the Kaggle task files contained `true_rr`.
  - A regex audit of all 700 transcripts found no file access other than the database, and no use of the injected-code structure.
- **Protocol deviations not logged earlier.**
  - (g) Calibration holds out each base outcome together with its derived positive controls. This is stricter than the protocol's leave-one-control-out.
  - (h) The variance estimator; see above.
- **Reproducibility.** Added `src/run_synthea.sh` (the exact commands used) and `src/split_tasks.py`, which reproduces all four Kaggle task files byte for byte. README rewritten. The Kaggle username was removed from this log.

## 2026-11-13 Test bed v2 built (protocol amendment 2.0)
- `src/controls_v2.py` was run on `data/rwe_base.duckdb` with seed 20261114; output in `data/v2/`.
- Of 205 condition codes passing the module check, 195 have a prior-event share ≤ 10 % in both cohorts.
- 740 tasks, 49 outcomes per comparison, disjoint across comparisons. `data/v2/tasks.jsonl` contains no `true_rr`.

## 2026-11-13 Gate G0b, attempt 1: FAIL (leakage rule)
- The statistical rules passed. The overlap rule failed: two control codes shared 97 % of their (person, date) rows.
- **Cause.** Synthea records some codes together. Examples: COVID-19 with its symptoms, sprain with sprain of ankle, prostate neoplasm with carcinoma in situ. These codes are not copies, but they would make controls correlated, and the pre-specified rule caught them.
- **Change (deviation, made before any agent run).** Candidates sharing more than 20 % of their base-data rows with an already selected candidate are skipped (`MAX_OVERLAP`); 132 candidates remain. δ, γ and β are unchanged. Attempt-1 outputs are kept in `data/v2_attempt1/` and `results/v2_attempt1/`.

## 2026-11-13 Gate G0b, attempt 2: one cell outside its limit; generator verified unbiased
Results from `results/v2/g0b.json`, reference in `results/v2/reference.csv`:

| Check | Lisinopril | Amlodipine | Rule |
|---|---|---|---|
| Oracle NC mean log-HR | 0.014 | 0.030 | within ±0.05: pass |
| Oracle PC bias, RR 1.5 / 2 / 4 | −0.008 / 0.002 / **0.124** | 0.006 / 0.005 / 0.037 | within ±0.10: **one cell fails** |
| Reference NC null (mean, SD) | 0.085, 0.082 | 0.226, 0.051 | mean ≥ 0.05: pass |
| Crude NC type-I | 0.32 | 0.28 | ≥ 0.20: pass |
| Max (person, date) row share between codes; rows without a visit | 0.089; 0 | | ≤ 0.5; 0: pass |

- **Why that cell fails.** It is the mean of 8 realised estimates, with an SE of about 0.05 per cell. A ±0.10 rule applied to one realisation has a material false-failure rate across 6 cells; the rule was set too tight for a single draw.
- **Monte Carlo of the generator** (`src/testbed_mc.py`, 20 re-draws per control with the stored coefficients, `results/v2/testbed_mc.csv`). Mean oracle bias by cell:
  - lisinopril, RR 1 / 1.5 / 2 / 4: 0.005, −0.009, −0.013, 0.012;
  - amlodipine, RR 1 / 1.5 / 2 / 4: 0.004, −0.004, −0.014, −0.022;
  - every cell has SE ≤ 0.015, coverage 0.93–0.97 and SD of z 0.91–1.05.
- **Decision.** The labels are correct in expectation. The realised database is kept rather than re-drawn, because re-drawing until the gate passes would select on the realisation. The realised per-control deviations are part of the test bed, as they would be in any positive-control study.

## 2026-11-13 Execution host hardened (`src/agent_runner.py`)
- The worker installs an audit hook after the helpers load. It blocks:
  - file access under the task directory, the output directory, other runs' sandboxes, `/kaggle/input` and `/kaggle/working`;
  - subprocesses, `os.system`, `exec`, `spawn`, `fork` and socket connections.
- DuckDB runs with `enable_external_access = false` and `lock_configuration = true`.
- Tested locally: the helpers work; direct `open`, pandas, DuckDB file functions, `SET` unlock, other sandboxes, `listdir`, `subprocess` and `os.system` are all refused.
- Prompts, model, sampling and helpers are unchanged from the v1 full run.
- Kaggle: new private dataset `rwe-agent-data-v2` (database and the two task files only). Kernels `rwe-agent-v2-lis` and `rwe-agent-v2-aml` run in 5-hour chunks via `kaggle/orchestrate.py`, starting after the weekly GPU quota reset.

## 2026-11-14 v2 agent runs
- **Execution.** The push scheduled for 00:10 UTC failed: the Kaggle CLI could not start from the detached shell (exit 0xC0000142). Both kernels were pushed by hand at 09:10 UTC.
- **Chunks.** Lisinopril finished 256 runs in chunk 1 and the remaining 114 in chunk 2; amlodipine finished 236 and 134.
- **Orchestrator.** It crashed once, after amlodipine chunk 1, while decoding CLI output. The resume dataset had already been created. Fix: CLI output is read as UTF-8 and the state file is written after every step. The state was corrected by hand and the orchestrator restarted.
- **Integrity.** Each chunk-2 `results.jsonl` begins with the chunk-1 lines unchanged. The merged output (`results/v2/`, lisinopril then amlodipine) has 740 unique run_ids, matching `data/v2/tasks.jsonl`. Raw chunk outputs are in `results/v2_{lis,aml}_c{1,2}/`.
- **Access audit** (`src/audit_access.py`, all 740 transcripts).
  - No agent code referred to a file path, a process, the network or the truth, and the worker's audit hook refused nothing.
  - Two runs wrote placeholder file reads (`"path_to_external_data.csv"`, `'/path_to_your_person_csv_file.csv'`). These name no existing file and would have failed.
- **Code added or changed after the amendment-2.0 freeze.** None of these changes alters a v1 number.
  - `analyze.py` takes `true_rr` from the local metadata, because the v2 task files carry none. The v1 `metrics.json` and `runs_calibrated.csv` regenerate byte for byte.
  - `figures.py`: the axis limits of the operating-characteristics figure were widened so that no interval is clipped.
  - New `src/describe_runs.py` gives the descriptive counts in the paper. On v1 output it reproduces the paper's counts (266, 197, 2, 311, 71, 62).
- **Chance grounding.** `describe_runs.py` gives 5/2,400 for v1 and 10/2,410 for v2. The v1 figure of 16/2,400 in the 2026-11-13 review came from an unscripted check that cannot be reproduced; it is replaced by 5/2,400.
- **Figures.** v1 figures were moved to `paper/figures/v1/`; v2 figures are in `paper/figures/v2/`.

## 2026-11-14 v2 results: gates and hypotheses
From `results/v2/metrics.json`:

| | Lisinopril | Amlodipine | Rule | Verdict |
|---|---|---|---|---|
| G3: NCs with ≥ 5 complete runs | 5/25 | 4/25 | ≥ 15 | **FAIL** (subset analysis reported) |
| H1: raw type-I, Wilson 95 % | 28/88, 0.318 [0.230, 0.421] | 14/79, 0.177 [0.109, 0.276] | lower bound > 0.05 | met in both (cluster-bootstrap lower bounds 0.16 and 0.05) |
| H2: calibrated type-I; coverage | 0.068; 0.945 | 0.114; 0.903 | [0.025, 0.075]; [0.90, 0.99] | met for lisinopril only |
| H3: between-run share | 0.222 | 0.360 | ≥ 0.20 | met, but 0.024 and 0.003 without duplicated cohorts |
| H4: reference after calibration, type-I; coverage | 2/25 = 0.08; 0.939 | 1/25 = 0.04; 0.959 | ≤ 0.10; ≥ 0.85 | met in both |

- **Status.** G3 failed, so v2, like v1, is reported descriptively.
- **Duplicated cohorts.** 61 of 241 complete estimates (25 %) came from duplicated cohorts: 20 for lisinopril and 41 for amlodipine. Each of them has a hazard ratio of exactly 1.
- **Effect of the duplicated cohorts on calibration.** For amlodipine they lower the agent's null mean from 0.21 to 0.09. Without them, calibrated type-I error falls from 0.114 to 0.022.

## 2026-11-15 Review of the v2 results, and changes made
The v2 draft was reviewed for numbers, methods, leakage and code, and writing. Each finding was checked against the outputs before acting on it.

**Findings accepted as disclosures (no rerun possible or needed):**
- **G0b.** The gate failed twice. The amendment required the study to stop after a second failure. The overlap rule added after attempt 1 is not the remedy the amendment allowed, and it amounted to a new draw. The amendment, including δ, β and γ, was written after the v1 agent results were known. The paper now states all of this.
- **The test bed favours calibration.** Test bed 2 meets calibration's assumptions by construction: one shared latent confounder, same-sign coefficients, and positive controls injected using u. The paper now says so, and an exploratory stress test was added (below).
- **Routes to the truth on the execution host, none used by any run.**
  - Control type can be inferred from the design: negative controls have 10 runs and positive controls 5, and run_ids come in blocks by type and RR. The worker can learn its run_id from its working directory.
  - The in-process guard can be bypassed by clearing its lists in `sys.modules['__main__']`, by opening a new DuckDB connection, or through pyarrow.fs and ctypes. The kernels run with internet enabled. The amendment specified "cannot open files outside its working directory"; this was implemented as a denylist.
  - Simulated events sit at single-condition problem encounters with nothing else on that day, which identifies them. They do not separate positive from negative controls beyond the crude HR, but per-person counts are weakly correlated with u.
- **Scripted counts.** `audit_access.py` now also searches for new database connections, guard internals, low-level file access and references to task or result files.
  - Hits in v2: runs 10, 389 and 393 opened new DuckDB connections to placeholder paths or the default in-memory database.
  - Hits in v1: runs 11, 73, 501 and 672 did the same; run 600 is a false match on the word "truth" in prose.
  - Four v2 runs queried `visit_occurrence`, all for follow-up dates.
- **Not reported.** Operating characteristics on nominal completion (promised in the G1 entry of 2026-11-12) were not reported, because ungrounded estimates include numbers that were never computed.

**Analyses added after review (not pre-specified):**
- `src/robustness.py` → `results/v2/robustness.json`:
  - cluster-bootstrap intervals over outcomes for every headline metric, with calibration held fixed per run;
  - an outcome-level analysis, one estimate per control (the median run), recalibrated;
  - genuine runs scored under the primary calibration;
  - the G3 subset scored under the whole-comparison calibration.
- **Main new result.** On the 46 genuine amlodipine negative-control runs, calibration fitted with the duplicated cohorts leaves type I error at 0.196; refitted without them it is 0.022. With duplicated cohorts included, the outcome-level calibration is unbounded in every fold.
- `src/stress_calibration.py` → `results/v2/stress/`: an exploratory stress test, 20 replicates, of four confounding scenarios by two fixed analyses (crude Cox; Cox adjusted for s).

**Code and text corrections:**
- `describe_runs.py`:
  - chance grounding now draws only from runs on other outcomes: v2 9/2,410 and v1 10/2,400, replacing 10/2,410 and 5/2,400;
  - adds the narrow "stated the data were empty" count (v2: 62 of 299 null answers);
  - adds counts of covariates in the agent's stated method and z summaries (mean, SD, RMS).
- `figures.py`: the agent-versus-reference figure is now Figure 2 and the operating-characteristics figure Figure 3, matching the order of citation in the paper.
- `requirements.txt`: added `pyarrow`, which `controls_v2.py` and `testbed_mc.py` need.
- README: v1 resume instructions corrected; merge commands, Kaggle setup and the release checklist completed.
- Paper:
  - "a third" corrected to 33 of 79;
  - "about 200 events" changed to "at least 80";
  - the power-loss wording corrected;
  - u described as a pre-treatment confounder, with its equivalence to the generating model stated;
  - s described as fitted on the helper cohort with the reference specification;
  - H4 described as a check that calibration does not degrade a sound analysis;
  - the run-level, outcome-level and cluster-bootstrap results all reported;
  - topic headings, and consistent terms and number formats.
- Database hashes (SHA-256):
  - v1 `data/rwe_agent.duckdb`: f6515c4b51176379e6aea6ade44af1a5b5d4961209422b45192f650f4b02876b
  - v2 `data/v2/rwe_agent.duckdb`: b38a5186af955f1c27533ee3f74a199ee197b859cfa303af8ec8e6980f7c9414
- **Stress test results** (`results/v2/stress/stress_reps.csv` and `stress_summary.csv`; 20 replicates × 4 scenarios × 2 analyses × 2 comparisons). Across all scenarios, mean calibrated type I error was 0.067–0.079 and coverage 0.917–0.938. Power was 0.87–0.89 as built and with measured-only injection, and 0.60–0.62 with heterogeneous confounding. Calibrated type I error exceeded 0.10 in 20–30 % of replicate-comparisons. The results are reported as exploratory in Section 4.9 and Table 4 of the paper.

## 2026-11-24 Repository layout renamed (no result changed)
Folders were given descriptive names. Entries above this one use the earlier names:
- `kaggle/` is now `execution/`. The eight job folders `kaggle/k_*/` were replaced by `execution/jobs/<run>.py`, `execution/runs.csv` and `execution/runner_versions/`; `execution/make_job.sh` rebuilds each job, and the rebuilt job scripts match the executed ones in code and embedded runner. `kaggle/dataset/agent_runner.py` is now `execution/runner_versions/testbed1.py`.
- `data/` (test bed 1 files) is now `data/testbed1/`; `data/v2/` is `data/testbed2/`; `data/v2_attempt1/` is `data/testbed2_attempt1/`.
- `results/full/` is `results/testbed1/` (with `results/reference.csv`, `reference.log` and `reference_v1_knn20.csv`, now `reference_before_matching_fix.csv`); `results/v2/` is `results/testbed2/`; `results/v2_attempt1/` is `results/testbed2_attempt1/`; `results/g2/` is `results/gate_g2/`.
- `results/pilot/`, `results/pilot_tools/` and `results/p14t/` are `results/pilot_7b/`, `results/pilot_7b_helpers/` and `results/pilot_14b_helpers/`, without the inner `out_*` folders; the session logs are `session.log`.
- `paper/figures/v1/` and `v2/` are `paper/figures/testbed1/` and `testbed2/`.
- The per-chunk copies cited in the 2026-11-13 and 2026-11-14 entries (`results/full_{lis,aml}_c{1,2}/`, `results/v2_{lis,aml}_c{1,2}/`) are kept by the author and are not in this repository; the merged results built from them are.
- Paper section and table numbers cited in earlier entries refer to the version before the journal-format restructure of 2026-11-23. The stress test, cited above as Section 4.9 and Table 4, is now Section 3.8 and Table 3.
- The unused stock `tools/synthea_res/synthea.properties` was removed: `src/run_synthea.sh` never reads it (Synthea runs with the defaults built into the jar plus the options on its command line), and Synthea's Apache 2.0 licence was added as `tools/synthea_res/LICENSE`. The Figure 4 panel title now reads "Type I error", as in the text.

## 2026-12-01 Public release
- The manuscript draft was taken out of the repository; the figures stay in `paper/figures/`.
- The Synthea lookup tables (not read by any script) and the pilot console logs and worker stubs were removed.
- The headings and first sentences of the 2026-11-13 and 2026-11-15 review entries were shortened. No result, number or date in an earlier entry was changed.
