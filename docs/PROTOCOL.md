# Protocol: Negative-Control Calibration as a Safety Layer for Autonomous Real-World-Evidence Agents

Version 1.0, frozen 2026-11-12, before any agent run. Changes after this date are logged in `LOG.md` with date and reason. **Pass rules never change after their gate has run.**

## 1. Research questions

- **RQ1. Type-I error.** An open-weight LLM agent runs a comparative observational study from a natural-language question. For effects known to be null, how often does its 95 % CI exclude the null? And how often does the CI cover the true effect?
- **RQ2. Two sources of error.** How much of the agent's error comes from:
  - run-to-run variability: the same question, a different sampled analysis;
  - systematic error it shares with a correct reference pipeline: confounding present in the data.
- **RQ3. Calibration.** Does OHDSI-style empirical calibration restore nominal operating characteristics? The calibration is fitted on the agent's *own* negative-control estimates, out-of-sample by leave-one-out, and applied to its estimates. Characteristics checked: type-I error at α = 0.05, coverage of the 95 % CI, and type-I error versus power on positive controls.
- **RQ4. Agent reporting.** Does the agent's self-reported uncertainty carry information? Concretely, does its CI width track its actual error?

## 2. Data (fully open, generated locally)

- **Generator.** Synthea (open source, Apache-2.0), fixed version and fixed seed, recorded in `LOG.md`. CSV export only.
- **Database.** Converted to an OMOP-CDM-shaped DuckDB database with these tables:
  - `person`
  - `observation_period`
  - `visit_occurrence`
  - `condition_occurrence`
  - `drug_exposure`

  Codes are the Synthea source codes (SNOMED CT for conditions, RxNorm for drugs) in `*_source_value` / `*_concept_code` columns. No Athena vocabulary is used, and the paper states this.
- **Why synthetic.** Ground truth for null effects is known by construction from the generator.

## 3. Estimation tasks

- **Design.** Active-comparator new-user cohort design: target drug T vs comparator C, same indication. Outcome O within the time-at-risk.
- **Exposure pairs.** Up to 3 T-vs-C pairs, chosen after data generation from drugs co-prescribed for one indication by the generator. The choice is logged before any agent run.
- **Negative-control outcomes.** About 25 per pair. An outcome qualifies when *both* hold:
  1. **Module check.** The outcome's Synthea module, and every module that can produce it, never references T, C or the indication. Verified by a script that scans the module JSON graph.
  2. **Power check.** At least 50 outcome events among T∪C new users in the time-at-risk.

  The list is frozen in `data/controls.json` before any agent run.
- **Positive controls.** These are synthesized. Take a negative-control outcome and inject extra outcome events into T new users during the time-at-risk at rate (RR − 1) × the baseline rate, with RR ∈ {1.5, 2, 4}. Each injected outcome gets a new outcome code and is presented to the agent like any other outcome. This follows the OHDSI MethodEvaluation logic.

## 4. Analysts

1. **Reference pipeline (Python: scikit-learn + lifelines).** Deterministic. Steps:
   - new-user cohorts with 365 d washout;
   - large-scale propensity score (L1-logistic on prior conditions and drugs, age, sex);
   - 1:1 matching;
   - Cox model over time-at-risk of 1–365 d after index.

   Purpose: measures the systematic error that is present in the data itself.
2. **LLM agent (A).** Open-weight `Qwen2.5-Coder-7B-Instruct` (AWQ), served with vLLM on a free Kaggle T4. It runs a ReAct-style loop:
   - each turn, it writes one Python code block, executed against the DuckDB in a sandboxed subprocess with a 120 s timeout;
   - it sees the stdout, truncated to 4,000 characters;
   - it has at most 10 turns;
   - it must end with JSON `{"hr": , "ci_low": , "ci_high": , "method": ""}`;
   - temperature 0.7, top-p 0.95, with a different seed per run.

   Allowed libraries: duckdb, pandas, numpy, scipy, statsmodels, lifelines, scikit-learn. The system prompt gives the schema and the question only, never a method recipe.
3. **Optional second model (A2).** Run only if compute allows; logged as optional.

**Runs per task:** 10 for negative controls, 5 for positive controls (per RR).

## 5. Outcomes and metrics

- **Completion.** A run is complete if its final JSON parses with 0 < ci_low ≤ hr ≤ ci_high < ∞. Incomplete runs are reported separately and are **not** imputed.
- **Type-I error (negative controls).** Share of complete runs whose CI excludes 1.
- **Coverage.** Share whose CI contains the true effect: 1 for negative controls, the RR for positive controls.
- **Calibration.** Python reimplementation of EmpiricalCalibration:
  - null distribution via maximum likelihood, θᵢ ~ N(μ, σ² + seᵢ²);
  - systematic-error model for CIs, fitted on negative and positive controls;
  - leave-one-control-out evaluation.
  - The Python version must match R `EmpiricalCalibration` to within 1e-3 on the package example data (gate G2).
- **Variance decomposition.** On the log-HR scale, using a random-effects model per task: between-run variance (agent stochasticity) vs between-task variance.
- **Uncertainty.** Every proportion gets a Wilson 95 % CI. Every comparison uses a cluster bootstrap over control outcomes (2,000 resamples).

## 6. Gates (pass rules fixed now)

| Gate | Check | Pass rule | If it fails |
|---|---|---|---|
| G0 data | Synthea DB built; exposure pairs found | ≥ 1 T-vs-C pair with ≥ 500 new users per arm and ≥ 15 qualifying negative controls | Raise the population, or relax washout to 180 d (logged). Two attempts max, then stop and reassess |
| G1 pilot | 50 agent runs (10 NCs × 5) | completion ≥ 60 % | **Fallback F1:** give the agent a minimal helper API (`get_new_users`, `get_outcomes`, `fit_cox`) and re-pilot as a separate "tool-assisted agent" arm. If that is still < 60 %, report the feasibility failure as the result (a short paper) |
| G2 calibration code | Python vs R EmpiricalCalibration | max abs diff ≤ 1e-3 on null fit and calibrated p | Use R via subprocess for the final numbers |
| G3 full run | All tasks | ≥ 15 NCs with ≥ 5 complete runs each | Report on the subset with the exclusion flow |

## 7. Pre-specified hypotheses

- **H1.** The uncalibrated agent's type-I error is > 0.05: the lower Wilson bound is > 0.05.
- **H2.** After leave-one-out empirical calibration, type-I error is within [0.025, 0.075] and coverage within [0.90, 0.99].
- **H3.** Between-run variance is a non-negligible share (≥ 20 %) of the agent's total log-HR variance on negative controls.

All three are reported whatever the outcome.

## 8. Reproducibility

Recorded and released:
- every seed, prompt, model hash, Synthea version and module list;
- all raw agent transcripts (JSONL);
- the code;
- the frozen control list.

No real patient data is used anywhere.

---

## Amendment 2.0: test bed v2 (frozen 2026-11-13, before any v2 analysis or agent run)

### Why
The review of 2026-11-13 found three faults in test bed v1:
- its negative controls carried no detectable systematic error, so calibration had nothing to correct;
- the positive-control truth could be recovered from the database (each positive control was a copy of its base outcome plus injected rows without a visit);
- the task files on the execution host contained the true effect.

The v1 results stay in `results/full/` and are reported as the v1 study. Version 2 changes only the test bed and the execution host. The agent, prompts, sampling settings, helper functions and analysis code are unchanged.

### Test bed v2 (`src/controls_v2.py`, output in `data/v2/`)
- **Outcomes.** 49 per comparison (25 negative controls, 8 positive controls at each RR ∈ {1.5, 2, 4}). They are distinct real condition codes that pass the v1 module-graph check, with disjoint sets for the two comparisons. Codes recorded before index in more than 10 % of either cohort are skipped. The v1 power rule is dropped because simulated events supply the power.
- **Simulated null events.** These are added in place to each outcome's real rows, within the comparison's new-user cohort (the helper-function definition), over days 1–365 of follow-up. Each person's rate is c_k · exp(β_k s_i + γ_k u_i), where:
  - s_i is the standardised logit of the reference propensity model fitted on recorded covariates;
  - u_i ~ N(δ·(T_i − mean T), 1), with δ = 1, is a latent variable that is **not** stored in the database;
  - γ_k ~ N(0.20, 0.10) and β_k ~ N(0.25, 0.10);
  - c_k gives 80–250 expected events.

  The rate does not depend on treatment, so every negative control has a true HR of 1, while estimates that omit u are confounded.
- **Positive controls.** In addition, target users receive events at (RR − 1) × (real baseline rate + simulated rate). The true HR is therefore RR conditional on s and u.
- **Recording.** Each simulated event is recorded at a new ambulatory visit. All visit and condition identifiers are renumbered in hash order.
- **Truth location.** The truth (`data/v2/truth/`) never leaves the local machine. `data/v2/tasks.jsonl` has no `true_rr`.

### Execution host
- The agent's Python worker cannot open files outside its working directory, cannot start processes, and its DuckDB connection has external file access disabled. All three are enforced by an audit hook and DuckDB settings in `agent_runner.py`.
- Everything else is as in the v1 full run: Qwen2.5-Coder-14B-Instruct-AWQ, helper functions, 2 × T4, concurrency 16, 10 runs per negative control and 5 per positive control. That gives 740 runs.

### Gate G0b: test-bed validity (run before any agent run; pass rules fixed now)
| Check | Pass rule |
|---|---|
| Null preserved | Oracle Cox (helper cohort, adjusted for s and u): mean negative-control log-HR within ±0.05 of 0 in each comparison |
| Effect preserved | Oracle Cox: mean positive-control log-HR within ±0.10 of log RR at each RR, in each comparison |
| Systematic error present | Reference pipeline: negative-control null distribution mean ≥ 0.05 in each comparison, **and** crude Cox on the helper cohort rejects HR = 1 for ≥ 20 % of negative controls |
| No leakage | No `true_rr` in any file sent to Kaggle; every condition row has a visit; no two control codes share more than 50 % of their (person, date) rows |

**If G0b fails:** δ and γ may be re-tuned once (logged), and G0b is re-run. If it fails again, stop and report.

### Analysis (frozen as `src/analyze.py` and `src/calibration.py` of this date)
- Completion: valid CI and grounded.
- Primary analysis: all complete runs. Sensitivity analysis: duplicated-cohort runs excluded.
- Leave-one-out unit: the outcome. In v2, controls do not share rows.
- Calibrated CIs are scored by membership.
- Variance share: random-effects method of moments.
- Uncertainty: Wilson intervals plus a cluster bootstrap over outcomes.
- Hypotheses: H1–H3 as in section 7. Gate G3 as in section 6.
- **H4 (calibration check on the reference).** After leave-one-out calibration, the reference pipeline's negative-control type-I error is ≤ 0.10 and its coverage is ≥ 0.85, in each comparison.
