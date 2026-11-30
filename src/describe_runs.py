"""Descriptive counts reported in the paper's Results, from the output of analyze.py.

Usage: python src/describe_runs.py <analysis_dir> <transcripts.jsonl> [max_turns]
<analysis_dir> holds runs_calibrated.csv. A run whose turn count exceeds max_turns (default 10) answered at the
final, forced turn. The chance-grounding check matches each complete run's reported triple against the execution
output of 10 runs on other outcomes drawn at random (seed 20261115), using the same tolerance as analyze.py.
"""
import json
import re
import sys

import numpy as np
import pandas as pd

NUM_RE = re.compile(r"-?\d+\.\d+(?:[eE]-?\d+)?")
PS_RE = re.compile(r"(?i)propensity|weight|iptw|match")
NO_DATA_RE = re.compile(r"(?i)no events|no patients|empty|no data|no outcome|not enough|insufficient|cannot|unable")
EMPTY_RE = re.compile(r"(?i)no events|no patients|empty|no data|no outcome")
# covariates named in the agent's own method statement (self-report, not parsed from executed code)
STATED = {"sex": r"(?i)\bsex\b|gender", "age": r"(?i)\bage\b|birth", "race": r"(?i)\brace\b|ethnic",
          "no_covariates": r"(?i)no (?:additional )?covariates|without (?:any |additional )?(?:covariates|adjustment|confounding)|"
                           r"only covariate|unadjusted|no (?:confounding )?adjustment",
          "prior_conditions": r"(?i)comorbid|prior condition|condition history|diagnos|charlson"}


def outputs(tr_path):
    out = {}
    for line in open(tr_path, encoding="utf-8"):
        t = json.loads(line)
        obs = " ".join(m["content"] for m in t["msgs"] if m["role"] == "user" and m["content"].startswith("Output"))
        out[t["run_id"]] = np.array([float(x) for x in NUM_RE.findall(obs)])
    return out


def grounded_in(nums, triple):
    return nums.size > 0 and all(np.min(np.abs(nums - x)) <= 0.006 for x in triple)


def main():
    an, tr_path = sys.argv[1:3]
    max_turns = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    r = pd.read_csv(f"{an}/runs_calibrated.csv")
    forced = r.turns > max_turns
    ans = r.status == "answered"
    null_hr = ans & r.hr.isna()
    rep = {"status": r.groupby("pair").status.value_counts().unstack(fill_value=0).to_dict("index"),
           "answered_null_hr": int(null_hr.sum()), "null_hr_at_forced_turn": int((null_hr & forced).sum()),
           "null_hr_claims_no_data": int((null_hr & r.method.fillna("").str.contains(NO_DATA_RE)).sum()),
           "null_hr_claims_empty": int((null_hr & r.method.fillna("").str.contains(EMPTY_RE)).sum()),
           "hr_without_bounds": int((ans & r.hr.notna() & (r.ci_low.isna() | r.ci_high.isna())).sum()),
           "well_formed": int(r.complete_nominal.sum()),
           "well_formed_not_grounded": int((r.complete_nominal & ~r.grounded).sum()),
           "well_formed_not_grounded_forced": int((r.complete_nominal & ~r.grounded & forced).sum())}
    pairs = {}
    for pair, g in r.groupby("pair"):
        c = g[g.complete]
        nc, pc = c.true_rr == 1, c.true_rr > 1
        clean = c[~c.dup_cohort]
        pairs[pair] = {
            "complete_nc": f"{int(nc.sum())}/{int((g.true_rr == 1).sum())}",
            "complete_pc": f"{int(pc.sum())}/{int((g.true_rr > 1).sum())}",
            "complete_per_nc_mean": round(float(c[nc].groupby("outcome").size().reindex(g[g.true_rr == 1].outcome.unique(), fill_value=0).mean()), 2),
            "dup_nc": int((c.dup_cohort & nc).sum()), "dup_pc": int((c.dup_cohort & pc).sum()),
            "hr_exactly_1": int((np.abs(c.log_rr) < 1e-6).sum()),
            "ps_method_among_clean": f"{int(clean.method.fillna('').str.contains(PS_RE).sum())}/{len(clean)}",
            "median_hr_clean_by_rr": clean.groupby("true_rr").hr.median().round(2).to_dict(),
            "median_hr_all_by_rr": c.groupby("true_rr").hr.median().round(2).to_dict(),
            "nc_mean_log_hr_clean": round(float(clean[clean.true_rr == 1].log_rr.mean()), 3),
            "nc_z_mean_sd_rms": [round(float(f(z)), 2) for z in [c[nc].log_rr / c[nc].se]
                                 for f in (np.mean, lambda x: x.std(ddof=1), lambda x: np.sqrt((x ** 2).mean()))]}
    m = r[r.complete & ~r.dup_cohort].method.fillna("")
    hit = {k: m.str.contains(p) for k, p in STATED.items()}
    rep["stated_method_among_clean"] = {**{k: int(v.sum()) for k, v in hit.items()},
                                        "any_demographic": int((hit["sex"] | hit["age"] | hit["race"]).sum()),
                                        "propensity": int(m.str.contains(PS_RE).sum()), "n": len(m)}
    rep["pairs"] = pairs
    # chance grounding
    obs = outputs(tr_path)
    rng = np.random.default_rng(20261115)
    ids = np.array(list(obs))
    outcome = r.set_index("run_id").outcome.astype(str).reindex(ids).values
    comp = r[r.complete]
    hits = tries = 0
    for _, row in comp.iterrows():
        others = rng.choice(ids[outcome != str(row.outcome)], 10, replace=False)
        for o in others:
            tries += 1
            hits += grounded_in(obs[o], (row.hr, row.ci_low, row.ci_high))
    rep["chance_grounding"] = f"{hits}/{tries}"
    print(json.dumps(rep, indent=1, default=str))


if __name__ == "__main__":
    main()
