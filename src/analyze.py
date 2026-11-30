"""Metrics for agent runs (and the reference analyst) per PROTOCOL.md section 5.

Usage: python src/analyze.py <results.jsonl> <reference.csv> <tasks_meta.json> <out_dir> [transcripts.jsonl]

complete = valid CI AND grounded (LOG.md 2026-11-12 amendment); complete_nominal = frozen rule only.
dup_cohort = estimate from a cohort with persons in both arms; excluded in the sensitivity analysis only (LOG.md 2026-11-13).
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, "src")
from calibration import (calibrate_ci, calibrate_p, fit_null, fit_systematic_error_model, in_calibrated_ci,
                         se_from_ci)  # noqa: E402

Z = 1.959963984540054
RNG = np.random.default_rng(20261112)


NUM_RE = re.compile(r"-?\d+\.\d+(?:[eE]-?\d+)?")
FIT_RE = re.compile(r"'hr': (-?[0-9.eE+-]+).*?'n': (\d+)")


def transcript_checks(tr_path, res, cohort_n):
    """Returns (grounded, duplicated) sets of run_ids.

    grounded: hr, ci_low, ci_high each appear (+-0.006) among numbers printed in execution outputs.
    duplicated: the reported estimate comes from a model fitted on more rows than there are new users in the
    comparison (persons counted in both arms), or the treatment coefficient is exactly zero.
    """
    vals = res.set_index("run_id")[["hr", "ci_low", "ci_high"]]
    pair = res.set_index("run_id")["pair"]
    grounded, duplicated = set(), set()
    for line in open(tr_path):
        t = json.loads(line)
        rid = t["run_id"]
        if rid not in vals.index:
            continue
        obs = " ".join(m["content"] for m in t["msgs"] if m["role"] == "user" and m["content"].startswith("Output"))
        nums = np.array([float(x) for x in NUM_RE.findall(obs)])
        v = vals.loc[rid].astype(float).values
        if nums.size and np.all([np.isfinite(x) and np.min(np.abs(nums - x)) <= 0.006 for x in v]):
            grounded.add(rid)
        n_fit = [int(n) for h, n in FIT_RE.findall(obs) if abs(float(h) - v[0]) <= 0.006]
        if abs(np.log(v[0])) < 1e-6 or (n_fit and max(n_fit) > cohort_n[pair.loc[rid]]):
            duplicated.add(rid)
    return grounded, duplicated


def load_runs(path, meta, tr_path=None):
    r = pd.DataFrame([json.loads(l) for l in open(path)])
    base = {o["code"]: o.get("base_code", o["code"]) for p in meta["pairs"] for o in p["outcomes"]}
    r["base"] = r["outcome"].astype(str).map(base)
    # the truth comes from the local metadata (v2 task files sent to the agent host carry none)
    r["true_rr"] = r["outcome"].astype(str).map({o["code"]: o["true_rr"] for p in meta["pairs"] for o in p["outcomes"]})
    for c in ("hr", "ci_low", "ci_high"):
        r[c] = pd.to_numeric(r.get(c), errors="coerce")
    ok = (r.status == "answered") & (r.ci_low > 0) & (r.ci_low <= r.hr) & (r.hr <= r.ci_high) & np.isfinite(r.ci_high)
    r["complete_nominal"] = ok
    if tr_path:
        grounded, duplicated = transcript_checks(tr_path, r, {p["id"]: p["n_t"] + p["n_c"] for p in meta["pairs"]})
        r["grounded"], r["dup_cohort"] = r.run_id.isin(grounded), r.run_id.isin(duplicated)
    else:
        r["grounded"], r["dup_cohort"] = True, False
    ok = ok & r.grounded
    r["complete"] = ok
    r["log_rr"] = np.log(r.hr.where(ok))
    r["se"] = se_from_ci(r.hr.where(ok), r.ci_low.where(ok), r.ci_high.where(ok))
    return r


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    lo, hi = proportion_confint(k, n, method="wilson")
    return (k / n, lo, hi)


def loo_calibrate(df):
    """Leave-one-base-outcome-out calibration within a pair.

    Adds cal_p (calibrated p), cal_lb/cal_ub (bounds; NaN where the set is unbounded on that side),
    cal_cover (true effect inside the calibrated set) and cal_sig (null effect outside it).
    """
    df = df.copy()
    for col in ("cal_p", "cal_lb", "cal_ub"):
        df[col] = np.nan
    df["cal_cover"] = False
    df["cal_sig"] = False
    for b in df.base.unique():
        train = df[(df.base != b) & df.complete]
        test = df.base == b
        nc_tr = train[train.true_rr == 1]
        null = fit_null(nc_tr.log_rr, nc_tr.se)
        lr, se = df.loc[test, "log_rr"], df.loc[test, "se"]
        df.loc[test, "cal_p"] = calibrate_p(null, lr, se)
        model = fit_systematic_error_model(train.log_rr, train.se, np.log(train.true_rr))
        _, lb, ub, _ = calibrate_ci(lr, se, model)
        df.loc[test, "cal_lb"], df.loc[test, "cal_ub"] = lb, ub
        df.loc[test, "cal_cover"] = in_calibrated_ci(lr, se, model, np.log(df.loc[test, "true_rr"]))
        df.loc[test, "cal_sig"] = ~in_calibrated_ci(lr, se, model, 0.0)
    return df


def operating(df, calibrated=False, p=None):
    """Type-I error on NCs, coverage, and power on PCs (null effect rejected, two-sided).

    Raw: the reported 95 % CI. calibrated=True: the calibrated confidence set. p: calibrated p-values instead.
    """
    d = df[df.complete]
    t = np.log(d.true_rr)
    if calibrated:
        cover, sig = d.cal_cover.astype(bool), d.cal_sig.astype(bool)
    else:
        lo, hi = np.log(d.ci_low), np.log(d.ci_high)
        cover, sig = (lo <= t) & (t <= hi), (lo > 0) | (hi < 0)
    if p is not None:
        sig = p[d.index] < 0.05
    nc = d.true_rr == 1
    out = {"type1": wilson(int(sig[nc].sum()), int(nc.sum())),
           "type1_outcomes": [int(sig[nc].groupby(d.base[nc]).any().sum()), int(d.base[nc].nunique())],
           "coverage_nc": wilson(int(cover[nc].sum()), int(nc.sum())),
           "coverage_all": wilson(int(cover.sum()), len(d)),
           "power_pc": wilson(int(sig[~nc].sum()), int((~nc).sum()))}
    if calibrated:
        out["unbounded"] = int((d.cal_lb.isna() | d.cal_ub.isna()).sum())
    return out


def variance_share(df):
    """One-way random-effects (method of moments) split of NC log-HR variance into between-outcome and
    within-outcome (between-run) components; share = within / (between + within). Sampling variance is not
    subtracted: runs on the same outcome share one data set, so within-outcome spread is analytic variability."""
    d = df[df.complete & (df.true_rr == 1)]
    g = d.groupby("base").log_rr
    n_i, m_i = g.size(), g.mean()
    n, k = int(n_i.sum()), len(n_i)
    if k < 2 or n <= k:
        return {"share": np.nan}
    ssw = float(((d.log_rr - d.base.map(m_i)) ** 2).sum())
    ssb = float((n_i * (m_i - d.log_rr.mean()) ** 2).sum())
    msw, msb = ssw / (n - k), ssb / (k - 1)
    n0 = (n - (n_i ** 2).sum() / n) / (k - 1)
    between = max((msb - msw) / n0, 0.0)
    return {"within_run_var": msw, "between_outcome_var": between, "share": msw / (between + msw) if between + msw else np.nan,
            "mean_sampling_var": float((d.se ** 2).mean()), "outcomes": k, "runs": n}


def cluster_boot(df, fn, n=2000):
    bases = df.base.unique()
    vals = []
    for _ in range(n):
        pick = RNG.choice(bases, len(bases), replace=True)
        b = pd.concat([df[df.base == x] for x in pick], ignore_index=True)
        try:
            vals.append(fn(b))
        except Exception:
            pass
    return np.nanpercentile(vals, [2.5, 97.5]).tolist()


def analyse(runs):
    """Per-pair and pooled metrics, the G3 check and its subset analysis. Returns (report, calibrated runs)."""
    report = {"pairs": {}, "g3": {}}
    allcal = []
    for pair, g in runs.groupby("pair"):
        per_nc = g[g.complete & (g.true_rr == 1)].groupby("base").size()
        g3_bases = per_nc[per_nc >= 5].index
        report["g3"][pair] = {"ncs_with_5_complete": int(len(g3_bases)),
                              "ncs_total": int(g[g.true_rr == 1].base.nunique()),
                              "pass": bool(len(g3_bases) >= 15)}
        sub = loo_calibrate(g[g.base.isin(g3_bases)]) if len(g3_bases) >= 3 else None
        if sub is not None:
            report["g3"][pair]["subset"] = {"raw": operating(sub), "calibrated_p_type1": operating(sub, p=sub.cal_p)["type1"],
                                            "calibrated_ci": operating(sub, calibrated=True)}
        g = loo_calibrate(g)
        allcal.append(g)
        d = g[g.complete]
        nc = d[d.true_rr == 1]
        boot_raw = cluster_boot(g, lambda b: float((~((b[b.complete & (b.true_rr == 1)].ci_low <= 1) &
                                                       (b[b.complete & (b.true_rr == 1)].ci_high >= 1))).mean()))
        rq4 = np.corrcoef(nc.se, np.abs(nc.log_rr))[0, 1] if len(nc) > 2 else np.nan
        z_sd = float((nc.log_rr / nc.se).std(ddof=1)) if len(nc) > 2 else np.nan
        report["pairs"][pair] = {
            "n": len(g), "completion": wilson(int(g.complete.sum()), len(g)),
            "raw": operating(g), "raw_type1_cluster_boot_ci": boot_raw,
            "calibrated_p_type1": operating(g, p=g.cal_p)["type1"],
            "calibrated_ci": operating(g, calibrated=True),
            "null_fit_all_nc": fit_null(nc.log_rr, nc.se),
            "error_model_all": fit_systematic_error_model(d.log_rr, d.se, np.log(d.true_rr)),
            "variance": variance_share(g), "rq4_corr_se_abs_error": float(rq4), "rq4_sd_z_nc": z_sd,
            "near_zero_se_complete": int((d.se < 1e-3).sum())}
    cal = pd.concat(allcal)
    report["pooled"] = {"raw": operating(cal), "calibrated_p_type1": operating(cal, p=cal.cal_p)["type1"],
                        "calibrated_ci": operating(cal, calibrated=True)}
    return report, cal


def main():
    res_path, ref_path, meta_path, out = sys.argv[1:5]
    tr_path = sys.argv[5] if len(sys.argv) > 5 else None
    os.makedirs(out, exist_ok=True)
    meta = json.load(open(meta_path))
    runs = load_runs(res_path, meta, tr_path)
    report = {"n_runs": len(runs), "completion": wilson(int(runs.complete.sum()), len(runs)),
              "completion_nominal": wilson(int(runs.complete_nominal.sum()), len(runs)),
              "status_counts": runs.status.value_counts().to_dict(),
              "declined": int(((runs.status == "answered") & runs.hr.isna()).sum()),
              "duplicated_among_complete": int((runs.complete & runs.dup_cohort).sum())}
    main_report, cal = analyse(runs)
    report.update(main_report)
    cal.to_csv(os.path.join(out, "runs_calibrated.csv"), index=False)
    # Sensitivity analysis: estimates from duplicated cohorts treated as incomplete.
    report["sensitivity_no_duplicated"], _ = analyse(runs.assign(complete=runs.complete & ~runs.dup_cohort))
    # reference analyst
    if ref_path and os.path.exists(ref_path):
        ref = pd.read_csv(ref_path)
        ref = ref.rename(columns={"outcome": "outcome"})
        ref["pair"], ref["base"] = ref["pair"], ref["outcome"].astype(str).map(
            {o["code"]: o.get("base_code", o["code"]) for p in meta["pairs"] for o in p["outcomes"]})
        ok = (ref.ci_low > 0) & (ref.ci_high < 1e3) & ref.hr.notna()
        ref["complete"] = ok
        ref["log_rr"], ref["se"] = np.log(ref.hr.where(ok)), ref.se.where(ok)
        report["reference"] = {}
        for pair, g in ref.groupby("pair"):
            g = loo_calibrate(g)
            report["reference"][pair] = {"raw": operating(g), "calibrated_p_type1": operating(g, p=g.cal_p)["type1"],
                                         "calibrated_ci": operating(g, calibrated=True),
                                         "null_fit": fit_null(g[g.complete & (g.true_rr == 1)].log_rr, g[g.complete & (g.true_rr == 1)].se),
                                         "error_model_all": fit_systematic_error_model(g[g.complete].log_rr, g[g.complete].se,
                                                                                       np.log(g[g.complete].true_rr))}
    json.dump(report, open(os.path.join(out, "metrics.json"), "w"), indent=1, default=float)
    print(json.dumps(report, indent=1, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
