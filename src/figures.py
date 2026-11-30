"""Figures for the paper.

Usage: python src/figures.py <analysis_dir> <reference.csv> <fig_dir>
<analysis_dir> is the output folder of analyze.py (runs_calibrated.csv, metrics.json).
"""
import json
import os
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PAIR_LABEL = {"LIS_vs_HCTZ": "Lisinopril vs HCTZ", "AML_vs_HCTZ": "Amlodipine vs HCTZ"}
AGENT, REF, DUP = "#1f5f8b", "#c0392b", "0.55"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def funnel(runs, ref, path):
    """Negative-control estimates against their standard error, agent runs and reference analysis."""
    pairs = [p for p in PAIR_LABEL if p in set(runs.pair)]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.4 * len(pairs), 3.0), sharey=True, squeeze=False)
    se_grid = np.linspace(0.001, 1.0, 100)
    for ax, pair in zip(axes[0], pairs):
        a = runs[(runs.pair == pair) & runs.complete & (runs.true_rr == 1)]
        r = ref[(ref.pair == pair) & (ref.true_rr == 1)].dropna(subset=["hr", "se"])
        ax.fill_betweenx(se_grid, -1.96 * se_grid, 1.96 * se_grid, color="0.92", lw=0)
        ok, dup = a[~a.dup_cohort], a[a.dup_cohort]
        ax.scatter(ok.log_rr, ok.se, s=12, color=AGENT, alpha=0.6, lw=0, label="Agent run")
        ax.scatter(dup.log_rr, dup.se, s=14, marker="x", color=DUP, lw=0.8, label="Agent run, duplicated cohort")
        ax.scatter(np.log(r.hr), r.se, s=22, marker="D", facecolor="none", edgecolor=REF, lw=0.9, label="Reference")
        ax.axvline(0, color="0.4", lw=0.6)
        ax.set_xlim(-2, 2); ax.set_ylim(1.0, 0)
        ax.set_xlabel("log hazard ratio"); ax.set_title(PAIR_LABEL[pair])
    axes[0][0].set_ylabel("Standard error")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.16))
    fig.savefig(path); plt.close(fig)


def operating_chars(metrics, path):
    """Type I error and coverage before and after calibration, with Wilson 95% intervals."""
    rows = []
    for pair in PAIR_LABEL:
        for who, src in (("Agent", metrics.get("pairs", {})), ("Reference", metrics.get("reference", {}))):
            m = src.get(pair)
            if not m:
                continue
            rows += [(pair, who, "Type I error", "Raw", *m["raw"]["type1"]),
                     (pair, who, "Type I error", "Calibrated", *m["calibrated_ci"]["type1"]),
                     (pair, who, "Coverage (all controls)", "Raw", *m["raw"]["coverage_all"]),
                     (pair, who, "Coverage (all controls)", "Calibrated", *m["calibrated_ci"]["coverage_all"])]
    d = pd.DataFrame(rows, columns=["pair", "who", "metric", "stage", "est", "lo", "hi"])
    metrics_ = ["Type I error", "Coverage (all controls)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for ax, met, target, lim in zip(axes, metrics_, (0.05, 0.95), ((0, 0.5), (0.5, 1.0))):
        sub = d[d.metric == met].reset_index(drop=True)
        y = np.arange(len(sub))[::-1]
        for (i, row), yy in zip(sub.iterrows(), y):
            c = AGENT if row.who == "Agent" else REF
            mk = "o" if row.stage == "Raw" else "s"
            ax.errorbar(row.est, yy, xerr=[[row.est - row.lo], [row.hi - row.est]], fmt=mk, color=c,
                        mfc="white" if row.stage == "Raw" else c, ms=5, capsize=2, lw=0.9)
        ax.axvline(target, color="0.4", ls="--", lw=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{PAIR_LABEL[r.pair].split(' vs')[0]} | {r.who} | {r.stage}" for r in sub.itertuples()], fontsize=7)
        ax.set_xlim(*lim); ax.set_title(met)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def agent_vs_reference(runs, ref, path):
    """Each negative control: spread of the agent's estimates around the reference estimate."""
    pairs = [p for p in PAIR_LABEL if p in set(runs.pair)]
    fig, axes = plt.subplots(len(pairs), 1, figsize=(7.0, 2.6 * len(pairs)), squeeze=False)
    for ax, pair in zip(axes[:, 0], pairs):
        r = ref[(ref.pair == pair) & (ref.true_rr == 1)].dropna(subset=["hr"]).sort_values("hr")
        a = runs[(runs.pair == pair) & runs.complete & (runs.true_rr == 1)]
        order = {str(o): i for i, o in enumerate(r.outcome.astype(str))}
        x = a.outcome.astype(str).map(order)
        jx = x + np.random.default_rng(0).uniform(-0.15, 0.15, len(a))
        ax.scatter(jx[~a.dup_cohort], a.hr[~a.dup_cohort], s=10, color=AGENT, alpha=0.6, lw=0, label="Agent run")
        ax.scatter(jx[a.dup_cohort], a.hr[a.dup_cohort], s=12, marker="x", color=DUP, lw=0.8,
                   label="Agent run, duplicated cohort")
        ax.scatter(range(len(r)), r.hr, marker="_", s=120, color=REF, lw=1.6, label="Reference")
        ax.axhline(1, color="0.4", lw=0.6)
        ax.set_yscale("log"); ax.set_xticks(range(len(r))); ax.set_xticklabels([])
        ax.set_yticks([0.25, 0.5, 0.75, 1, 1.5, 2])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_ylabel("Hazard ratio"); ax.set_title(PAIR_LABEL[pair], loc="left")
    axes[-1, 0].set_xlabel("Negative-control outcome (sorted by reference estimate)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.savefig(path); plt.close(fig)


def positive_controls(runs, ref, path):
    """Estimates on positive controls against the injected effect size."""
    pairs = [p for p in PAIR_LABEL if p in set(runs.pair)]
    fig, axes = plt.subplots(1, len(pairs), figsize=(3.4 * len(pairs), 3.0), sharey=True, squeeze=False)
    rng = np.random.default_rng(1)
    for ax, pair in zip(axes[0], pairs):
        a = runs[(runs.pair == pair) & runs.complete]
        r = ref[ref.pair == pair].dropna(subset=["hr"])
        jx = a.true_rr * np.exp(rng.uniform(-0.06, 0.06, len(a)))
        ax.plot([0.8, 5], [0.8, 5], color="0.4", lw=0.6, label="Estimate = truth")
        ax.scatter(jx[~a.dup_cohort], a.hr[~a.dup_cohort], s=10, color=AGENT, alpha=0.6, lw=0, label="Agent run")
        ax.scatter(jx[a.dup_cohort], a.hr[a.dup_cohort], s=12, marker="x", color=DUP, lw=0.8,
                   label="Agent run, duplicated cohort")
        ax.scatter(r.true_rr * 1.12, r.hr, s=18, marker="D", facecolor="none", edgecolor=REF, lw=0.8, label="Reference (shifted right)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ticks = [1, 1.5, 2, 4]
        ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks]); ax.minorticks_off()
        ax.set_yticks([0.125, 0.25, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.125", "0.25", "0.5", "1", "2", "4"])
        ax.set_xlabel("True hazard ratio"); ax.set_title(PAIR_LABEL[pair])
    axes[0][0].set_ylabel("Estimated hazard ratio")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.16), fontsize=8)
    fig.savefig(path); plt.close(fig)


def main():
    an, ref_path, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    runs = pd.read_csv(os.path.join(an, "runs_calibrated.csv"))
    ref = pd.read_csv(ref_path)
    metrics = json.load(open(os.path.join(an, "metrics.json")))
    funnel(runs, ref, os.path.join(out, "fig1_funnel.png"))
    operating_chars(metrics, os.path.join(out, "fig3_operating.png"))
    agent_vs_reference(runs, ref, os.path.join(out, "fig2_agent_vs_reference.png"))
    positive_controls(runs, ref, os.path.join(out, "fig4_positive_controls.png"))


if __name__ == "__main__":
    main()
