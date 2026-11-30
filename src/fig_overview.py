"""Study-design overview figure (Figure 1 of the paper).

Usage: python src/fig_overview.py paper/figures
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "Arial", "font.size": 6.6})

INK = "#1f2a36"
EDGE = "#4a5866"
TRUTH = "#a33a2c"
LANES = [
    ("A", "Test-bed construction", "local machine", "#eaf0f7"),
    ("B", "Agent execution", "separate host (Kaggle, 2 × T4 GPUs)", "#f8f1e4"),
    ("C", "Analysis and evaluation", "local machine", "#e9f3ec"),
]
LANE_X = [0.005, 0.338, 0.671]
LANE_W = 0.324
BOX_W = 0.290
LINE_H = 0.029


def box(ax, x, top, title, lines, dashed=False, fill="white", edge=EDGE):
    """Box whose height follows its text; returns (left, bottom, right, top)."""
    h = 0.024 + 0.033 + LINE_H * len(lines)
    y = top - h
    ax.add_patch(FancyBboxPatch((x, y), BOX_W, h, boxstyle="round,pad=0.003,rounding_size=0.012",
                                fc=fill, ec=edge, lw=0.8, ls=(0, (3, 2)) if dashed else "-"))
    cx = x + BOX_W / 2
    ax.text(cx, top - 0.014, title, ha="center", va="top", weight="bold", color=INK)
    for i, line in enumerate(lines):
        ax.text(cx, top - 0.047 - i * LINE_H, line, ha="center", va="top", color=INK)
    return x, y, x + BOX_W, top


def path(ax, pts, color=INK, dashed=False):
    """Right-angled connector through pts, with an arrowhead on the last segment."""
    ls = (0, (3, 2)) if dashed else "-"
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, lw=0.8, ls=ls, solid_capstyle="butt")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                 color=color, ls=ls, shrinkA=0, shrinkB=1))


def label(ax, x, y, text, color=INK, rotation=0):
    ax.text(x, y, text, ha="center", va="center", color=color, fontsize=5.8, style="italic",
            rotation=rotation, bbox=dict(fc="white", ec="none", pad=0.5))


def main(out_dir):
    fig = plt.figure(figsize=(7.0, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    for (tag, name, where, fill), x in zip(LANES, LANE_X):
        ax.add_patch(FancyBboxPatch((x, 0.055), LANE_W, 0.935, boxstyle="round,pad=0,rounding_size=0.015",
                                    fc=fill, ec="none"))
        ax.text(x + 0.012, 0.972, f"{tag}   {name}", ha="left", va="top", weight="bold", fontsize=7.6, color=INK)
        ax.text(x + 0.012, 0.934, where, ha="left", va="top", style="italic", fontsize=6.2, color=EDGE)

    xa = LANE_X[0] + (LANE_W - BOX_W) / 2
    xb = LANE_X[1] + (LANE_W - BOX_W) / 2
    xc = LANE_X[2] + 0.009
    mid = lambda b: (b[0] + b[2]) / 2
    ymid = lambda b: (b[1] + b[3]) / 2

    # A: construction
    a1 = box(ax, xa, 0.895, "Synthetic population",
             ["Synthea, 2 runs × 30,000 persons", "OMOP-style DuckDB, 69,001 persons"])
    a2 = box(ax, xa, a1[1] - 0.035, "Two active-comparator comparisons",
             ["new users with hypertension:", "lisinopril vs HCTZ, amlodipine vs HCTZ"])
    a3 = box(ax, xa, a2[1] - 0.035, "Negative and positive controls",
             ["Test bed 1: real outcomes without a", "causal path; events injected at RR 1.5, 2, 4",
              "Test bed 2: simulated events confounded", "by recorded s and unrecorded u;",
              "validity gate G0b, Monte Carlo check"])
    a4 = box(ax, xa, a3[1] - 0.035, "Truth store",
             ["true HR of every control,", "coefficients and latent u;", "test bed 2: kept off the agent host"],
             dashed=True, fill="#fdeeee", edge=TRUTH)

    # B: agent execution
    b1 = box(ax, xb, 0.895, "Task and database",
             ["plain-language question naming drugs,", "indication and outcome; no recipe"])
    b2 = box(ax, xb, b1[1] - 0.035, "Code agent",
             ["Qwen2.5-Coder-14B, 4-bit AWQ, vLLM", "one Python block per turn,",
              "≤ 10 turns + forced final answer", "temperature 0.7, own seed per run"])
    b3 = box(ax, xb, b2[1] - 0.075, "Python worker",
             ["read-only database connection", "helpers: get_new_users, get_outcomes,",
              "fit_cox; test bed 2: audit hook refuses", "file, process and socket access"])
    b4 = box(ax, xb, b3[1] - 0.035, "Run output",
             ["HR and 95 % CI as JSON + transcript", "10 runs per negative, 5 per positive control",
              "700 runs (test bed 1), 740 (test bed 2)"])

    # C: analysis and evaluation
    c1 = box(ax, xc, 0.895, "Reference pipeline",
             ["same database, fixed design:", "L1 propensity score, 1:1 matching,", "Cox model, paired robust variance"])
    c2 = box(ax, xc, c1[1] - 0.035, "Grounding and structure checks",
             ["HR and both bounds must appear in", "the run's own printed output;", "duplicated cohorts flagged"])
    c3 = box(ax, xc, c2[1] - 0.035, "Empirical calibration",
             ["null distribution and systematic-error", "model, leave-one-outcome-out"])
    c4 = box(ax, xc, c3[1] - 0.035, "Operating characteristics",
             ["type I error, coverage, power vs truth;", "run and outcome level, cluster bootstrap"])
    c5 = box(ax, xc, c4[1] - 0.035, "Exploratory stress test",
             ["events re-drawn 20 times, 4 scenarios"])

    # within-lane flow
    for p, q in ((a1, a2), (a2, a3), (b1, b2), (b3, b4), (c2, c3), (c3, c4)):
        path(ax, [(mid(p), p[1]), (mid(q), q[3])])
    path(ax, [(mid(a3), a3[1]), (mid(a4), a4[3])], color=TRUTH, dashed=True)
    path(ax, [(mid(c5), c5[3]), (mid(c4), c4[1])])
    # agent <-> worker loop
    path(ax, [(mid(b2) - 0.06, b2[1]), (mid(b3) - 0.06, b3[3])])
    path(ax, [(mid(b3) + 0.06, b3[3]), (mid(b2) + 0.06, b2[1])])
    label(ax, mid(b2) - 0.06, (b2[1] + b3[3]) / 2, "code")
    label(ax, mid(b2) + 0.06, (b2[1] + b3[3]) / 2, "output")

    # across lanes, through the gutters
    g1 = (a3[2] + b1[0]) / 2
    g2 = (b4[2] + c2[0]) / 2
    path(ax, [(a3[2], ymid(a3)), (g1, ymid(a3)), (g1, ymid(b1)), (b1[0], ymid(b1))])
    label(ax, g1, (ymid(a3) + ymid(b1)) / 2, "tasks and database", rotation=90)
    path(ax, [(b4[2], ymid(b4)), (g2, ymid(b4)), (g2, ymid(c2)), (c2[0], ymid(c2))])
    label(ax, g2, (ymid(b4) + ymid(c2)) / 2, "all runs", rotation=90)

    # reference estimates bypass the grounding check along the right margin
    xr = c1[2] + 0.010
    path(ax, [(c1[2], ymid(c1)), (xr, ymid(c1)), (xr, ymid(c3)), (c3[2], ymid(c3))])

    # true effects reach the evaluation only, along the bottom corridor
    yb = 0.028
    path(ax, [(mid(a4), a4[1]), (mid(a4), yb), (xr, yb), (xr, ymid(c4)), (c4[2], ymid(c4))],
         color=TRUTH, dashed=True)
    label(ax, 0.5, yb, "true effects, used only in evaluation", color=TRUTH)

    out = Path(out_dir)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig0_overview.{ext}", dpi=300)
    print("wrote", out / "fig0_overview.png")


if __name__ == "__main__":
    main(sys.argv[1])
