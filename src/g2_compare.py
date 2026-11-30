import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from calibration import fit_null, calibrate_p, fit_systematic_error_model, calibrate_ci
par = pd.read_csv("results/gate_g2/g2_params.csv").set_index("name")["value"]
s = pd.read_csv("results/gate_g2/g2_sccs.csv")
nc = s[s["gt"] == 0]
null = fit_null(nc.logRr, nc.seLogRr)
p = calibrate_p(null, s.logRr, s.seLogRr)
sim = pd.read_csv("results/gate_g2/g2_sim.csv")
model = fit_systematic_error_model(sim.logRr, sim.seLogRr, sim.trueLogRr)
est, lb, ub, _ = calibrate_ci(sim.logRr, sim.seLogRr, model)
r_model = par[["meanIntercept", "meanSlope", "sdIntercept", "sdSlope"]].values
diffs = {
  "null_mean": abs(null[0] - par["nullMean"]), "null_sd": abs(null[1] - par["nullSd"]),
  "calibrated_p_max": float(np.nanmax(np.abs(p - s.p))),
  "error_model_params_max": float(np.max(np.abs(np.array(model) - r_model))),
  "ci_lb_max": float(np.nanmax(np.abs(lb - sim.calLb))), "ci_ub_max": float(np.nanmax(np.abs(ub - sim.calUb))),
}
print("python null", null, "R null", par["nullMean"], par["nullSd"])
print("python model", np.round(model, 5), "R model", np.round(r_model, 5))
for k, v in diffs.items(): print(f"{k:24s} {v:.2e}")
core = max(diffs["null_mean"], diffs["null_sd"], diffs["calibrated_p_max"])
print("G2 (null fit + calibrated p) PASS" if core <= 1e-3 else "G2 FAIL", f"max={core:.2e}")
