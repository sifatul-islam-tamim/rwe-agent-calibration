#!/usr/bin/env bash
# Build the Kaggle job for one row of execution/runs.csv.
# Usage (from the repository root): bash execution/make_job.sh JOB
# Writes execution/build/<kaggle_mode>/run.py and kernel-metadata.json. The job script embeds the
# runner version listed for that row (and src/helpers_f1.py when helpers are used), so the job
# carries the exact code it runs.
set -e
cd "$(dirname "$0")/.."
python - "$1" <<'PY'
import base64, csv, sys
from pathlib import Path

job = sys.argv[1]
row = next(r for r in csv.DictReader(open("execution/runs.csv", encoding="utf-8")) if r["job"] == job)


def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


src = Path(f"execution/jobs/{job}.py").read_text(encoding="utf-8").replace("@@RUNNER@@", b64(row["runner"]))
if "@@HELPERS@@" in src:
    src = src.replace("@@HELPERS@@", b64("src/helpers_f1.py"))
out = Path("execution/build") / row["kaggle_mode"]
out.mkdir(parents=True, exist_ok=True)
(out / "run.py").write_text(src, encoding="utf-8")
meta = Path("execution/kernel-metadata.json").read_text(encoding="utf-8")
(out / "kernel-metadata.json").write_text(meta.replace("@@MODE@@", row["kaggle_mode"]).replace("@@DATA@@", row["dataset"]),
                                          encoding="utf-8")
print("wrote", out)
PY
