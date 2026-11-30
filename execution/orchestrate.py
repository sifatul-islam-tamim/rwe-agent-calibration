"""Run agent kernels to completion in resumable chunks (Kaggle stops each chunk after --max-hours).

Usage (from execution/, KAGGLE_CONFIG_DIR set): python orchestrate.py START_UTC N_TASKS MODE [MODE ...]
  START_UTC  e.g. 2026-11-14T00:10 (first push is not made before this time)
  N_TASKS    runs per kernel (a mode is finished when its results.jsonl has this many lines)
For each MODE the job folder build/MODE/ must exist (make_job.sh). After a chunk completes, its output is
saved to runs/MODE/chunkN/, published as the private dataset rwe-agent-resume-MODE, and the kernel is pushed
again with that dataset attached; the runner skips completed run_ids. State is kept in runs/state.json.
"""
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time

POLL_S = 600


def kg(*args):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout + r.stderr).strip()


def log(msg):
    line = f"{dt.datetime.utcnow():%Y-%m-%d %H:%M:%S}Z {msg}"
    print(line, flush=True)
    open("runs/orchestrate.log", "a").write(line + "\n")


def lines(path):
    return sum(1 for _ in open(path)) if os.path.exists(path) else 0


def main():
    start, n_tasks, modes = dt.datetime.fromisoformat(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    if os.name == "nt":  # ask Windows not to idle-sleep while this process runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    os.makedirs("runs", exist_ok=True)
    user = json.load(open(f"build/{modes[0]}/kernel-metadata.json"))["id"].split("/")[0]
    st_path = "runs/state.json"
    st = json.load(open(st_path)) if os.path.exists(st_path) else {m: {"chunk": 0, "pushed": False, "done": False} for m in modes}
    while dt.datetime.utcnow() < start:
        time.sleep(60)
    while not all(st[m]["done"] or st[m].get("failed") for m in modes):
        for m in modes:
            s = st[m]
            if s["done"] or s.get("failed"):
                continue
            kid = f"{user}/rwe-agent-{m}"
            if not s["pushed"]:
                meta_p = f"build/{m}/kernel-metadata.json"
                meta = json.load(open(meta_p))
                res = f"{user}/rwe-agent-resume-{m}"
                meta["dataset_sources"] = [d for d in meta["dataset_sources"] if d != res] + ([res] if s["chunk"] > 0 else [])
                json.dump(meta, open(meta_p, "w"), indent=2)
                rc, out = kg("kernels", "push", "-p", f"build/{m}")
                log(f"{m} push chunk {s['chunk'] + 1}: rc={rc} {out.splitlines()[-1] if out else ''}")
                if rc != 0:  # transient CLI failures happen; give up after 6 tries
                    s["push_errors"] = s.get("push_errors", 0) + 1
                    s["failed"] = s["push_errors"] >= 6
                else:
                    s["push_errors"] = 0
                    s["pushed"] = True
                continue
            rc, out = kg("kernels", "status", kid)
            status = out.lower()
            if "running" in status or "queued" in status:
                continue
            if "complete" not in status:
                log(f"{m} chunk {s['chunk'] + 1} ended with: {out}")
                s["failed"] = True
                continue
            s["chunk"] += 1
            d = f"runs/{m}/chunk{s['chunk']}"
            os.makedirs(d, exist_ok=True)
            rc, out = kg("kernels", "output", kid, "-p", d, "-o")
            res_p, tr_p = f"{d}/out_{m}/results.jsonl", f"{d}/out_{m}/transcripts.jsonl"
            n = lines(res_p)
            log(f"{m} chunk {s['chunk']} complete: {n}/{n_tasks} runs (download rc={rc})")
            if n == 0:
                s["failed"] = True
                continue
            if n >= n_tasks:
                s["done"] = True
                continue
            rd = f"resume-{m}"
            os.makedirs(rd, exist_ok=True)
            shutil.copy(res_p, rd)
            shutil.copy(tr_p, rd)
            json.dump({"title": f"rwe-agent-resume-{m}", "id": f"{user}/rwe-agent-resume-{m}",
                       "licenses": [{"name": "CC0-1.0"}]}, open(f"{rd}/dataset-metadata.json", "w"))
            exists = kg("datasets", "status", f"{user}/rwe-agent-resume-{m}")[0] == 0
            rc, out = (kg("datasets", "version", "-p", rd, "-m", f"after chunk {s['chunk']}") if exists
                       else kg("datasets", "create", "-p", rd))
            log(f"{m} resume dataset {'version' if exists else 'create'}: rc={rc}")
            for _ in range(60):
                if "ready" in kg("datasets", "status", f"{user}/rwe-agent-resume-{m}")[1].lower():
                    break
                time.sleep(30)
            s["pushed"] = False
            json.dump(st, open(st_path, "w"), indent=1)
        json.dump(st, open(st_path, "w"), indent=1)
        if not all(st[m]["done"] or st[m].get("failed") for m in modes):
            time.sleep(POLL_S)
    json.dump(st, open(st_path, "w"), indent=1)
    log("finished: " + json.dumps(st))


if __name__ == "__main__":
    main()
