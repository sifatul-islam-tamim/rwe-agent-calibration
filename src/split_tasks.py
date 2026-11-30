"""Write the per-comparison and pilot task files used on Kaggle from a tasks.jsonl file.

Usage: python src/split_tasks.py data/testbed1/tasks.jsonl execution/datasets/testbed1
Outputs tasks_full.jsonl (a copy), tasks_lis.jsonl and tasks_aml.jsonl (one comparison each, order shuffled with
random.Random(20261113)) and tasks_pilot.jsonl (the first 10 lisinopril negative controls x reps 0-4, run_id and
seed offset by 100000; written only when the tasks carry true_rr, as in v1).
"""
import json
import os
import random
import sys

src, out = sys.argv[1:3]
lines = open(src, encoding="utf-8").read().splitlines()
tasks = [json.loads(l) for l in lines]
os.makedirs(out, exist_ok=True)


def write(name, rows):
    with open(os.path.join(out, name), "w", encoding="utf-8", newline="\r\n") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


with open(os.path.join(out, "tasks_full.jsonl"), "w", encoding="utf-8", newline="\r\n") as f:
    f.writelines(l + "\n" for l in lines)
for name, pair in (("tasks_lis.jsonl", "LIS_vs_HCTZ"), ("tasks_aml.jsonl", "AML_vs_HCTZ")):
    rows = [t for t in tasks if t["pair"] == pair]
    random.Random(20261113).shuffle(rows)
    write(name, rows)
if not all("true_rr" in t for t in tasks):  # v2 task files carry no truth, and v2 has no pilot
    sys.exit(0)
first_ncs = []
for t in tasks:
    if t["pair"] == "LIS_vs_HCTZ" and t["true_rr"] == 1 and t["outcome"] not in first_ncs:
        first_ncs.append(t["outcome"])
first_ncs = first_ncs[:10]
write("tasks_pilot.jsonl", [{**t, "run_id": t["run_id"] + 100000, "seed": t["seed"] + 100000} for t in tasks
                            if t["pair"] == "LIS_vs_HCTZ" and t["outcome"] in first_ncs and t["rep"] < 5])
