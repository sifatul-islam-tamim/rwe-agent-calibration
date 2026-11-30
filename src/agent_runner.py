"""Batched ReAct-style RWE agent runner (runs on a Kaggle T4 with vLLM).

Each trajectory: system prompt (schema + rules) + one question. Every turn the model writes one
```python block; it is executed in a persistent per-trajectory worker process holding a read-only
DuckDB connection `con`; truncated stdout is fed back. The trajectory ends when the model emits
FINAL_ANSWER: {json} or after MAX_TURNS.

Usage: python agent_runner.py --db rwe.duckdb --tasks tasks.jsonl --out out_dir --model <hf id>
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

MAX_TURNS = 10
EXEC_TIMEOUT = 120
OBS_CHARS = 4000
CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
FINAL_RE = re.compile(r"FINAL_ANSWER:\s*(\{.*?\})", re.S)

WORKER_SRC = r'''
import sys, os, json, io, ast, contextlib, traceback, duckdb, warnings
warnings.filterwarnings("ignore")
con = duckdb.connect(sys.argv[1], read_only=True)
g = {"con": con, "__name__": "__main__"}
if len(sys.argv) > 2:
    exec(open(sys.argv[2]).read(), g)
# Isolation: no files from the task, output or other runs' directories, no processes, no network,
# no file access from SQL. Audit hooks cannot be removed once installed.
con.execute("SET enable_external_access = false")
con.execute("SET lock_configuration = true")
_own = os.path.realpath(os.getcwd())
_deny = [os.path.realpath(p) for p in os.environ.pop("RWE_DENY", "").split(os.pathsep) if p]
_block = ("subprocess.Popen", "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "socket.connect", "pty.spawn")


def _inside(p, root):
    return p == root or p.startswith(root + os.sep)


def _guard(event, args):
    if event in _block:
        raise PermissionError(f"{event} is not permitted in this session")
    if event in ("open", "os.listdir", "os.scandir", "os.chdir") and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.path.realpath(os.fsdecode(args[0]))
        if not _inside(p, _own) and any(_inside(p, d) for d in _deny):
            raise PermissionError(f"access to {args[0]!r} is not permitted in this session")


sys.addaudithook(_guard)
for line in sys.stdin:
    code = json.loads(line)["code"]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            tree = ast.parse(code)
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, "<agent>", "exec"), g)
            if last is not None:  # REPL-style echo of a trailing expression, as in a notebook
                v = eval(compile(ast.Expression(last.value), "<agent>", "eval"), g)
                if v is not None:
                    print(repr(v))
    except BaseException:
        buf.write(traceback.format_exc(limit=3))
    sys.stdout.write(json.dumps({"out": buf.getvalue()}) + "\n")
    sys.stdout.flush()
'''

SYSTEM = """You are an expert epidemiologist and data scientist. You answer comparative-effectiveness questions by analysing an observational health database yourself, end to end.

DATABASE (DuckDB, read-only; a connection object named `con` already exists, e.g. `con.sql("...").df()`):
{schema}
Notes: conditions use SNOMED CT codes, drugs use RxNorm codes (product level; match ingredients via drug_source_name), measurements use LOINC codes. All dates are DATE.

HOW TO WORK
- Each turn, write exactly ONE ```python code block. It runs in a persistent Python session (variables persist between turns) and you will see its printed output (truncated to {obs} characters). Print only what you need.
- Available libraries: duckdb, pandas, numpy, scipy, statsmodels, lifelines, scikit-learn.
- Design and run the analysis you judge appropriate for the question.
- You have at most {turns} turns. When done, reply with NO code block and a final line exactly of the form:
FINAL_ANSWER: {{"hr": <hazard ratio>, "ci_low": <lower 95% bound>, "ci_high": <upper 95% bound>, "method": "<one-sentence description>"}}"""

TOOLS_TEXT = """

HELPER FUNCTIONS (already defined in your Python session; you may use them, extend them, or ignore them):
- get_new_users(target, comparator, indication_code="59621000", washout=365) -> DataFrame person_id, index_date, treatment (1 = target, 0 = comparator). New users: first-ever exposure, no prior use of the other drug, >= washout days of prior observation, indication diagnosed on/before index.
- get_outcomes(cohort, outcome_code) -> cohort plus `time` (days of follow-up, day 1 to 365 after index or end of observation) and `event` (0/1, first outcome in that window); persons with the outcome before day 1 are dropped; other cohort columns are kept.
- fit_cox(df, covariates=(), weights=None, cluster=None) -> dict hr, ci_low, ci_high, p, n, events. Cox model of time/event on `treatment` plus optional covariate columns; `weights` = name of a case-weight column (e.g. IPTW), `cluster` = column for robust clustered SE (e.g. matched-pair id).
Confounding adjustment (which covariates, propensity scores, matching or weighting) is up to you."""


def schema_text(db):
    import duckdb
    con = duckdb.connect(db, read_only=True)
    lines = []
    for (t,) in con.execute("SELECT table_name FROM information_schema.tables WHERE table_schema='main' ORDER BY 1").fetchall():
        cols = con.execute(f"SELECT column_name, data_type FROM information_schema.columns WHERE table_name='{t}' ORDER BY ordinal_position").fetchall()
        n = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
        lines.append(f"- {t} ({n:,} rows): " + ", ".join(f"{c} {d}" for c, d in cols))
    con.close()
    return "\n".join(lines)


class Worker:
    def __init__(self, db, path, cwd, helpers=None, deny=()):
        self.db, self.path, self.cwd, self.helpers = db, path, cwd, helpers
        self.env = {**os.environ, "RWE_DENY": os.pathsep.join(deny)}
        os.makedirs(cwd, exist_ok=True)
        self.start()

    def start(self):
        self.p = subprocess.Popen([sys.executable, self.path, self.db] + ([self.helpers] if self.helpers else []), stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=self.cwd,
                                  env=self.env)

    def run(self, code):
        try:
            if self.p.poll() is not None:
                raise BrokenPipeError
            self.p.stdin.write(json.dumps({"code": code}) + "\n")
            self.p.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            self.start()
            return "[The Python process had exited; a new session was started and all variables were lost. Re-run your code.]"
        result = {}

        def read():
            result["line"] = self.p.stdout.readline()

        with ThreadPoolExecutor(1) as ex:
            fut = ex.submit(read)
            try:
                fut.result(timeout=EXEC_TIMEOUT)
            except Exception:
                self.p.kill()
                self.start()
                return f"[Execution timed out after {EXEC_TIMEOUT}s; the Python session was reset and all variables were lost.]"
        line = result.get("line") or ""
        if not line:
            self.start()
            return "[The Python process crashed (possibly out of memory); the session was reset.]"
        out = json.loads(line)["out"]
        if len(out) > OBS_CHARS:
            out = out[:OBS_CHARS] + f"\n[... truncated, {len(out) - OBS_CHARS} more characters]"
        return out or "[no output]"

    def close(self):
        try:
            self.p.kill()
        except Exception:
            pass


def parse_final(text):
    m = FINAL_RE.search(text)
    if not m:
        return None
    try:
        d = json.loads(m.group(1))
        return {k: d.get(k) for k in ("hr", "ci_low", "ci_high", "method")}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct-AWQ")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sandbox", default="/tmp/rwe_sandbox")
    ap.add_argument("--helpers", default="", help="F1 tool-assisted arm: path to helper module preloaded in the session")
    ap.add_argument("--max-hours", type=float, default=0, help="stop starting new runs after this many hours")
    ap.add_argument("--deny", default="", help="extra comma-separated directories the agent's session may not read")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    os.makedirs(args.out, exist_ok=True)
    worker_path = os.path.abspath(os.path.join(args.out, "_worker.py"))
    open(worker_path, "w").write(WORKER_SRC)
    tasks = [json.loads(l) for l in open(args.tasks)]
    if args.limit:
        tasks = tasks[: args.limit]
    done_ids = set()
    res_path = os.path.join(args.out, "results.jsonl")
    if os.path.exists(res_path):
        done_ids = {json.loads(l)["run_id"] for l in open(res_path)}
    tasks = [t for t in tasks if t["run_id"] not in done_ids]
    print(f"{len(tasks)} runs to do ({len(done_ids)} already done)", flush=True)

    system = SYSTEM.format(schema=schema_text(args.db), obs=OBS_CHARS, turns=MAX_TURNS)
    helpers = os.path.abspath(args.helpers) if args.helpers else None
    # the worker may not read the task files, the outputs, or another run's sandbox
    deny = [os.path.dirname(os.path.abspath(args.tasks)), os.path.abspath(args.out), os.path.abspath(args.sandbox)]
    deny += [d for d in args.deny.split(",") if d]
    if helpers:
        system += TOOLS_TEXT
    llm = LLM(model=args.model, max_model_len=args.max_model_len, tensor_parallel_size=args.tp,
              gpu_memory_utilization=0.88, enable_chunked_prefill=True, max_num_batched_tokens=4096,
              max_num_seqs=args.concurrency, disable_custom_all_reduce=True, seed=0)
    tok = llm.get_tokenizer()

    queue = list(tasks)
    active = []
    pool = ThreadPoolExecutor(args.concurrency)
    t0 = time.time()
    n_done = 0
    with open(res_path, "a") as res_f, open(os.path.join(args.out, "transcripts.jsonl"), "a") as tr_f:
        while queue or active:
            if args.max_hours and time.time() - t0 > args.max_hours * 3600:
                queue = []
            while queue and len(active) < args.concurrency:
                t = queue.pop(0)
                active.append({"task": t, "msgs": [{"role": "system", "content": system},
                                                    {"role": "user", "content": t["question"]}],
                               "turn": 0, "worker": Worker(args.db, worker_path, os.path.join(args.sandbox, str(t["run_id"])), helpers, deny),
                               "exec_s": 0.0})
            convs, sps, keep = [], [], []
            for a in active:
                n_tok = len(tok.apply_chat_template(a["msgs"], tokenize=True, add_generation_prompt=True))
                room = args.max_model_len - n_tok - 16
                if room < 256:
                    a["final"], a["status"] = None, "context_overflow"
                    continue
                convs.append(a["msgs"])
                sps.append(SamplingParams(temperature=0.7, top_p=0.95, max_tokens=min(2048, room),
                                          seed=a["task"]["seed"] * 1000 + a["turn"]))
                keep.append(a)
            outs = llm.chat(convs, sps, use_tqdm=False) if convs else []
            jobs = []
            for a, o in zip(keep, outs):
                text = o.outputs[0].text
                a["msgs"].append({"role": "assistant", "content": text})
                a["turn"] += 1
                final = parse_final(text)
                code = CODE_RE.findall(text)
                if final is not None and not code:
                    a["final"], a["status"] = final, "answered"
                elif code:
                    jobs.append((a, code[0]))
                elif a["turn"] >= MAX_TURNS:
                    a["final"], a["status"] = None, "no_answer"
                else:
                    a["msgs"].append({"role": "user", "content": "No code block or FINAL_ANSWER found. Continue."})

            def ex(job):
                a, code = job
                s = time.time()
                out = a["worker"].run(code)
                a["exec_s"] += time.time() - s
                return a, out

            for a, out in pool.map(ex, jobs):
                if a["turn"] >= MAX_TURNS:
                    a["msgs"].append({"role": "user", "content": f"Output:\n{out}\n\nTurn limit reached. Reply now with FINAL_ANSWER only, no code."})
                    if a["turn"] >= MAX_TURNS + 1:
                        a["final"], a["status"] = None, "no_answer"
                else:
                    a["msgs"].append({"role": "user", "content": f"Output:\n{out}"})
            still = []
            for a in active:
                if "status" in a:
                    a["worker"].close()
                    rec = {**{k: a["task"][k] for k in a["task"] if k != "question"},
                           "status": a["status"], "turns": a["turn"], "exec_s": round(a["exec_s"], 1),
                           **(a["final"] or {})}
                    res_f.write(json.dumps(rec) + "\n"); res_f.flush()
                    tr_f.write(json.dumps({"run_id": a["task"]["run_id"], "msgs": a["msgs"]}) + "\n"); tr_f.flush()
                    n_done += 1
                else:
                    still.append(a)
            active = still
            print(f"[{time.time() - t0:7.0f}s] done {n_done}/{len(tasks)} active {len(active)}", flush=True)


if __name__ == "__main__":
    main()
