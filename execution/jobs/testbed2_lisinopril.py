# Kaggle job: build a Python 3.11 venv with vLLM 0.7.3 (T4-compatible), run the RWE agent on a task file.
import os, subprocess, sys, glob, shutil, base64
MODE = "v2-lis"
RUNNER_B64 = "@@RUNNER@@"
HELPERS_B64 = "@@HELPERS@@"
TASKS = "lis"
DATA = glob.glob("/kaggle/input/**/rwe_agent.duckdb", recursive=True)[0]
D = os.path.dirname(DATA)
def sh(c):
    print("+", c[:300], flush=True); r = subprocess.run(c, shell=True, executable="/bin/bash"); assert r.returncode == 0, c[:300]
os.makedirs("/kaggle/tmp", exist_ok=True)
open("/kaggle/tmp/agent_runner.py", "wb").write(base64.b64decode(RUNNER_B64))
HELP = ""
if HELPERS_B64:
    open("/kaggle/tmp/helpers_f1.py", "wb").write(base64.b64decode(HELPERS_B64)); HELP = "--helpers /kaggle/tmp/helpers_f1.py"
sh("pip install -q uv")
sh("uv venv -q -p 3.11 /kaggle/tmp/venv")
PY = "/kaggle/tmp/venv/bin/python"
sh(f"uv pip install -q -p {PY} 'vllm==0.7.3' setuptools wheel 'duckdb==2.0.0' 'transformers==4.48.3' 'lifelines==0.30.0' 'statsmodels==0.14.4' 'scikit-learn==1.5.2' 'pandas==2.2.3' 'numpy<2.1' 'scipy==1.14.1'")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
shutil.copy(DATA, "/kaggle/tmp/rwe_agent.duckdb")
tasks = os.path.join(D, f"tasks_{TASKS}.jsonl")
out = f"/kaggle/working/out_{MODE}"
os.makedirs(out, exist_ok=True)
prev = glob.glob(f"/kaggle/input/**/rwe-agent-resume-{MODE}/results.jsonl", recursive=True)
for f in prev:  # resume support: copy earlier partial results
    for n in ("results.jsonl", "transcripts.jsonl"):
        src = os.path.join(os.path.dirname(f), n)
        if os.path.exists(src): shutil.copy(src, os.path.join(out, n))
sh(f"set -o pipefail; PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True {PY} /kaggle/tmp/agent_runner.py --db /kaggle/tmp/rwe_agent.duckdb --tasks {tasks} --out {out} "
   f"--sandbox /kaggle/tmp/sandbox --deny /kaggle/input,/kaggle/working {HELP} --model Qwen/Qwen2.5-Coder-14B-Instruct-AWQ --tp 2 --concurrency 16 --max-hours 5 --max-model-len 16384 2>&1 | grep -v -E 'it/s|Processed prompts|INFO'")
print("DONE", sum(1 for _ in open(f"{out}/results.jsonl")))
