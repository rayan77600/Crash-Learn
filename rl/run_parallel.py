"""run_parallel.py — run the remaining experiment grid with N runs at once.
Reads the `run NAME "notes" args...` lines of run_experiments.sh; a run is skipped if
runs/<NAME>/ already exists (finished or currently being trained by another process).
usage: python run_parallel.py --workers 2
"""
import argparse, os, re, shlex, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(os.path.dirname(HERE), "runs")
ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--timesteps", default="3000000")
a = ap.parse_args()
jobs = []
for line in open(os.path.join(HERE, "run_experiments.sh")):
    if line.startswith("run ") and not line.startswith("run ()"):
        p = shlex.split(line)[1:]
        jobs.append((p[0], p[1], p[2:]))
def go(job):
    name, notes, extra = job
    try:
        os.makedirs(os.path.join(RUNS, name))          # atomic "lock"
    except FileExistsError:
        return f"skip {name}"
    t = time.strftime("%H:%M")
    cmd = [sys.executable, "train.py", "--name", name, "--timesteps", a.timesteps, "--n-envs", "8", "--notes", notes] + extra
    with open(os.path.join(RUNS, "logs", name + ".log"), "w") as log:
        subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    return f"{name} started {t} done {time.strftime('%H:%M')}"
with ThreadPoolExecutor(a.workers) as ex:
    for r in ex.map(go, jobs):
        print(r, flush=True)
print("ALL DONE", time.strftime("%H:%M"), flush=True)
