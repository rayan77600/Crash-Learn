"""compare_drivers.py — solo time-trial comparison of several submission folders
(same races, same weather, loaded through the official agent_loader).

usage: python rl/compare_drivers.py submission/driver1 submission/driver2 ... [--maps A B ...]
writes compare_drivers.md (table) next to the repo root.
"""
import argparse, json, os, sys
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from evaluate import race, validate_and_load_agent  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("subs", nargs="+")
ap.add_argument("--maps", nargs="*", default=["example", "Spielberg", "Monza", "Catalunya", "Silverstone",
                                               "Oschersleben", "Montreal", "IMS"])
ap.add_argument("--out", default=os.path.join(os.path.dirname(_HERE), "compare_drivers.md"))
a = ap.parse_args()
conds = ["dry", "rain", "mixed"]
res = {}
for s in a.subs:
    name = os.path.basename(os.path.normpath(s))
    rows = []
    for m in a.maps:
        _, agent = validate_and_load_agent(s)          # fresh agent per race (no carried-over memory)
        for c in conds:
            r = race(agent, m, c)
            rows.append(r)
            print(f"{name:8s} {m:13s} {c:5s} {r['status']:7s} laps={min(r['laps_done'],3):.2f} t={r['race_time_s']}", flush=True)
    res[name] = rows
L = ["| driver | finished /%d | mean laps /3 | finished dry | finished rain | finished mixed | mean 3-lap time when finished (s) |\n" % (len(a.maps) * 3),
     "|---|---|---|---|---|---|---|\n"]
for n, rows in res.items():
    f = lambda rs: f"{sum(r['status']=='FINISH' for r in rs)}/{len(rs)}"
    t = [r["race_time_s"] for r in rows if r["race_time_s"]]
    L.append(f"| {n} | {f(rows)} | {np.mean([min(r['laps_done'],3) for r in rows]):.2f} | "
             + " | ".join(f([r for r in rows if r['condition']==c]) for c in conds)
             + f" | {np.mean(t):.1f} |\n" if t else f" | – |\n")
L.append("\nPer track (laps completed /3, dry · rain · mixed):\n\n| track | " + " | ".join(res) + " |\n|---|" + "---|" * len(res) + "\n")
for m in a.maps:
    cells = []
    for n, rows in res.items():
        rr = [r for r in rows if r["map"] == m]
        cells.append(" · ".join(f"{min(r['laps_done'],3):.1f}" for r in rr))
    L.append(f"| {m} | " + " | ".join(cells) + " |\n")
open(a.out, "w").writelines(L)
print("".join(L))
