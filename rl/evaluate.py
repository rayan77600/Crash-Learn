"""evaluate.py — race an exported submission the way the tournament does.

The agent is loaded with simulation/agent_loader.py (same validation as the tournament),
starts from the official grid pose, and races until 3 laps are done, it is DNF, or the
step budget runs out. Collisions do NOT end the race here (tournament rules).

Conditions:
  dry   : friction 1.0, LiDAR noise 0.001
  rain  : friction 0.7, LiDAR noise 0.1
  mixed : weather re-drawn every 5-15 s inside the race (both ranges)

usage: python evaluate.py runs/<name>/submission [--maps A B ...] [--out results.json]
"""
import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SIM_DIR = os.path.join(os.path.dirname(_HERE), "simulation")
if not os.path.isfile(os.path.join(_SIM_DIR, "env_simulation.py")):
    _SIM_DIR = os.path.dirname(_HERE)   # team repo: simulator at the repo root
sys.path.insert(0, _HERE)
from env import _load_sim_module  # noqa: E402
es = _load_sim_module("env_simulation")
validate_and_load_agent = _load_sim_module("agent_loader").validate_and_load_agent

TRAIN_MAPS = ["Spielberg", "Monza", "Catalunya", "Silverstone"]
HELDOUT_MAPS = ["Oschersleben"]


def set_weather(friction, noise):
    sim = es._sim_instance
    p = dict(es._PARAMS)
    p["mu"] = float(friction)
    sim._sim.update_params(p, agent_idx=-1)
    sim._friction = float(friction)
    es._LIDAR_NOISE = float(noise)


def race(agent, map_name, condition, max_steps=6000, seed=0):
    rng = np.random.default_rng(seed)
    es.set_map(map_name, num_cars=1)
    es.reset(num_cars=1)
    if condition == "dry":
        set_weather(1.0, 0.001)
    elif condition == "rain":
        set_weather(0.7, 0.1)
    countdown = int(rng.integers(100, 300))
    if condition == "mixed":
        set_weather(rng.uniform(0.7, 1.0), rng.uniform(0.001, 0.1))
    obs, info = es.get_obs(0), es.get_step_info()
    wall_steps, steer_prev, jerk, speeds = 0, None, 0.0, []
    for t in range(max_steps):
        speed, steer = agent.predict(obs, info)
        es.apply_action(0, speed, steer)
        es.simulation_step()
        if condition == "mixed":
            countdown -= 1
            if countdown <= 0:
                set_weather(rng.uniform(0.7, 1.0), rng.uniform(0.001, 0.1))
                countdown = int(rng.integers(100, 300))
        obs, info = es.get_obs(0), es.get_step_info()
        wall_steps += int(info["collisions"]["wall"][0])
        if steer_prev is not None:
            jerk += abs(steer - steer_prev)
        steer_prev = steer
        speeds.append(obs["velocity"])
        if info["agent_status"][0] != 1:
            break
    status = {0: "DNF", 1: "TIMEOUT", 2: "FINISH"}[int(info["agent_status"][0])]
    sim = es._sim_instance
    laps = info["lap_times"][0]
    return {
        "map": map_name, "condition": condition, "status": status,
        "laps_done": float(sim._cum[0]),                 # fractional laps (progress)
        "race_time_s": info["time_elapsed"] if status == "FINISH" else None,
        "best_lap_s": min(laps) if laps else None,
        "wall_steps": wall_steps,
        "mean_speed": float(np.mean(speeds)) if speeds else 0.0,
        "steer_jerk_rad_per_step": jerk / max(len(speeds) - 1, 1),
        "steps": t + 1,
    }


def evaluate(sub_dir, maps=None, conditions=("dry", "rain", "mixed")):
    maps = maps or TRAIN_MAPS + HELDOUT_MAPS
    _, agent = validate_and_load_agent(sub_dir)
    rows = []
    for m in maps:
        for c in conditions:
            r = race(agent, m, c)
            r["heldout"] = m in HELDOUT_MAPS
            rows.append(r)
    return rows


def summarize(rows):
    def agg(rs):
        return {
            "finish_rate": float(np.mean([r["status"] == "FINISH" for r in rs])),
            "mean_laps": float(np.mean([min(r["laps_done"], 3.0) for r in rs])),
            "mean_race_time_s": (float(np.mean([r["race_time_s"] for r in rs if r["race_time_s"]]))
                                 if any(r["race_time_s"] for r in rs) else None),
            "mean_jerk": float(np.mean([r["steer_jerk_rad_per_step"] for r in rs])),
            "mean_speed": float(np.mean([r["mean_speed"] for r in rs])),
        }
    out = {"all": agg(rows),
           "train_maps": agg([r for r in rows if not r["heldout"]]),
           "heldout": agg([r for r in rows if r["heldout"]]) if any(r["heldout"] for r in rows) else None}
    for c in ("dry", "rain", "mixed"):
        rs = [r for r in rows if r["condition"] == c]
        if rs:
            out[c] = agg(rs)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--maps", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = evaluate(a.submission, a.maps)
    for r in rows:
        print(f"{r['map']:13s} {r['condition']:5s} {r['status']:7s} laps={r['laps_done']:.2f} "
              f"time={r['race_time_s']} best_lap={r['best_lap_s']} v={r['mean_speed']:.2f} "
              f"jerk={r['steer_jerk_rad_per_step']:.4f} wall={r['wall_steps']}")
    s = summarize(rows)
    print(json.dumps(s, indent=1))
    if a.out:
        json.dump({"rows": rows, "summary": s}, open(a.out, "w"), indent=1)
