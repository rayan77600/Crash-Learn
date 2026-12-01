"""summarize_runs.py — collect every runs/*/eval.json into one markdown table + a comparison plot.

usage: python summarize_runs.py   -> writes runs/results_table.md and runs/comparison.png
"""
import csv
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, os.environ.get("RUNS_DIR", "runs"))


def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def last_train_stats(run):
    rows = list(csv.DictReader(open(os.path.join(run, "progress.csv"))))
    tail = rows[-10:]

    def m(k):
        v = [float(r[k]) for r in tail if r.get(k)]
        return float(np.mean(v)) if v else None
    return {k: m(k) for k in ["rollout/ep_rew_mean", "race/laps_frac", "race/crashed", "train/std",
                              "train/value_loss", "train/approx_kl", "train/explained_variance"]}


def main():
    out = []
    for run in sorted(glob.glob(os.path.join(RUNS, "*", "eval.json"))):
        d = os.path.dirname(run)
        ev = json.load(open(run))
        cfg = json.load(open(os.path.join(d, "config.json")))
        s = ev["summary"]
        tr = last_train_stats(d)
        out.append(dict(name=cfg["name"], notes=cfg.get("notes", ""), minutes=ev["train_minutes"],
                        train_laps=tr["race/laps_frac"], train_crash=tr["race/crashed"],
                        fin_all=s["all"]["finish_rate"], laps_all=s["all"]["mean_laps"],
                        fin_dry=s["dry"]["finish_rate"], fin_rain=s["rain"]["finish_rate"],
                        fin_mixed=s["mixed"]["finish_rate"],
                        laps_heldout=s["heldout"]["mean_laps"] if s["heldout"] else None,
                        time_dry=s["dry"]["mean_race_time_s"], speed=s["all"]["mean_speed"],
                        jerk=s["all"]["mean_jerk"], std=tr["train/std"]))
    hdr = ("| run | change | train min | train laps/ep | train crash % | finish all (15) | laps all /3 "
           "| finish dry | finish rain | finish mixed | held-out laps /3 | 3-lap time dry (s) | mean v (m/s) "
           "| steer jerk (rad/step) |\n|" + "---|" * 14 + "\n")
    lines = [hdr]
    for r in out:
        lines.append(f"| {r['name']} | {r['notes']} | {r['minutes']:.1f} | {fmt(r['train_laps'])} | "
                     f"{fmt(100 * r['train_crash'] if r['train_crash'] is not None else None, 0)} | "
                     f"{fmt(100 * r['fin_all'], 0)}% | {fmt(r['laps_all'])} | {fmt(100 * r['fin_dry'], 0)}% | "
                     f"{fmt(100 * r['fin_rain'], 0)}% | {fmt(100 * r['fin_mixed'], 0)}% | {fmt(r['laps_heldout'])} | "
                     f"{fmt(r['time_dry'], 1)} | {fmt(r['speed'])} | {fmt(r['jerk'], 4)} |\n")
    open(os.path.join(RUNS, "results_table.md"), "w").writelines(lines)
    print("".join(lines))

    # comparison plot: laps/episode during training for every run
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for run in sorted(glob.glob(os.path.join(RUNS, "*", "progress.csv"))):
        name = os.path.basename(os.path.dirname(run))
        rows = list(csv.DictReader(open(run)))
        xs = np.array([float(r["time/total_timesteps"]) for r in rows if r.get("race/laps_frac")])
        ys = np.array([float(r["race/laps_frac"]) for r in rows if r.get("race/laps_frac")])
        cs = np.array([float(r["race/crashed"]) for r in rows if r.get("race/crashed")])
        if len(ys) > 5:
            k = 5
            ys = np.convolve(ys, np.ones(k) / k, mode="valid")
            cs = np.convolve(cs, np.ones(k) / k, mode="valid")
            xs = xs[k - 1:]
        style = "--" if "baseline" in name else "-"
        ax[0].plot(xs, ys, style, label=name)
        ax[1].plot(xs, cs, style, label=name)
    ax[0].set_title("laps per training episode (smoothed)")
    ax[1].set_title("fraction of training episodes ending in a crash")
    for a in ax:
        a.set_xlabel("environment steps")
        a.grid(alpha=.3)
    ax[1].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(RUNS, "comparison.png"), dpi=90)


if __name__ == "__main__":
    main()
