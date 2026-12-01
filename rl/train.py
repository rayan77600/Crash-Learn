"""train.py — train a driver with Stable-Baselines3, export it and evaluate it.

usage:
  python train.py --name E00_baseline --timesteps 1000000
  python train.py --name E02_no_smooth --set env.w_steer_rate=0
  python train.py --name H01_lr1e-4  --set ppo.learning_rate=1e-4

Everything a run produces lands in runs/<name>/:
  config.json      full config (env + algo hyper-parameters)
  progress.csv     SB3 training log (losses, rewards, custom episode stats)
  tb/              TensorBoard logs
  model.zip        SB3 checkpoint (actor + critic + optimiser)
  submission/      agent.py + model.onnx  (tournament format)
  eval.json        evaluation through agent_loader on train + held-out tracks
  curves.png       training curves
"""
import argparse
import ast
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
ROOT = os.path.dirname(_HERE)

from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize  # noqa: E402

from env import DEFAULT_ENV_CFG, RaceEnv  # noqa: E402

DEFAULT_PPO = dict(learning_rate=3e-4, n_steps=512, batch_size=256, n_epochs=10, gamma=0.99,
                   gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, vf_coef=0.5, max_grad_norm=0.5,
                   net_arch=[256, 256], log_std_init=-0.5)
DEFAULT_SAC = dict(learning_rate=3e-4, buffer_size=300_000, batch_size=256, gamma=0.99, tau=0.005,
                   learning_starts=5000, train_freq=1, gradient_steps=1, net_arch=[256, 256])


def make_env(cfg, map_name, seed):
    def _f():
        return RaceEnv(cfg, map_name=map_name, seed=seed)
    return _f


class StatsCallback(BaseCallback):
    """Logs our own episode statistics (progress in laps, crash rate, steering jerk)."""

    def __init__(self):
        super().__init__()
        self.buf = []

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode_stats" in info:
                self.buf.append(info["episode_stats"])
        if len(self.buf) >= 16:
            for k in self.buf[0]:
                self.logger.record(f"race/{k}", float(np.mean([b[k] for b in self.buf])))
            self.buf = []
        return True


def plot_curves(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import csv
    rows = list(csv.DictReader(open(os.path.join(run_dir, "progress.csv"))))
    keys = ["rollout/ep_rew_mean", "race/laps_frac", "race/crashed", "race/steer_jerk",
            "train/value_loss", "train/policy_gradient_loss", "train/entropy_loss", "train/approx_kl",
            "train/actor_loss", "train/critic_loss", "train/ent_coef"]
    keys = [k for k in keys if rows and k in rows[0] and any(r[k] for r in rows)]
    fig, axes = plt.subplots(int(np.ceil(len(keys) / 3)), 3, figsize=(14, 3.2 * int(np.ceil(len(keys) / 3))))
    for ax, k in zip(np.ravel(axes), keys):
        xs = [float(r["time/total_timesteps"]) for r in rows if r[k]]
        ys = [float(r[k]) for r in rows if r[k]]
        ax.plot(xs, ys)
        ax.set_title(k, fontsize=9)
        ax.grid(alpha=.3)
    for ax in np.ravel(axes)[len(keys):]:
        ax.axis("off")
    fig.suptitle(os.path.basename(run_dir))
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "curves.png"), dpi=80)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--algo", default="ppo", choices=["ppo", "sac"])
    ap.add_argument("--timesteps", type=int, default=1_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--set", nargs="*", default=[], help="overrides: env.key=val / algo.key=val")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    env_cfg = dict(DEFAULT_ENV_CFG)
    algo_cfg = dict(DEFAULT_PPO if a.algo == "ppo" else DEFAULT_SAC)
    for s in a.set:
        k, v = s.split("=", 1)
        scope, key = k.split(".", 1)
        try:
            v = ast.literal_eval(v)
        except Exception:
            pass
        (env_cfg if scope == "env" else algo_cfg)[key] = v

    run_dir = os.path.join(ROOT, os.environ.get("RUNS_DIR", "runs"), a.name)
    os.makedirs(run_dir, exist_ok=True)
    cfg = {"name": a.name, "algo": a.algo, "timesteps": a.timesteps, "n_envs": a.n_envs,
           "seed": a.seed, "env": env_cfg, "algo_cfg": algo_cfg, "notes": a.notes}
    json.dump(cfg, open(os.path.join(run_dir, "config.json"), "w"), indent=1)

    maps = env_cfg["maps"]
    venv = SubprocVecEnv([make_env(env_cfg, maps[i % len(maps)], a.seed * 100 + i) for i in range(a.n_envs)],
                         start_method="spawn")
    venv = VecMonitor(venv)
    # Reward normalisation only (training-side): keeps value targets ~unit scale.
    # Observations are NOT normalised here because features.py already scales them,
    # so agent.py needs no running statistics.
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=algo_cfg["gamma"])

    ac = dict(algo_cfg)
    arch = ac.pop("net_arch")
    if a.algo == "ppo":
        pk = dict(net_arch=dict(pi=arch, vf=arch), log_std_init=ac.pop("log_std_init"),
                  activation_fn=torch.nn.Tanh)
        model = PPO("MlpPolicy", venv, policy_kwargs=pk, seed=a.seed, device="cpu", verbose=0, **ac)
    else:
        pk = dict(net_arch=arch, activation_fn=torch.nn.ReLU)
        model = SAC("MlpPolicy", venv, policy_kwargs=pk, seed=a.seed, device="cpu", verbose=0, **ac)
    model.set_logger(configure(run_dir, ["csv", "tensorboard"]))
    # also keep a parameter count for the study note
    n_params = {name: int(sum(p.numel() for p in mod.parameters()))
                for name, mod in model.policy.named_children()}
    json.dump(n_params, open(os.path.join(run_dir, "param_counts.json"), "w"), indent=1)

    t0 = time.time()
    model.learn(total_timesteps=a.timesteps, callback=StatsCallback(), progress_bar=False)
    train_min = (time.time() - t0) / 60
    model.save(os.path.join(run_dir, "model.zip"))
    venv.close()

    from export import export
    sub = os.path.join(run_dir, "submission")
    _, err = export(model, env_cfg, sub, a.algo)

    from evaluate import evaluate, summarize
    rows = evaluate(sub)
    summary = summarize(rows)
    json.dump({"rows": rows, "summary": summary, "train_minutes": train_min, "onnx_parity_err": err},
              open(os.path.join(run_dir, "eval.json"), "w"), indent=1)
    try:
        plot_curves(run_dir)
    except Exception as e:  # plotting must never kill a run
        print("plot failed:", e)
    print(json.dumps({"name": a.name, "train_minutes": round(train_min, 1), **summary["all"]}))


if __name__ == "__main__":
    main()
