"""test_parity.py — proves env.py (training) and agent.py (tournament) build the SAME
network input at every step. If they drifted, the policy would silently degrade.

usage: python test_parity.py runs/<name>/submission [path/to/config.json]
"""
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from env import RaceEnv, _load_sim_module  # noqa: E402

es = _load_sim_module("env_simulation")
loader = _load_sim_module("agent_loader")


def main(sub, cfg_path=None):
    cfg_path = cfg_path or os.path.join(os.path.dirname(os.path.abspath(sub)), "config.json")
    cfg = json.load(open(cfg_path))["env"]
    env = RaceEnv(cfg, map_name="Spielberg", seed=1)
    _, agent = loader.validate_and_load_agent(sub)
    seen = {}
    real_run = agent.model.run

    def spy(outs, feeds):
        seen["x"] = list(feeds.values())[0][0]
        return real_run(outs, feeds)

    agent.model.run = spy
    obs_env, _ = env.reset()
    agent.last_step = None
    worst = 0.0
    for t in range(500):
        agent.predict(es.get_obs(0), es.get_step_info())
        worst = max(worst, float(np.abs(seen["x"] - obs_env).max()))
        obs_env, r, term, trunc, _ = env.step(agent.prev_action)
        if term or trunc:
            break
    print(f"steps checked: {t + 1}, max |x_agent - x_env| = {worst:.2e}")
    assert worst < 1e-6, "train/serve preprocessing drift!"
    print("PARITY OK")


if __name__ == "__main__":
    main(*sys.argv[1:3])
