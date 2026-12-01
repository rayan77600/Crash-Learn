"""env.py — Gymnasium wrapper around simulation/env_simulation.py (training only).

Decision formalism (POMDP — the agent never sees the full state: no global pose,
no knowledge of the LiDAR noise level, no map):
  * observation : n_stack frames of features.frame_features()  (see features.py)
  * action      : a in [-1, 1]^2  -> (target_speed, steering) via features.action_to_controls
  * reward      : w_progress * metres gained along the centerline
                  - w_steer_rate * |a_steer(t) - a_steer(t-1)|      (smoothness)
                  + w_speed * velocity/10                          (optional speed bonus)
                  - w_time                                         (optional per-step cost)
                  + w_lap on each completed lap
                  - w_crash on wall contact / DNF
  * termination : wall contact (if terminate_on_crash), DNF (stagnation / off-track),
                  race finished (3 laps)
  * truncation  : max_steps decision steps (20 Hz)
Weather domain randomisation: friction in [0.7, 1.0] and LiDAR noise in [0.001, 0.1]
are re-drawn at random moments *inside* each episode.
"""
import math
import os
import sys

import gymnasium as gym
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SIM_DIR = os.path.join(os.path.dirname(_HERE), "simulation")
if not os.path.isfile(os.path.join(_SIM_DIR, "env_simulation.py")):
    _SIM_DIR = os.path.dirname(_HERE)   # team repo: simulator at the repo root
def _load_sim_module(name):
    """Import simulation/<name>.py WITHOUT putting simulation/ on sys.path
    (simulation/gym/ would otherwise shadow the `gym` package that SB3 probes)."""
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(_SIM_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

es = _load_sim_module("env_simulation")
from features import FRAME_DIM, FrameStack, action_to_controls, frame_features  # noqa: E402

DEFAULT_ENV_CFG = dict(
    maps=["Spielberg", "Monza", "Catalunya", "Silverstone"],
    n_stack=3,
    speed_lo=1.0,
    speed_hi=10.0,
    # reward weights
    w_progress=1.0,      # per metre of centerline progress
    w_crash=10.0,        # one-off penalty on wall contact / DNF
    w_steer_rate=0.1,    # per unit of |delta steering action| (action space units, max 2)
    w_speed=0.0,         # per step, times velocity/10
    w_time=0.0,          # per-step constant cost
    w_lap=10.0,          # per completed lap
    terminate_on_crash=True,
    max_steps=2000,      # 100 s
    # weather domain randomisation
    domain_rand=True,
    friction_range=(0.7, 1.0),
    noise_range=(0.001, 0.1),
    weather_change_steps=(60, 400),   # 3 s .. 20 s between changes
    random_start=True,
    start_jitter_lat=0.3,             # m
    start_jitter_yaw=0.15,            # rad
)


class RaceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, map_name=None, seed=0):
        super().__init__()
        self.cfg = dict(DEFAULT_ENV_CFG)
        if cfg:
            self.cfg.update(cfg)
        self.fixed_map = map_name
        self.rng = np.random.default_rng(seed)
        n = int(self.cfg["n_stack"])
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(n * FRAME_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.stack = FrameStack(n)
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.friction = 1.0
        self.noise = 0.001

    # ------------------------------------------------------------------ weather
    def _set_weather(self, friction, noise):
        self.friction, self.noise = float(friction), float(noise)
        sim = es._sim_instance
        p = dict(es._PARAMS)
        p["mu"] = self.friction
        sim._sim.update_params(p, agent_idx=-1)
        sim._friction = self.friction          # exposed as info["friction_current"]
        es._LIDAR_NOISE = self.noise           # read by simulation_step() every step

    def _draw_weather(self):
        c = self.cfg
        if not c["domain_rand"]:
            return 1.0, 0.001
        # Draw each parameter independently; 1/3 of the time keep it at its "dry" extreme
        f = self.rng.uniform(*c["friction_range"]) if self.rng.random() > 0.33 else c["friction_range"][1]
        n = self.rng.uniform(*c["noise_range"]) if self.rng.random() > 0.33 else c["noise_range"][0]
        return f, n

    def _next_weather_countdown(self):
        lo, hi = self.cfg["weather_change_steps"]
        return int(self.rng.integers(lo, hi + 1))

    # ------------------------------------------------------------------ start pose
    def _random_start(self):
        sim = es._sim_instance
        wpts = sim._waypoints
        k = int(self.rng.integers(0, len(wpts) - 2))
        p0, p1 = wpts[k], wpts[k + 1]
        yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        lat = self.rng.uniform(-1, 1) * self.cfg["start_jitter_lat"]
        x = p0[0] - math.sin(yaw) * lat
        y = p0[1] + math.cos(yaw) * lat
        yaw += self.rng.uniform(-1, 1) * self.cfg["start_jitter_yaw"]
        st = sim._sim.agents[0].state
        st[:] = 0.0
        st[0], st[1], st[4] = x, y, yaw
        # re-anchor the per-car odometer on the new pose
        sim._progress_start[0] = sim._compute_progress(x, y)
        sim._rel_prev[0] = 0.0
        sim._cum[0] = 0.0
        sim._progress[0] = 0.0
        sim._last_poses[0, :2] = (x, y)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        map_name = self.fixed_map or self.cfg["maps"][int(self.rng.integers(len(self.cfg["maps"])))]
        es.set_map(map_name, num_cars=1)
        es.reset(num_cars=1)
        if self.cfg["random_start"]:
            for _ in range(10):  # retry if the jittered pose is inside a wall
                self._random_start()
                if es.get_obs(0)["lidar"].min() > 0.35:
                    break
        self.map_name = map_name
        self.track_len = float(es._sim_instance._total_arc)
        self._set_weather(*self._draw_weather())
        self.weather_countdown = self._next_weather_countdown()
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.t = 0
        self.ep_progress_m = 0.0
        self.ep_steer_jerk = 0.0
        self.ep_laps = 0
        obs = es.get_obs(0)
        info = es.get_step_info()
        frame = frame_features(obs, info["friction_current"], self.prev_action)
        return self.stack.reset(frame), {}

    def step(self, action):
        c = self.cfg
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        speed, steer = action_to_controls(action, c["speed_lo"], c["speed_hi"])
        es.apply_action(0, speed, steer)
        es.simulation_step()
        self.t += 1

        # weather changes in the middle of the episode
        if c["domain_rand"]:
            self.weather_countdown -= 1
            if self.weather_countdown <= 0:
                self._set_weather(*self._draw_weather())
                self.weather_countdown = self._next_weather_countdown()

        obs = es.get_obs(0)
        info = es.get_step_info()

        progress_m = float(info["progress_delta"][0]) * self.track_len
        steer_jerk = abs(float(action[1] - self.prev_action[1]))
        crashed = bool(info["collisions"]["wall"][0])
        status = int(info["agent_status"][0])      # 1 active, 0 DNF, 2 finished
        lap = bool(info["lap_complete"][0]) or (status == 2)

        reward = (c["w_progress"] * progress_m
                  - c["w_steer_rate"] * steer_jerk
                  + c["w_speed"] * float(obs["velocity"]) / 10.0
                  - c["w_time"])
        if lap:
            reward += c["w_lap"]
            self.ep_laps += 1

        terminated = False
        if status == 0 or (crashed and c["terminate_on_crash"]):
            reward -= c["w_crash"]
            terminated = True
        if status == 2:
            terminated = True
        truncated = (not terminated) and self.t >= c["max_steps"]

        self.ep_progress_m += progress_m
        self.ep_steer_jerk += steer_jerk
        self.prev_action = action
        frame = frame_features(obs, info["friction_current"], self.prev_action)
        out_info = {}
        if terminated or truncated:
            out_info["episode_stats"] = {
                "progress_m": self.ep_progress_m,
                "laps_frac": self.ep_progress_m / self.track_len,
                "crashed": float(crashed or status == 0),
                "steer_jerk": self.ep_steer_jerk / max(self.t, 1),
                "len": self.t,
            }
        return self.stack.push(frame), float(reward), terminated, truncated, out_info
