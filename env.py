"""env.py — Wrapper custom pour le simulateur racing (sans gym)."""
import numpy as np

import env_simulation as sim
from features import build_features, FEATURE_DIM

AGENT_ID = 0
MAX_STEPS = 20 * 120
PROGRESS_SCALE = 100.0
S_MAX = 0.8

WALL_PENALTY = 0.3
DNF_PENALTY = 500.0
FINISH_BONUS = 50.0
TIME_PENALTY = 0.02

SPEED_LEVELS = np.array([-1.0, 1.5, 3.0, 5.0], dtype=np.float32)
STEER_LEVELS = S_MAX * np.array([-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0], dtype=np.float32)


class RacingEnv:
    def __init__(self, seed=None, map_name=None, max_steps=MAX_STEPS):
        if map_name is not None:
            sim.set_map(map_name)
        self._max_steps = max_steps

        self.speed_levels = SPEED_LEVELS
        self.steering_levels = STEER_LEVELS
        self.n_actions = len(self.speed_levels) * len(self.steering_levels)

    def _decode_action(self, a):
        i_speed = int(a) // len(self.steering_levels)
        i_steer = int(a) % len(self.steering_levels)
        return float(self.speed_levels[i_speed]), float(self.steering_levels[i_steer])

    def reset(self):
        sim.reset(num_cars=1)
        obs = sim.get_obs(AGENT_ID)
        return build_features(obs), {}

    def step(self, action):
        target_speed, steering = self._decode_action(action)
        sim.apply_action(AGENT_ID, target_speed, steering)
        sim.simulation_step()

        obs = sim.get_obs(AGENT_ID)
        info = sim.get_step_info()

        reward = PROGRESS_SCALE * info["progress_delta"][AGENT_ID]
        reward -= TIME_PENALTY

        if info["collisions"]["wall"][AGENT_ID]:
            reward -= WALL_PENALTY

        status = info["agent_status"][AGENT_ID]
        terminated = status != 1
        if status == 2:
            reward += FINISH_BONUS
        elif status == 0:
            reward -= DNF_PENALTY

        truncated = (not terminated) and info["step_count"] >= self._max_steps

        return build_features(obs), float(reward), terminated, truncated, info

    def close(self):
        sim.close()