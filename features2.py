"""features2.py — driver2 : 20 lidar + vitesse + braquage (sans progress)."""
import numpy as np

SIM_LIDAR_RAYS = 100
LIDAR_MAX = 15.0
VEL_MAX = 10.0
STEER_MAX = 0.4189

N_LIDAR = 20
POOL = SIM_LIDAR_RAYS // N_LIDAR

FEATURE_DIM = N_LIDAR + 2   # 22


def build_features(obs: dict) -> np.ndarray:
    lidar = np.asarray(obs["lidar"], dtype=np.float32)
    lidar = lidar.reshape(N_LIDAR, POOL).min(axis=1) / LIDAR_MAX
    speed = np.asarray([obs["velocity"] / VEL_MAX], dtype=np.float32)
    steer = np.asarray([obs["steering"] / STEER_MAX], dtype=np.float32)
    x = np.concatenate([lidar, speed, steer]).astype(np.float32)
    return np.clip(x, -1.0, 1.0)