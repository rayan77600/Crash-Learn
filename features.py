"""features.py — Preprocessing pur numpy."""
import numpy as np

SIM_LIDAR_RAYS = 100
LIDAR_MAX = 15.0
VEL_MAX = 10.0
STEER_MAX = 0.4189

N_LIDAR = 20
POOL = SIM_LIDAR_RAYS // N_LIDAR

# 20 lidar + vitesse + braquage + progress = 23
FEATURE_DIM = N_LIDAR + 3

def build_features(obs: dict) -> np.ndarray:
    # 1. LiDAR (min-pooling de 100 -> 20)
    lidar = np.asarray(obs["lidar"], dtype=np.float32)
    lidar = lidar.reshape(N_LIDAR, POOL).min(axis=1) / LIDAR_MAX

    # 2. Vitesse et braquage
    speed = np.asarray([obs["velocity"] / VEL_MAX], dtype=np.float32)
    steer = np.asarray([obs["steering"] / STEER_MAX], dtype=np.float32)

    # 3. Progress
    progress = np.asarray([obs.get("progress", 0.0)], dtype=np.float32)

    x = np.concatenate([lidar, speed, steer, progress]).astype(np.float32)
    return np.clip(x, -1.0, 1.0)