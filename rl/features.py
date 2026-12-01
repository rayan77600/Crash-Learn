"""features.py — the ONE place where observations and actions are converted.

Pure numpy, no other dependency. It is used in two places:
  * env.py (training)       -> imported normally
  * agent.py (tournament)   -> its source text is pasted inside agent.py at export time
                               (agent.py may only import numpy / onnxruntime / os)
So the preprocessing seen during training and at tournament time is byte-for-byte identical.
"""
import numpy as np

LIDAR_MAX = 15.0          # m, clip value of the simulator LiDAR
STEER_MAX = 0.4189        # rad, physical steering limit
VEL_MAX = 10.0            # m/s, wrapper speed bound
N_BEAMS = 100
FRAME_DIM = N_BEAMS + 2 + 1 + 2   # lidar + (velocity, steering) + friction + previous action


def frame_features(obs, friction, prev_action):
    """One observation frame -> float32 vector of size FRAME_DIM.

    lidar      : 100 beams, clipped to [0, 15] m then divided by 15 -> [0, 1]
    velocity   : m/s / 10                                          -> ~[-0.2, 1]
    steering   : rad / 0.4189                                      -> [-1, 1]
    friction   : info["friction_current"] mapped from [0.7, 1.0]   -> [-1, 1]
    prev_action: the network's own last output, already in [-1, 1]
    """
    lidar = np.clip(np.asarray(obs["lidar"], dtype=np.float32), 0.0, LIDAR_MAX) / LIDAR_MAX
    ego = np.array([
        float(obs["velocity"]) / VEL_MAX,
        float(obs["steering"]) / STEER_MAX,
        (float(friction) - 0.85) / 0.15,
    ], dtype=np.float32)
    return np.concatenate([lidar, ego, np.asarray(prev_action, dtype=np.float32)]).astype(np.float32)


class FrameStack:
    """Keeps the last `n` frames (oldest first). This is our 'memory': the network
    sees how the LiDAR / speed evolved over the last n * 50 ms, which lets it infer
    velocities, yaw rate and how slippery the track feels — without an RNN."""

    def __init__(self, n):
        self.n = int(n)
        self.frames = None

    def reset(self, frame):
        self.frames = [frame.copy() for _ in range(self.n)]
        return self.get()

    def push(self, frame):
        if self.frames is None:
            return self.reset(frame)
        self.frames.pop(0)
        self.frames.append(frame.copy())
        return self.get()

    def get(self):
        return np.concatenate(self.frames).astype(np.float32)


def action_to_controls(action, speed_lo, speed_hi):
    """Network output a in [-1, 1]^2 -> physical (target_speed m/s, steering rad)."""
    a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
    speed = speed_lo + (float(a[0]) + 1.0) * 0.5 * (speed_hi - speed_lo)
    steer = float(a[1]) * STEER_MAX
    return float(speed), float(steer)
