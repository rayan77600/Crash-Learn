"""submission/driverX/agent.py — Agent pour Crash&Learn."""
import os
import numpy as np
import onnxruntime as ort

N_LIDAR = 20
LIDAR_MAX = 15.0
VEL_MAX = 10.0
STEER_MAX = 0.4189
S_MAX = 0.8

SPEED_LEVELS = np.array([-1.0, 1.5, 3.0, 5.0], dtype=np.float32)
STEER_LEVELS = S_MAX * np.array([-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0], dtype=np.float32)

class Agent:
    def __init__(self):
        path = os.path.join(os.path.dirname(__file__), "model.onnx")
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def _build_features(self, obs):
        lidar = np.asarray(obs["lidar"], dtype=np.float32)
        lidar = lidar.reshape(N_LIDAR, 5).min(axis=1) / LIDAR_MAX
        speed = np.asarray([obs["velocity"] / VEL_MAX], dtype=np.float32)
        steer = np.asarray([obs["steering"] / STEER_MAX], dtype=np.float32)
        progress = np.asarray([obs.get("progress", 0.0)], dtype=np.float32)
        x = np.concatenate([lidar, speed, steer, progress]).astype(np.float32)
        return np.clip(x, -1.0, 1.0).reshape(1, -1)

    def predict(self, obs, info):
        x = self._build_features(obs)
        q_values = self.session.run(None, {self.input_name: x})[0]
        a = int(np.argmax(q_values[0]))
        speed = float(SPEED_LEVELS[a // len(STEER_LEVELS)])
        steer = float(STEER_LEVELS[a % len(STEER_LEVELS)])
        return speed, steer