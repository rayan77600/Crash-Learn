"""submission/driver2/agent.py — Agent with LiDAR safety override."""

import os
import numpy as np
import onnxruntime as ort

N_LIDAR = 20
LIDAR_MAX = 15.0
VEL_MAX = 10.0
STEER_MAX = 0.4189
S_MAX = 0.4189

SPEED_LEVELS = np.array(
    [1.5, 2.0, 3.5, 5.0],
    dtype=np.float32
)

STEER_LEVELS = S_MAX * np.array(
    [-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0],
    dtype=np.float32
)


class Agent:

    def __init__(self):
        path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "model.onnx"
        )

        self.session = ort.InferenceSession(
            path,
            providers=["CPUExecutionProvider"]
        )

        self.input_name = self.session.get_inputs()[0].name

    def _build_features(self, obs):
        lidar = np.asarray(
            obs["lidar"],
            dtype=np.float32
        )

        lidar = lidar.reshape(N_LIDAR, 5).min(axis=1) / LIDAR_MAX

        speed = np.asarray(
            [obs["velocity"] / VEL_MAX],
            dtype=np.float32
        )

        steer = np.asarray(
            [obs["steering"] / STEER_MAX],
            dtype=np.float32
        )

        x = np.concatenate(
            [lidar, speed, steer]
        ).astype(np.float32)

        return np.clip(x, -1.0, 1.0).reshape(1, -1)

    def _safety_override(self, obs, speed, steer):

        lidar = np.asarray(
            obs["lidar"],
            dtype=np.float32
        )

        scan = lidar.reshape(N_LIDAR, 5).min(axis=1)

        # LiDAR sectors around the front
        front = float(np.min(scan[8:12]))
        left = float(np.min(scan[12:17]))
        right = float(np.min(scan[3:8]))

        # Emergency obstacle detection
        if front < 0.8:
            speed = 1.5
            steer = S_MAX if left > right else -S_MAX

        elif front < 1.5:
            speed = min(speed, 2.0)

        return float(speed), float(steer)

    def predict(self, obs, info=None):

        q = self.session.run(
            None,
            {self.input_name: self._build_features(obs)}
        )[0]

        a = int(np.argmax(q[0]))

        speed = float(
            SPEED_LEVELS[a // len(STEER_LEVELS)]
        )

        steer = float(
            STEER_LEVELS[a % len(STEER_LEVELS)]
        )

        speed, steer = self._safety_override(
            obs, speed, steer
        )

        return speed, steer
