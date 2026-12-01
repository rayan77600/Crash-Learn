"""Prétraitement et inférence copiés dans chaque dossier de soumission."""

import os

import numpy as np
import onnxruntime


FEATURE_COUNT = 109
SPEED_CENTER = 2.0
SPEED_SCALE = 4.0
STEERING_LIMIT = 0.4189


def features(obs):
    state = np.zeros(FEATURE_COUNT, dtype=np.float32)
    lidar = np.asarray(obs["lidar"], dtype=np.float32)
    state[:100] = np.log1p(np.clip(lidar, 0.0, 15.0)) / np.log(16.0)
    phase = 2.0 * np.pi * obs["progress"]
    state[100:104] = (obs["velocity"] / 10.0, obs["steering"] / STEERING_LIMIT,
                      np.sin(phase), np.cos(phase))

    # L'adversaire visible le plus proche, indépendamment de son numéro de voiture.
    nearby = [opponent for opponent in obs.get("opponents", {}).values()
              if opponent.get("status") == 1]
    if nearby:
        nearest = min(nearby, key=lambda car: car["x_rel"] ** 2 + car["y_rel"] ** 2)
        if np.hypot(nearest["x_rel"], nearest["y_rel"]) < 12.0:
            state[104:] = (nearest["x_rel"] / 12.0, nearest["y_rel"] / 12.0,
                           nearest["speed"] / 10.0, nearest["yaw_rel"] / np.pi, 1.0)
    return state


def decode_action(action):
    speed, steering = np.clip(action, -1.0, 1.0)
    return float(SPEED_CENTER + SPEED_SCALE * speed), float(STEERING_LIMIT * steering)


class Agent:
    def __init__(self):
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.onnx")
        self.session = onnxruntime.InferenceSession(
            path, sess_options=options, providers=["CPUExecutionProvider"]
        )

    def predict(self, obs, info):
        action = self.session.run(["action"], {"state": features(obs)[None, :]})[0][0]
        return decode_action(action)
