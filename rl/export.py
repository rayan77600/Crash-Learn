"""export.py — SB3 PPO/SAC policy -> model.onnx + self-contained agent.py.

Only the ACTOR (policy mean) is exported: the critic is a training-time tool and is
not needed to drive. Deterministic inference = we output the mean of the Gaussian,
clipped to [-1, 1].
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))


class PPOActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, obs):
        feats = self.policy.extract_features(obs, self.policy.pi_features_extractor)
        latent_pi = self.policy.mlp_extractor.forward_actor(feats)
        mean = self.policy.action_net(latent_pi)
        return torch.clamp(mean, -1.0, 1.0)


class SACActor(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.actor = policy.actor

    def forward(self, obs):
        feats = self.actor.extract_features(obs, self.actor.features_extractor)
        latent = self.actor.latent_pi(feats)
        return torch.tanh(self.actor.mu(latent))   # SAC squashes with tanh


def export(model, env_cfg, out_dir, algo="ppo"):
    os.makedirs(out_dir, exist_ok=True)
    policy = model.policy.to("cpu").eval()
    net = PPOActor(policy) if algo == "ppo" else SACActor(policy)
    obs_dim = int(np.prod(model.observation_space.shape))
    dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
    onnx_path = os.path.join(out_dir, "model.onnx")
    with torch.no_grad():
        torch.onnx.export(net, (dummy,), onnx_path, input_names=["obs"], output_names=["action"],
                          opset_version=17, dynamo=False)
    # agent.py = template + verbatim features.py
    with open(os.path.join(_HERE, "features.py")) as f:
        feat_src = f.read()
    feat_src = feat_src.replace("import numpy as np\n", "")
    with open(os.path.join(_HERE, "agent_template.py")) as f:
        tpl = f.read()
    tpl = (tpl.replace("__N_STACK__", str(int(env_cfg["n_stack"])))
              .replace("__SPEED_LO__", repr(float(env_cfg["speed_lo"])))
              .replace("__SPEED_HI__", repr(float(env_cfg["speed_hi"])))
              .replace("__FEATURES_SOURCE__", feat_src))
    with open(os.path.join(out_dir, "agent.py"), "w") as f:
        f.write(tpl)

    # parity check: torch actor vs onnxruntime on random inputs
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(0, 1, size=(8, obs_dim)).astype(np.float32)
    with torch.no_grad():
        ref = net(torch.from_numpy(x)).numpy()
    got = np.concatenate([sess.run(None, {"obs": x[i:i + 1]})[0] for i in range(8)])
    err = float(np.abs(ref - got).max())
    assert err < 1e-4, f"ONNX parity error {err}"
    return onnx_path, err


if __name__ == "__main__":
    # usage: python export.py runs/<name>
    from stable_baselines3 import PPO, SAC
    run = sys.argv[1]
    cfg = json.load(open(os.path.join(run, "config.json")))
    algo = cfg["algo"]
    M = PPO if algo == "ppo" else SAC
    m = M.load(os.path.join(run, "model.zip"), device="cpu")
    print(export(m, cfg["env"], os.path.join(run, "submission"), algo))
