"""model2.py — Dueling Q-network."""
import torch.nn as nn


class DuelingQNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hid_size=256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hid_size), nn.ReLU(),
            nn.Linear(hid_size, hid_size), nn.ReLU(),
        )
        self.value = nn.Sequential(nn.Linear(hid_size, 128), nn.ReLU(), nn.Linear(128, 1))
        self.adv = nn.Sequential(nn.Linear(hid_size, 128), nn.ReLU(), nn.Linear(128, action_dim))

    def forward(self, x):
        h = self.trunk(x)
        a = self.adv(h)
        return self.value(h) + a - a.mean(dim=-1, keepdim=True)