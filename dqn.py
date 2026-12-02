"""dqn.py — DQN agent : Double DQN, Huber loss."""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from model import QNetwork

class DQNAgent:
    def __init__(self, obs_dim, action_dim, gamma=0.99, lr=5e-4,
                 eps_start=1.0, eps_end=0.05, eps_decay=0.995):
        self.device = torch.device("cpu")
        self.action_dim = action_dim

        self.policy_net = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay

    def select_action(self, state, episode=0, eps=None):
        if eps is None:
            eps = self.eps_end + (self.eps_start - self.eps_end) * (self.eps_decay ** episode)
        if np.random.random() < eps:
            return int(np.random.randint(self.action_dim))
        with torch.no_grad():
            q = self.policy_net(torch.as_tensor(state, dtype=torch.float32, device=self.device))
        return int(q.argmax(dim=-1).item())

    def update(self, states, actions, rewards, next_states, dones):
        s = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        a = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        r = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        ns = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dn = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        q_values = self.policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            best_a = self.policy_net(ns).argmax(dim=1, keepdim=True)
            next_q = self.target_net(ns).gather(1, best_a).squeeze(1)
            target = r + self.gamma * next_q * (1.0 - dn)

        loss = nn.SmoothL1Loss()(q_values, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
        self.optimizer.step()
        return loss.item()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())