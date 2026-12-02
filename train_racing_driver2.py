"""Training driver2 : Dueling Double DQN sur la piste example."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

from collections import deque
import torch
from torch.utils.tensorboard import SummaryWriter

from buffer import ReplayBuffer
from dqn import DQNAgent
from env2 import RacingEnv
from features2 import FEATURE_DIM
from model2 import DuelingQNetwork
from utils import set_seed

GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 128
EPS_START, EPS_END = 1.0, 0.05
WARMUP = 2000
TOTAL_STEPS = int(os.environ.get("STEPS", 200_000))   # STEPS=5000 pour un test rapide
EPS_STEPS = TOTAL_STEPS // 2
TARGET_UPDATE_STEPS = 1000
EVAL_EVERY = 10_000
EVAL_EPISODES = 2
SEED = 45
DRIVER = "driver2"
CHECKPOINT = f"racing_dqn_{DRIVER}.pt"
BEST_CHECKPOINT = f"racing_dqn_{DRIVER}_best.pt"
LOG_DIR = f"runs/racing_dqn_{DRIVER}"


class DuelingDQNAgent(DQNAgent):
    def __init__(self, obs_dim, action_dim, gamma, lr):
        super().__init__(obs_dim, action_dim, gamma, lr)
        self.policy_net = DuelingQNetwork(obs_dim, action_dim)
        self.target_net = DuelingQNetwork(obs_dim, action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)


def epsilon_at(step):
    frac = min(1.0, step / EPS_STEPS)
    return max(EPS_END, EPS_START * (EPS_END / EPS_START) ** frac)


def evaluate(env, agent):
    """Tours moyens avec la politique greedy (epsilon = 0)."""
    total = 0.0
    for _ in range(EVAL_EPISODES):
        obs, _ = env.reset()
        done, info = False, None
        while not done:
            a = agent.select_action(obs, eps=0.0)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
        total += len(info["lap_times"][0]) + info["max_progress"][0]
    return total / EVAL_EPISODES


def main():
    set_seed(SEED)
    env = RacingEnv(seed=SEED)
    agent = DuelingDQNAgent(FEATURE_DIM, env.n_actions, GAMMA, LR)
    buf = ReplayBuffer(capacity=150_000)
    writer = SummaryWriter(log_dir=LOG_DIR)
    print(f"obs_dim={FEATURE_DIM}  action_dim={env.n_actions}  steps={TOTAL_STEPS}", flush=True)

    recent = deque(maxlen=20)
    best, next_eval, step, ep = -1.0, EVAL_EVERY, 0, 0
    try:
        while step < TOTAL_STEPS:
            ep += 1
            obs, _ = env.reset()
            term = trunc = False
            info = None
            while not (term or trunc):
                eps = epsilon_at(step)
                a = agent.select_action(obs, eps=eps)
                nobs, r, term, trunc, info = env.step(a)
                buf.add(obs, a, r, nobs, term)
                obs = nobs
                step += 1
                if len(buf) > WARMUP:
                    agent.update(*buf.sample(BATCH_SIZE))
                if step == EPS_STEPS:
                    for g in agent.optimizer.param_groups:
                        g["lr"] *= 0.3
                if step % TARGET_UPDATE_STEPS == 0:
                    agent.update_target_network()
                if step >= TOTAL_STEPS:
                    break

            laps = len(info["lap_times"][0]) + info["max_progress"][0]
            recent.append(laps)
            writer.add_scalar("Track/laps", laps, step)

            if step >= next_eval:
                next_eval += EVAL_EVERY
                score = evaluate(env, agent)
                writer.add_scalar("Eval/laps_greedy", score, step)
                print(f"  >>> EVAL greedy pas={step}  tours={score:.2f}  (meilleur={max(best, 0):.2f})", flush=True)
                if score >= best:
                    best = score
                    torch.save(agent.policy_net.state_dict(), BEST_CHECKPOINT)

            if ep % 10 == 0:
                print(f"Ep {ep:>5d}  pas={step:>7d}  eps={eps:.2f}  "
                      f"tours(moy20)={sum(recent)/len(recent):.2f}  "
                      f"fin={info['agent_status'][0]}", flush=True)
    finally:
        torch.save(agent.policy_net.state_dict(), CHECKPOINT)
        if best < 0:   # pas encore d'eval : on garde le modele courant comme "best"
            torch.save(agent.policy_net.state_dict(), BEST_CHECKPOINT)
        writer.close()
        env.close()
        print(f"Final : {CHECKPOINT}   Meilleur : {BEST_CHECKPOINT} (tours greedy={best:.2f})")


if __name__ == "__main__":
    print("Starting train_driver2.py", flush=True)
    main()