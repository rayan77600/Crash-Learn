"""train_racing.py — Training DQN sur le simulateur racing (Docker école)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

from collections import deque
import torch
from torch.utils.tensorboard import SummaryWriter

from buffer import ReplayBuffer
from dqn import DQNAgent
from env import RacingEnv
from features import FEATURE_DIM
from utils import set_seed

GAMMA = 0.99
LR = 5e-4
BATCH_SIZE = 64
EPS_START = 1.0
EPS_END = 0.05
WARMUP = 2000

TOTAL_STEPS = 500_000
EPS_STEPS = int(TOTAL_STEPS * 0.75)
LR_DECAY_STEP = EPS_STEPS
TARGET_UPDATE_STEPS = 1000
SAVE_EVERY = 10_000
EVAL_EVERY = 10_000
EVAL_EPISODES = 3

MAX_STEPS = 1000
SEED = 45
DRIVER = "driver1"
CHECKPOINT = f"racing_dqn_{DRIVER}.pt"
BEST_CHECKPOINT = f"racing_dqn_{DRIVER}_best.pt"
LOG_DIR = f"runs/racing_dqn_{DRIVER}"


def epsilon_at(step):
    frac = min(1.0, step / EPS_STEPS)
    return max(EPS_END, EPS_START * (EPS_END / EPS_START) ** frac)


def evaluate(env, agent, n_episodes=EVAL_EPISODES):
    total = 0.0
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        info = None
        while not done:
            action = agent.select_action(obs, eps=0.0)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        total += len(info["lap_times"][0]) + info["max_progress"][0]
    return total / n_episodes


def main():
    set_seed(SEED)

    env = RacingEnv(seed=SEED, max_steps=MAX_STEPS)
    action_dim = env.n_actions
    print(f"obs_dim={FEATURE_DIM}  action_dim={action_dim}", flush=True)

    agent = DQNAgent(FEATURE_DIM, action_dim, GAMMA, LR)
    replay_buf = ReplayBuffer(capacity=100_000)
    writer = SummaryWriter(log_dir=LOG_DIR)

    recent_laps = deque(maxlen=20)
    recent_rewards = deque(maxlen=20)
    best_score = -1.0
    next_eval = EVAL_EVERY
    global_step = 0
    ep = 0

    try:
        while global_step < TOTAL_STEPS:
            ep += 1
            obs, _ = env.reset()
            terminated = truncated = False
            ep_reward = 0.0
            step_idx = 0
            info = None

            while not (terminated or truncated):
                eps = epsilon_at(global_step)
                action = agent.select_action(obs, eps=eps)
                next_obs, reward, terminated, truncated, info = env.step(action)

                replay_buf.add(obs, action, reward, next_obs, terminated)
                obs = next_obs
                ep_reward += reward
                step_idx += 1
                global_step += 1

                if len(replay_buf) > WARMUP:
                    agent.update(*replay_buf.sample(BATCH_SIZE))

                if global_step == LR_DECAY_STEP:
                    for g in agent.optimizer.param_groups:
                        g["lr"] *= 0.3
                if global_step % TARGET_UPDATE_STEPS == 0:
                    agent.update_target_network()
                if global_step % SAVE_EVERY == 0:
                    torch.save(agent.policy_net.state_dict(), CHECKPOINT)
                if global_step >= TOTAL_STEPS:
                    break

            status = info["agent_status"][0]
            laps = len(info["lap_times"][0]) + info["max_progress"][0]
            recent_laps.append(laps)
            recent_rewards.append(ep_reward)

            writer.add_scalar("Reward/episode_reward", ep_reward, global_step)
            writer.add_scalar("Track/laps", laps, global_step)
            writer.add_scalar("Epsilon/epsilon", eps, global_step)

            if global_step >= next_eval:
                next_eval += EVAL_EVERY
                score = evaluate(env, agent)
                writer.add_scalar("Eval/laps_greedy", score, global_step)
                print(f"   >>> EVAL greedy pas={global_step}  tours={score:.2f}  "
                      f"(meilleur={max(best_score, 0):.2f})", flush=True)
                if score >= best_score:
                    best_score = score
                    torch.save(agent.policy_net.state_dict(), BEST_CHECKPOINT)

            if ep % 10 == 0:
                print(f"Ep {ep:>5d}  pas={global_step:>7d}  eps={eps:.2f}  "
                      f"reward(moy20)={sum(recent_rewards)/len(recent_rewards):>8.2f}  "
                      f"tours(moy20)={sum(recent_laps)/len(recent_laps):.2f}", flush=True)
    finally:
        torch.save(agent.policy_net.state_dict(), CHECKPOINT)
        writer.close()
        env.close()
        print(f"Modele final    : {CHECKPOINT}")
        print(f"Meilleur modele : {BEST_CHECKPOINT} (tours greedy={best_score:.2f})")


if __name__ == "__main__":
    print("Starting train_racing.py", flush=True)
    main()