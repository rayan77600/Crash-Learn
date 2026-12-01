import random

import numpy as np
import torch


def build_state(obs):
    state = np.concatenate([
        obs["lidar"],
        np.array([
            obs["velocity"],
            obs["steering"]
        ], dtype=np.float32)
    ])
    return state


def compute_reward(info, car_id=0):
    reward = 0.0

    reward += 100.0 * info["progress_delta"][car_id]

    if info["collisions"]["wall"][car_id]:
        reward -= 1.0

    if info["collisions"]["vehicle"][car_id]:
        reward -= 2.0

    if info["lap_complete"][car_id]:
        reward += 10.0

    if info["stagnation"][car_id]:
        reward -= 5.0

    return reward


def compute_done(info, car_id=0):
    return info["stagnation"][car_id] or info["race_over"]


if __name__ == "__main__":
    from env_simulation import (
        reset,
        get_obs,
        get_step_info,
        apply_action,
        simulation_step
    )

    reset(num_cars=1)

    obs = get_obs(0)

    total_reward = 0.0
    steering_actions = [-0.2, 0.0, 0.2]
    replay_buffer = []

    for step in range(20):
        state = build_state(obs)

        action = np.random.randint(0, 3)
        steering = steering_actions[action]

        apply_action(0, 3.0, steering)
        simulation_step()

        obs = get_obs(0)
        next_state = build_state(obs)
        info = get_step_info()

        reward = compute_reward(info)
        done = compute_done(info)

        total_reward += reward

        replay_buffer.append(
            (state, action, reward, next_state, done)
        )

        print(
            "step:", step,
            "action:", action,
            "reward:", reward,
            "done:", done
        )

    batch = random.sample(replay_buffer, 5)

    states, actions, rewards, next_states, dones = zip(*batch)

    states_tensor = torch.tensor(
        np.array(states),
        dtype=torch.float32
    )

    actions_tensor = torch.tensor(
        actions,
        dtype=torch.long
    )

    rewards_tensor = torch.tensor(
        rewards,
        dtype=torch.float32
    )

    next_states_tensor = torch.tensor(
        np.array(next_states),
        dtype=torch.float32
    )

    dones_tensor = torch.tensor(
        dones,
        dtype=torch.float32
    )

    average_reward = total_reward / 20

    print()
    print("Replay buffer size :", len(replay_buffer))
    print("Batch size :", len(batch))
    print()
    print("States tensor shape :", states_tensor.shape)
    print("Actions tensor :", actions_tensor)
    print("Rewards tensor :", rewards_tensor)
    print("Next states tensor shape :", next_states_tensor.shape)
    print("Dones tensor :", dones_tensor)
    print()
    print("Total reward :", total_reward)
    print("Average reward :", average_reward)