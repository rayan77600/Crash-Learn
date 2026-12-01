# Study note — what we actually train (Crash & Learn, time trial)

This note explains the networks behind our drivers: how many there are, what goes in and what comes out, which loss each one minimises, and why. Every number here comes from the code in `rl/` (`env.py`, `features.py`, `train.py`, `export.py`). Run results are in `EXPERIMENTS.md`.

---

## 1. The problem in RL terms (MDP / POMDP)

At every decision step (20 Hz, so every 50 ms) the agent receives an observation, chooses an action, and gets a reward.

| Element | What it is in our project |
|---|---|
| **State** *s* (true, hidden) | Full car state (x, y, yaw, speed, yaw rate, slip, steering angle), the map, the current friction, the current LiDAR noise |
| **Observation** *o* (what the agent sees) | 3 stacked frames of: 100 LiDAR distances, speed, steering angle, friction, previous action |
| **Action** *a* | 2 continuous numbers in [-1, 1] that become (target speed, steering angle) |
| **Reward** *r* | Metres of progress, minus a crash penalty, minus a steering-jerk penalty, plus a lap bonus (see §4) |
| **Transition** | The F1TENTH physics: single-track bicycle model, RK4 integration, 5 sub-steps of 10 ms |
| **Discount** γ | 0.99, so the effective horizon is about 1/(1-γ) = 100 steps, or 5 s of driving |

**It is a POMDP, not an MDP.** The agent never sees its global position, the map, or the LiDAR noise level. One LiDAR scan doesn't tell you how fast walls are approaching or whether the car is sliding. That is why we stack 3 frames (§2). The network compares t-2, t-1 and t, which lets it estimate rates of change, much like a driver who remembers the last fraction of a second.

> FU question: "Why not an LSTM/GRU?" The subject forbids recurrent models in the ONNX export, because they need extra hidden-state inputs and outputs. Frame stacking is a short, fixed-length memory that still fits a plain feed-forward network with one input and one output.

---

## 2. Inputs: from `obs` to a 315-number vector (`features.py`)

One frame has 105 numbers:

| Slice | Size | Preprocessing | Why |
|---|---|---|---|
| LiDAR | 100 | clip to [0, 15] m, then divide by 15, giving [0, 1] | Neural nets train best on inputs of order 1. Raw metres (0–15) would dominate everything else. |
| Velocity | 1 | divided by 10 m/s | Same reason: puts it on the same scale |
| Steering angle | 1 | divided by 0.4189 rad, giving [-1, 1] | Same reason |
| Friction | 1 | (μ − 0.85) / 0.15, mapping [0.7, 1.0] to [-1, 1] | `info["friction_current"]` is given at tournament time, so we use it. The LiDAR noise is not given, so the agent has to cope with it. |
| Previous action | 2 | already in [-1, 1] | Lets the network know what it just commanded, which helps it steer smoothly |

Three frames are stacked, oldest first: **input = 3 × 105 = 315 float32 values.**

**Train/serve boundary.** At tournament time `agent.py` may import only numpy and onnxruntime, so it cannot import `env.py`. We keep the preprocessing in one file, `features.py`. At export, `export.py` pastes its source code into `agent.py`. `rl/test_parity.py` replays 500 steps and checks that the vector built by `agent.py` equals the one `env.py` built during training. The measured difference is exactly 0.

---

## 3. Outputs: 2 numbers, then physical commands

The actor network outputs a = (a_speed, a_steer) in [-1, 1]². Then `action_to_controls` converts it:

- target speed = 1 + (a_speed + 1)/2 × (10 − 1), giving [1, 10] m/s
- steering = a_steer × 0.4189 rad

The speed floor of 1 m/s matters because the simulator kills cars that make no progress for 4 s. The "police" in the subject is that stagnation DNF.

**During training the policy is stochastic.** The network outputs the **mean μ(o)** of a Gaussian. A separate learned parameter, **log σ** (2 numbers, not a function of the input), gives its spread. The action is sampled as a ~ N(μ(o), σ²). That randomness is how PPO explores.

**At tournament time it is deterministic.** We export only μ(o), clipped to [-1, 1]. There is no sampling, so the same input always gives the same driving.

---

## 4. Reward function (`env.py`)

```
r_t = w_progress · Δs_t                        (Δs = metres gained along the centreline; negative if going backwards)
    − w_steer_rate · |a_steer,t − a_steer,t−1| (smoothness)
    + w_speed · v_t / 10                        (optional, 0 in the baseline)
    − w_time                                    (optional, 0 in the baseline)
    + w_lap        on each completed lap
    − w_crash      on wall contact or DNF  (and the episode terminates)
```

Baseline weights: w_progress = 1, w_steer_rate = 0.1, w_lap = 10, w_crash = 10, w_speed = w_time = 0.

- **Why progress instead of speed?** Progress along the centreline is exactly what wins a time trial. Speed alone can be gamed: you can drive fast in circles, or fast into a wall. Over a fixed time, maximising Σ Δs is the same as minimising lap time.
- **Why a crash penalty if crashing already ends the episode?** Termination already costs all future rewards, but early in training the agent hasn't learned that the future is worth anything (the value estimates are near 0). An explicit −10 gives an immediate, clear signal. Experiments R02 and R03 test this.
- **Why a smoothness penalty?** Without it, a bang-bang policy (full left, full right, 20 times a second) can be optimal in simulation. It is fragile under noise and unrealistic. Experiment R01 tests this.

**Termination** (the episode really ends: crash, DNF or finish) is different from **truncation** (we cut the episode at 2000 steps for practical reasons). For truncation, PPO still bootstraps with V(s), because the future did not stop. Gymnasium returns the two flags separately for exactly this reason.

**Domain randomisation.** Each episode starts at a random point on the track, with random lateral offset and heading. Friction (0.7–1.0) and LiDAR noise (0.001–0.1) are redrawn every 3–20 s **inside** the episode. Each of the 8 parallel environments drives one of 4 tracks (Spielberg, Monza, Catalunya, Silverstone). Oschersleben is never seen in training and is used to measure generalisation.

---

## 5. How many networks? **Two** (plus one small parameter vector)

We use **PPO** (Proximal Policy Optimization), an *actor-critic* algorithm, from Stable-Baselines3.

| | Actor (policy) π_θ | Critic (value function) V_φ |
|---|---|---|
| Role | Decides what to do | Estimates how good the situation is: expected discounted return from here |
| Input | o_t (315) | o_t (315), the same observation |
| Architecture | 315 → 256 → 256 → 2, tanh activations | 315 → 256 → 256 → 1, tanh activations |
| Output | Mean μ of the Gaussian over the 2 actions (+ log σ, 2 free parameters) | One scalar V(o_t) |
| Parameters | 146,688 hidden + 514 head + 2 (log σ) = **147,204** | 146,688 hidden + 257 head = **146,945** |
| Used at tournament? | **Yes**: this is `model.onnx` | **No**: only used during training |

Total trained: about 294k parameters. The two networks **do not share layers**: we set `net_arch=dict(pi=[256,256], vf=[256,256])`. Shared layers would save compute, but the two losses could then interfere with each other. The "features extractor" in SB3 is just a Flatten layer with 0 parameters.

Both are trained by **one optimiser (Adam)** on **one combined loss** (§6). Gradients still reach each network only through its own term, because the networks share no weights.

---

## 6. Losses: what each network minimises

Training alternates between two phases:

1. **Collect** a rollout of 512 steps × 8 environments = 4096 transitions with the current policy.
2. **Learn**: 10 epochs over these 4096 transitions in minibatches of 256, so 160 gradient steps. Then the data is thrown away. PPO is on-policy.

### 6.1 Advantage (shared ingredient), GAE(γ = 0.99, λ = 0.95)

The TD error is δ_t = r_t + γ V(o_{t+1}) − V(o_t), which answers "was this step better than the critic expected?". The advantage is a discounted sum of those errors:

Â_t = δ_t + (γλ) δ_{t+1} + (γλ)² δ_{t+2} + …

λ trades bias against variance. λ = 0 gives the one-step TD error: low variance, but biased by the critic's errors. λ = 1 gives the full Monte-Carlo return minus V: unbiased but noisy. Advantages are normalised per minibatch to mean 0 and std 1.

### 6.2 Actor loss: PPO clipped surrogate (logged as `train/policy_gradient_loss`)

ratio ρ_t = π_θ(a_t | o_t) / π_θ_old(a_t | o_t)

L_policy = − E[ min( ρ_t Â_t , clip(ρ_t, 1−ε, 1+ε) Â_t ) ], with ε = 0.2

In words: increase the probability of actions that turned out better than expected (Â > 0) and decrease it for worse ones. Once the probability has moved by more than ±20% compared with the policy that collected the data, the clip stops the gradient. This is the "proximal" part: small, safe updates, because the data was collected by the old policy and is only trustworthy near it.

### 6.3 Critic loss: mean squared error (`train/value_loss`)

L_value = E[ (V_φ(o_t) − R̂_t)² ], where R̂_t = Â_t + V_old(o_t) is the GAE return target.

This is plain regression: the critic learns to predict the (normalised) return. A good critic gives low-noise advantages, so the actor learns faster.

### 6.4 Entropy bonus (`train/entropy_loss`)

L_entropy = − E[ H(π_θ(· | o_t)) ]. This rewards keeping the Gaussian wide, which means more exploration. Our coefficient is 0, so exploration comes only from the learned σ, which starts at exp(−0.5) ≈ 0.6 and shrinks as the policy becomes confident (logged as `train/std`).

### 6.5 Total

**L = L_policy + 0.5 · L_value + 0 · L_entropy**, minimised with Adam at learning rate 3e-4. Gradients are clipped to a global norm of 0.5.

### 6.6 Reward normalisation (training only)

`VecNormalize(norm_reward=True)` divides rewards by a running estimate of the return's standard deviation, so value targets stay around ±1 whatever the reward weights are. This matters for us because changing w_crash from 10 to 50 would otherwise change the scale of the critic's regression problem. It only affects training, so `agent.py` doesn't need it. Observations are not normalised by VecNormalize, because `features.py` already scales them by fixed constants, so there are no running statistics to copy into `agent.py`.

### 6.7 Reading the training logs (`runs/<run>/progress.csv`, `curves.png`)

| Metric | Meaning | Healthy |
|---|---|---|
| `rollout/ep_rew_mean` | Average episode return (raw, not normalised) | Goes up |
| `race/laps_frac`, `race/crashed` | Our own stats: laps per episode, share of episodes ending in a crash | Up / down |
| `train/approx_kl` | How far the new policy moved from the old one in one update | ~0.01–0.03. Much bigger means the LR is too high and updates are unstable. |
| `train/clip_fraction` | Share of samples where the clip was active | 0.05–0.2 |
| `train/explained_variance` | 1 − Var(R̂ − V)/Var(R̂): how much of the return the critic explains | Approaches 1. Near 0 or negative means the critic is useless. |
| `train/std` | σ of the action Gaussian | Slowly decreases as exploration shrinks |
| `train/value_loss` | Critic MSE | Decreases, but jumps when the policy finds new behaviour |

---

## 7. Why PPO (and not SAC, DQN, …)?

- **Continuous actions** (speed and steering) rule out DQN, which needs a discrete action set. We could discretise, but steering resolution would suffer.
- **Simulation is cheap.** At about 6.5k steps/s across 8 processes, sample efficiency is not our bottleneck. Simplicity and stability are. PPO is on-policy and less sample-efficient, but it is robust to hyperparameters and its update is easy to reason about.
- **Parallel environments** fit PPO naturally (8 envs × 512 steps per rollout).
- **SAC** (Soft Actor-Critic) is the main off-policy alternative. It would train **5 networks**: 1 actor (a tanh-squashed Gaussian), **2 Q-critics** Q(o, a) (taking the minimum of the two reduces overestimation), and **2 target critics** (slowly updated copies used to build stable targets). It also learns an entropy temperature α. Its losses are a soft Bellman MSE for the critics, E[α log π(a|o) − min Q(o, a)] for the actor, and an α loss that keeps the policy's entropy near a target. SAC reuses old data from a replay buffer, so it needs fewer environment steps but much more compute per step. `train.py --algo sac` is implemented for comparison.

---

## 8. What is exported (`export.py`) and how it is checked

- Only the actor's mean path is exported: Flatten → 256 → tanh → 256 → tanh → 2 → clamp(−1, 1). That is ONNX opset 17, one float32 input `obs` [1, 315] and one float32 output `action` [1, 2], with no external `.data` file.
- `export.py` checks that ONNX and PyTorch outputs match (error < 1e-4).
- `verify_submission.py` (official) and `test_parity.py` (ours) both pass.
- Every evaluation in `EXPERIMENTS.md` loads the driver through the official `agent_loader`, so what we score is what the tournament will run.

---

## 9. Likely FU questions with short answers

- **How many networks?** Two in PPO: an actor (147k parameters) and a critic (147k parameters). Only the actor is used to drive.
- **The actor's loss?** PPO's clipped surrogate: a policy gradient weighted by the GAE advantage, with the probability ratio clipped to [0.8, 1.2].
- **The critic's loss?** MSE between V(o) and the GAE return target.
- **Inputs and outputs?** 315 inputs: 3 frames × (100 LiDAR + speed + steering + friction + previous action), scaled to about [-1, 1]. 2 outputs: the Gaussian mean for (speed, steering) in [-1, 1], rescaled to [1, 10] m/s and ±0.42 rad.
- **Why 3 frames?** The problem is a POMDP. One scan gives position, not motion. Stacking gives a 150 ms memory without an RNN, and RNNs are forbidden in the export.
- **Why is the reward progress and not speed?** Progress is aligned with the real objective (lap time). Speed can be farmed without completing the lap.
- **What does γ = 0.99 mean physically?** About 100 steps, or 5 s at 20 Hz: the agent cares about roughly the next 5 seconds. That is enough to brake before a corner.
- **What does the learning rate do?** It is the size of each Adam step. Too high and the policy changes too much per update (approx_kl spikes, performance collapses). Too low and learning is slow (see H01/H02).
- **Why domain randomisation?** The weather changes mid-race at the tournament. A policy that has only seen dry conditions has never had to brake earlier on a slippery track (see D01).
- **On-policy or off-policy?** PPO is on-policy: each rollout is used for 10 epochs, then discarded.

---

## 10. Looking ahead: multi-car races (Part 3, not needed for the FU)

Today we train alone and the LiDAR sees only walls, so another car is invisible except through `obs["opponents"]`, which we don't feed to the network yet. To race:

1. Add the nearest opponents' relative x, y, speed and yaw (ego frame, normalised) to the features. The input size changes, so the networks need retraining.
2. Train with other cars on the track. Use **self-play** (copies of our own policy, possibly frozen older versions to avoid cycling), or scripted opponents first.
3. Shape the reward for overtaking and avoiding collisions: a penalty on vehicle contact, and possibly a bonus for gaining rank. Keep progress as the main term, so the agent doesn't learn to block instead of race.

At that point the problem becomes a multi-agent, non-stationary environment: the other cars' behaviour changes as they learn too.
