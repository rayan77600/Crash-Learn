# Experiment log: Crash & Learn, Part 1 (solo time trial)

Started 2026-12-01. Each experiment changes **one** thing compared with the baseline, so any difference can be attributed to that change. The theory behind every term used here (actor, critic, losses, KL, etc.) is explained in `STUDY_NOTE.md`.

---

## 1. Setup shared by all runs

**Code**: `rl/` (`features.py`, `env.py`, `train.py`, `export.py`, `evaluate.py`, `test_parity.py`).

**Run outputs**: `runs/<name>/` contains `config.json`, `progress.csv`, `curves.png`, `model.zip`, `submission/` and `eval.json`.

**Machine**: Apple-silicon Mac (10 CPU cores, CPU-only PyTorch), Python 3.11 venv with the Dockerfile's exact pins (torch 2.13, onnx 1.22, onnxruntime 1.29). Docker could not run on this Mac.

| | Baseline value |
|---|---|
| Algorithm | PPO (Stable-Baselines3), separate actor and critic MLPs 256×256 with tanh activations |
| Training budget | 3,000,000 env steps (= 41.7 h of simulated driving) |
| Parallel envs | 8 (2 per training track: Spielberg, Monza, Catalunya, Silverstone) |
| PPO | lr 3e-4, n_steps 512 (4096 transitions per update), batch 256, 10 epochs, γ 0.99, GAE λ 0.95, clip 0.2, ent_coef 0, vf_coef 0.5, initial log σ −0.5 |
| Observation | 3 stacked frames × (100 LiDAR/15, v/10, δ/0.4189, friction, previous action) = 315 |
| Action | [−1,1]² mapped to speed ∈ [1, 10] m/s, steering ∈ ±0.4189 rad |
| Reward | +1 per metre of progress, −0.1·\|Δsteer action\|, +10 per lap, −10 on crash/DNF (episode ends) |
| Episode | random start pose on the track; ends on crash, DNF, finish, or 2000 steps (100 s) |
| Weather (domain randomization) | friction U[0.7, 1.0] and LiDAR noise U[0.001, 0.1], redrawn every 3–20 s inside the episode |
| Reward normalization | VecNormalize (training only, reward only) |

**Evaluation protocol** (`rl/evaluate.py`, run automatically at the end of each training):
- The exported `submission/` (agent.py + model.onnx) is loaded with the **official `agent_loader`**, exactly as in the tournament.
- Races start from the official grid. Target is 3 laps, with a maximum of 6000 steps (300 s).
- As in the tournament, wall contact does **not** stop the race. Only a DNF (stagnation for 4 s, or leaving the track) or finishing does.
- **5 tracks × 3 weather conditions = 15 races per driver:**
  - Tracks: the 4 training tracks plus **Oschersleben, never seen in training**.
  - Weather: *dry* (μ 1.0, noise 0.001), *rain* (μ 0.7, noise 0.1), *mixed* (both redrawn every 5–15 s).
- The policy is deterministic (Gaussian mean), and we evaluate the **final** checkpoint.

Sanity checks that pass for every run:
- `verify_submission.py`: all checks pass.
- ONNX vs PyTorch output difference < 1e-4.
- `test_parity.py`: env.py and agent.py inputs are identical (max difference 0.0 over 500 steps).

---

## 2. Results

Raw table: `runs/results_table.md`. Training curves: `runs/comparison.png` and `runs/<name>/curves.png`.

| Run | Change vs baseline | Races finished /15 | Mean laps /3 | Finish dry | Finish rain | Finish mixed | Held-out laps /3 | Mean speed (m/s) | Steer jerk (rad/step) |
|---|---|---|---|---|---|---|---|---|---|
| **E00 baseline** (seed 0) | – | 13% | 1.26 | 20% | 0% | 20% | 0.86 | 5.27 | 0.018 |
| E00 baseline seed 1 | seed only | 20% | 1.33 | 20% | 20% | 20% | 1.68 | 6.94 | 0.032 |
| E00 baseline seed 2 | seed only | 7% | 0.90 | 20% | 0% | 0% | 0.47 | 6.14 | 0.019 |
| B00 | 2M steps instead of 3M | 20% | 0.97 | 20% | 20% | 20% | 0.37 | 6.45 | 0.023 |
| R01 | no smoothness penalty | 13% | 1.03 | 20% | 0% | 20% | 1.77 | 5.24 | **0.040** |
| R02 | crash penalty 10 → 50 | **0%** | 0.41 | 0% | 0% | 0% | 0.53 | 4.90 | 0.031 |
| R03 | progress only (no crash/lap/smooth terms) | 7% | 0.87 | 0% | 0% | 20% | 0.72 | 5.72 | **0.094** |
| R04 | + speed bonus (w_speed 0.3) | **0%** | 0.87 | 0% | 0% | 0% | 0.45 | 6.65 | 0.031 |
| **H01** | **lr 3e-4 → 1e-4** | **47%** | **2.16** | **60%** | **40%** | **40%** | 1.30 | **8.72** | 0.023 |
| H02 | lr 3e-4 → 1e-3 | **0%** | 0.34 | 0% | 0% | 0% | 0.21 | 5.42 | 0.069 |
| **H03** | **net 256×256 → 64×64** | **47%** | 1.81 | **80%** | 20% | 40% | 1.31 | 8.25 | 0.048 |
| H04 | γ 0.99 → 0.95 | 20% | 1.08 | 20% | 20% | 20% | 0.71 | 6.61 | 0.020 |
| M01 | no frame stacking (1 frame) | 20% | 1.42 | 40% | 20% | 0% | 1.11 | 7.65 | 0.043 |
| D01 | no weather randomization | **0%** | 0.52 | 0% | 0% | 0% | 0.24 | **2.12** | 0.015 |

Training diagnostics, averaged over the last 10 PPO updates. Peak = best smoothed laps per training episode, and the step where it happened.

| Run | approx_kl | clip_fraction | action σ | Peak laps/episode (step) | Final laps/episode |
|---|---|---|---|---|---|
| E00 / s1 / s2 | 0.09 / 0.15 / 0.09 | 0.42 / 0.48 / 0.45 | 0.06 | 1.88 (0.7M) / 1.73 (1.5M) / 1.94 (1.0M) | 0.90 / 0.70 / 0.52 |
| H01 lr 1e-4 | **0.028** | **0.26** | 0.11 | **2.25 (2.9M)** | **1.55** |
| H02 lr 1e-3 | **0.42** | **0.67** | 0.11 | 0.85 (1.2M) | 0.18 |
| H03 64×64 | 0.041 | 0.29 | 0.08 | 1.72 (1.0M) | 0.99 |
| H04 γ 0.95 | 0.18 | 0.51 | 0.05 | 1.54 (0.5M) | 0.69 |
| R02 crash 50 | 0.12 | 0.46 | 0.06 | 1.59 (1.0M) | 0.34 |
| R04 speed bonus | 0.10 | 0.42 | 0.06 | 2.01 (0.75M) | 0.42 |

---

## 3. What each experiment shows

### Seed variance (E00, E00_s1, E00_s2): read this first

Identical settings with three random seeds give 7%, 13% and 20% of races finished, and 0.90 to 1.33 mean laps. **Any difference smaller than about ±10 points of finish rate, or about ±0.4 laps, is not evidence.** This is normal in RL: the seed changes the network's initial weights, the exploration noise and the start poses, and small early differences snowball. It is why papers report several seeds.

With one seed per variant, only large effects can be trusted: H01, H03, H02, R02, R04 and D01.

### The main finding: the baseline learns, then forgets (policy collapse)

`runs/comparison.png`: every lr 3e-4 run reaches its best driving around 0.5–1.5M steps (about 1.5–2 laps per 100 s episode), then degrades to 0.5–0.9 by 3M steps.

At the end, approx_kl is about 0.1, so each update moves the policy roughly 5× more than the ~0.02 PPO is designed for. clip_fraction is 0.4–0.5, so about half the samples hit the clip. The action σ has collapsed from 0.6 to 0.06.

Interpretation: as σ shrinks, the same parameter step changes the action probabilities much more, because log π for a narrow Gaussian is very sensitive to the mean. The fixed lr 3e-4 becomes too large late in training. The updates overshoot, the policy unlearns corners it knew, and because we evaluate the **final** checkpoint we score the degraded policy.

This also explains B00: 2M steps scored about the same as 3M (20% vs 13%), because extra steps past the peak don't help.

### H01: learning rate 1e-4, the best driver

- Healthy PPO statistics: KL 0.028, clip_fraction 0.26.
- **Still improving at 3M steps**, with its peak at 2.9M. No collapse.
- Result: 47% of races finished (vs 7–20% for the baseline seeds), 2.16 laps on average, the fastest mean speed (8.7 m/s) and few wall contacts.
- It is the only run that completes 3 laps on Silverstone in all three weathers.
- It also finished the **unseen** Oschersleben track in dry conditions: 3 laps in 88.7 s.

Lesson: smaller steps give stable learning that keeps improving instead of peaking and collapsing. PPO's clip only limits the update **per sample**; the learning rate still controls how far each epoch moves the weights.

### H02: learning rate 1e-3, unstable from the start

- KL 0.42 and clip_fraction 0.67: the update leaves PPO's "trust region" every time.
- It never gets past 0.85 laps per episode and ends worse than at the beginning.
- It finished 0 of 15 races, and its steering jerk is 3× the baseline's.

This is the textbook too-high-learning-rate failure.

### H03: 64×64 network instead of 256×256

- 47% of races finished, and **80% in dry conditions**: second best overall.
- Its KL (0.041) is also lower than the baseline's. It has about 6× fewer parameters (about 24.5k vs 147k per network), so each Adam step changes the function less. The effect is partly the same "smaller step" as H01.
- The task is fairly low-dimensional, so 64 hidden units are enough.
- The downside is jerkier steering (0.048) and weaker rain results (20%). This may be lower capacity to handle noisy LiDAR, but it is one seed only.

### R01: no smoothness penalty

- Finish rate is unchanged (13%), but steering jerk **doubles** in evaluation (0.040 vs 0.018) and in training (0.153 vs 0.092).
- Telling failure cases:
  - On Monza dry it got stuck: 5565 steps in contact with a wall, at an average 0.1 m/s.
  - On Oschersleben dry it finished, but in 241 s (others take about 90–130 s) and with 2589 wall-contact steps. It scraped its way round.
- Without the term, nothing discourages left-right oscillation, and the policy uses it.

### R03: progress only (no crash, lap or smoothness terms)

- Steering jerk is **5× the baseline** (0.094).
- The car still learns to drive forward, because crashing ends the episode and loses the future progress reward. So the "crash penalty" partly exists implicitly through termination.
- But the result is worse and messier: 7% finished, 0.87 laps.
- Shaping terms speed up learning and shape the *style* of driving, not only the objective.

### R02: crash penalty 50

- **0 of 15 races finished**, the lowest average speed among the reward variants (4.9 m/s), and the strongest collapse (peak 1.59 laps at 1M, 0.34 at the end).
- Two likely mechanisms:
  1. Rare −50 spikes dominate the return variance. VecNormalize then divides *all* rewards by a larger std, so the progress signal (+0.3 per step) becomes tiny next to the crash signal. The agent mostly learns "avoid crashing" and drives timidly.
  2. Larger value targets mean a noisier critic, which means noisier advantages.

  This experiment can't separate the two.
- Lesson: penalties should be large enough to matter, but not so large that they drown the objective.

### R04: speed bonus (+0.3 · v/10 per step)

- 0 of 15 finished. It looked excellent during training (peak 2.0 laps per episode at 0.75M, one of the best curves) and then collapsed to 0.42.
- The bonus pays for *speed*, not *progress*. It rewards velocity even when the car isn't advancing along the track, for example when sliding along a wall, so it partly misaligns the reward with lap time.
- This is a small example of reward misspecification. The subject's question "How do you balance progress, survival and speed?" has a clear answer here: progress already contains speed, so adding speed again double-counts it.

### H04: γ = 0.95 (horizon about 1 s instead of 5 s)

- Overall about the same as the baseline (20% finished). It did set the fastest dry 3-lap time on Spielberg (105.7 s).
- It peaked earliest and lowest (1.54 laps at 0.5M), then had the highest KL of any lr 3e-4 run (0.18).
- A 1 s horizon covers about 6–9 m at racing speed, which is less than braking distance plus corner length. The agent can't value braking *now* for a corner it will reach in 2 s. It does fine on fast, flowing sections, but the hard corners (Monza's first chicane at 17% of the lap, where most runs DNF) need foresight.

### M01: no frame stacking (1 frame, no memory)

- 20% finished and 1.42 laps: **within the seed noise of the baseline**, so there is no measurable effect at this budget.
- Plausible reasons:
  - The single frame already contains speed, steering and friction, so much of what memory would add is given directly.
  - A 360° LiDAR gives strong geometric cues on its own.
- Memory should matter more for what is *not* observed: the LiDAR noise level, sliding, and yaw rate. Showing that needs more seeds. This is an honest negative result.

### D01: no weather randomization (always dry, low noise)

**The clearest result of the day.**
- In dry conditions it is comparable to the others (1.03 laps on average).
- In **rain it is almost frozen: 0.13 m/s average speed, 0.12 laps.** In mixed weather it manages 0.41 laps.
- It finished 0 of 15 races overall.
- LiDAR noise of ±10% makes inputs the network has never seen ("out of distribution"). Its outputs become meaningless, and here they meant "don't move".
- This is exactly the subject's warning: "a policy that only ever saw constant weather will not survive a downpour mid-lap."

---

## 4. Cross-cutting lessons (for the report)

1. **Stability beats speed of learning.** The biggest gains came from making updates smaller (lower learning rate, smaller network), not from reward tweaks. Watch `approx_kl` (target ~0.01–0.03) and `clip_fraction` (< 0.3).
2. **Evaluate the right checkpoint.** Most runs were better at 1M steps than at 3M. Saving the best checkpoint according to a periodic evaluation would improve almost every row of the table.
3. **The reward defines behaviour, not just the objective.** Removing smoothness gave oscillation (R01, R03). Adding speed gave a misaligned objective (R04). Over-weighting crashes gave timid driving that collapsed (R02).
4. **Domain randomization is mandatory**, not optional (D01).
5. **Seed variance is large.** Conclusions need several seeds. We have 3 for the baseline only.
6. **Generalization is partial.** The best drivers complete laps on the unseen Oschersleben track (H01 finished it in dry conditions), but held-out laps (about 1.3) are still below training-track laps.
7. **Hardest spots:** Monza's first chicane (about 17% of the lap) and an early Silverstone corner (about 18%) cause most DNFs across all runs. They are the obvious targets for further training.

---

## 5. Caveats

- One seed per variant (three for the baseline). Only large effects are claimed.
- 3M steps is a small budget. Rankings might change with longer training.
- "Train minutes" in `results_table.md` are not comparable between runs. From R03 onwards, 2–4 runs shared the CPU (alone: about 7.5 min per run; shared: 10–18 min).
- Evaluation races are deterministic and start from the official grid. Each track and condition is a single race, so 15 races per driver means each percentage step is 6.7 points.
- Simulator quirks noticed:
  - The lap odometer sometimes books an extra lap (`laps_done` = 4.0 or 3.09 in some races).
  - Off-track detection uses a default 1.5 m half-width, because `set_map()` resets the CSV widths. Wall contact always comes first in practice.
- `env_simulation._update_friction()` is a no-op, so weather is applied by our wrapper (`env.py::_set_weather`, `evaluate.py::set_weather`). This changes `mu` through `update_params` and the module's `_LIDAR_NOISE`.

---

## 6. Next experiments (proposed, not run yet)

| Id | Idea | Why |
|---|---|---|
| N1 | lr 1e-4, seeds 1 and 2 | Confirm H01 is not luck |
| N2 | lr 1e-4 + 64×64 | Combine the two best changes |
| N3 | Linear LR decay 3e-4 → 0, or `target_kl=0.02` | Fixes the late-training collapse directly |
| N4 | Best-checkpoint saving (eval callback every 250k steps) | Keeps the 1M-step peak |
| N5 | Longer training (10M) with N3 | 3M is short for 4 tracks |
| N6 | Train on 8+ tracks | Generalization to unseen tracks |
| N7 | SAC with the same budget | Off-policy comparison (`train.py --algo sac` is ready) |
| N8 | w_crash 25, w_speed 0, w_steer_rate 0.2 | Fine-tune the reward around the baseline |

---

## 7. How to reproduce or add a run

```bash
cd rl
../.venv/bin/python train.py --name X01_my_test --set env.w_crash=20 algo.learning_rate=1e-4 --notes "what I changed"
../.venv/bin/python summarize_runs.py      # refreshes runs/results_table.md and runs/comparison.png
../.venv/bin/python test_parity.py ../runs/X01_my_test/submission
```

Then add a line to section 2 and a paragraph to section 3. Record what you changed, what you expected, what happened, and why.
