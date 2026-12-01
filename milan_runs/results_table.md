| run | change | train min | train laps/ep | train crash % | finish all (15) | laps all /3 | finish dry | finish rain | finish mixed | held-out laps /3 | 3-lap time dry (s) | mean v (m/s) | steer jerk (rad/step) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B00_baseline_2M | baseline with only 2M steps (training budget comparison) | 4.8 | 0.73 | 92 | 20% | 0.97 | 20% | 20% | 20% | 0.37 | 107.9 | 6.45 | 0.0234 |
| D01_no_DR | no weather randomisation (always dry) | 16.1 | 0.32 | 96 | 0% | 0.52 | 0% | 0% | 0% | 0.24 | – | 2.12 | 0.0149 |
| E00_baseline | baseline: default reward, lr 3e-4, 256x256, stack 3, DR on | 7.3 | 0.90 | 94 | 13% | 1.26 | 20% | 0% | 20% | 0.86 | 110.2 | 5.27 | 0.0183 |
| E00_baseline_s1 | baseline, seed 1 | 7.3 | 0.70 | 88 | 20% | 1.33 | 20% | 20% | 20% | 1.68 | 110.0 | 6.94 | 0.0318 |
| E00_baseline_s2 | baseline, seed 2 | 7.4 | 0.52 | 98 | 7% | 0.90 | 20% | 0% | 0% | 0.47 | 157.0 | 6.14 | 0.0190 |
| H01_lr1e-4 | learning rate 3e-4 -> 1e-4 | 14.8 | 1.55 | 47 | 47% | 2.16 | 60% | 40% | 40% | 1.30 | 127.6 | 8.72 | 0.0226 |
| H02_lr1e-3 | learning rate 3e-4 -> 1e-3 | 14.8 | 0.18 | 100 | 0% | 0.34 | 0% | 0% | 0% | 0.21 | – | 5.42 | 0.0688 |
| H03_small_net | network 256x256 -> 64x64 | 11.4 | 0.99 | 83 | 47% | 1.81 | 80% | 20% | 40% | 1.31 | 137.2 | 8.25 | 0.0480 |
| H04_gamma095 | discount 0.99 -> 0.95 (1 s horizon) | 17.8 | 0.69 | 95 | 20% | 1.08 | 20% | 20% | 20% | 0.71 | 105.7 | 6.61 | 0.0202 |
| M01_no_stack | no frame stacking (n_stack=1, no memory) | 18.5 | 0.90 | 81 | 20% | 1.42 | 40% | 20% | 0% | 1.11 | 171.0 | 7.65 | 0.0432 |
| R01_no_smooth | no steering-rate penalty | 7.6 | 0.61 | 95 | 13% | 1.03 | 20% | 0% | 20% | 1.77 | 240.9 | 5.24 | 0.0405 |
| R02_high_crash | crash penalty 10 -> 50 | 9.8 | 0.34 | 100 | 0% | 0.41 | 0% | 0% | 0% | 0.53 | – | 4.90 | 0.0312 |
| R03_progress_only | progress only: no crash/lap/smooth terms | 16.0 | 0.56 | 99 | 7% | 0.87 | 0% | 0% | 20% | 0.72 | – | 5.72 | 0.0935 |
| R04_speed_bonus | extra speed bonus w_speed=0.3 | 15.9 | 0.42 | 98 | 0% | 0.87 | 0% | 0% | 0% | 0.45 | – | 6.65 | 0.0314 |
