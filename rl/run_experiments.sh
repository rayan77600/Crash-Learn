#!/usr/bin/env bash
# Runs the experiment grid sequentially (one run at a time = fair wall-clock comparison).
# Each run: 3M PPO steps, 8 parallel envs, ~7 min on the M-series Mac. Skips runs already done.
cd "$(dirname "$0")"
PY=${PY:-../.venv/bin/python}   # in Docker: PY=python (set by the train service)
T=3000000
run () {  # name, notes, overrides...
  name=$1; notes=$2; shift 2
  if [ -f ../runs/$name/eval.json ]; then echo "skip $name"; return; fi
  echo "=== $name ($(date +%H:%M)) ==="
  $PY train.py --name "$name" --timesteps $T --n-envs 8 --notes "$notes" "$@" > ../runs/logs/$name.log 2>&1
  tail -1 ../runs/logs/$name.log
}
mkdir -p ../runs/logs

run E00_baseline "baseline: default reward, lr 3e-4, 256x256, stack 3, DR on"
# --- seed variance of the baseline (how much of a difference is just luck?) ---
run E00_baseline_s1 "baseline, seed 1" --seed 1
run E00_baseline_s2 "baseline, seed 2" --seed 2
# --- reward shaping ---
run R01_no_smooth     "no steering-rate penalty"          --set env.w_steer_rate=0
run R02_high_crash    "crash penalty 10 -> 50"            --set env.w_crash=50
run R03_progress_only "progress only: no crash/lap/smooth terms" --set env.w_crash=0 env.w_lap=0 env.w_steer_rate=0
run R04_speed_bonus   "extra speed bonus w_speed=0.3"     --set env.w_speed=0.3
# --- PPO hyper-parameters ---
run H01_lr1e-4        "learning rate 3e-4 -> 1e-4"        --set algo.learning_rate=1e-4
run H02_lr1e-3        "learning rate 3e-4 -> 1e-3"        --set algo.learning_rate=1e-3
run H03_small_net     "network 256x256 -> 64x64"          --set "algo.net_arch=[64,64]"
run H04_gamma095      "discount 0.99 -> 0.95 (1 s horizon)" --set algo.gamma=0.95
# --- observation / robustness ---
run M01_no_stack      "no frame stacking (n_stack=1, no memory)" --set env.n_stack=1
run D01_no_DR         "no weather randomisation (always dry)"    --set env.domain_rand=False
# echo "ALL DONE $(date +%H:%M)"
# --- follow-ups after reading the grid ---
# run H01_lr1e-4_s1     "learning rate 1e-4, seed 1 (is H01 luck?)" --seed 1 --set algo.learning_rate=1e-4
# run C01_lr1e-4_small  "combine best: lr 1e-4 + 64x64 network"     --set algo.learning_rate=1e-4 "algo.net_arch=[64,64]"
