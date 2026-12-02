"""race_test.py — Multi-driver race with DNF diagnostics."""

import os
import sys
import importlib.util
import env_simulation as sim

DRIVERS = sys.argv[1:] or ["driver1", "driver2"]
MAX_STEPS = 6000

STATUS = {
    0: "DNF",
    1: "actif",
    2: "termine"
}


def load_agent(driver):
    path = os.path.join("submission", driver, "agent.py")

    spec = importlib.util.spec_from_file_location(
        f"agent_{driver}", path
    )

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    return mod.Agent()


agents = [load_agent(d) for d in DRIVERS]

sim.reset(num_cars=len(agents))
info = sim.get_step_info()

# Diagnostic counters
wall_seen = [False] * len(agents)
stag_seen = [False] * len(agents)
dnf_step = [None] * len(agents)

try:
    for _ in range(MAX_STEPS):

        for i, agent in enumerate(agents):
            if info["agent_status"][i] != 1:
                continue

            speed, steer = agent.predict(
                sim.get_obs(i), info
            )

            sim.apply_action(i, speed, steer)

        sim.simulation_step()
        info = sim.get_step_info()

        # Record diagnostic information
        for i in range(len(agents)):
            wall_seen[i] |= bool(
                info["collisions"]["wall"][i]
            )

            stag_seen[i] |= bool(
                info["stagnation"][i]
            )

            if (
                info["agent_status"][i] == 0
                and dnf_step[i] is None
            ):
                dnf_step[i] = info["step_count"]

        if info["race_over"]:
            break

    print(
        f"\n=== Course : {info['step_count']} pas "
        f"({info['time_elapsed']:.1f} s) ==="
    )

    for i, d in enumerate(DRIVERS):
        laps = (
            len(info["lap_times"][i])
            + info["max_progress"][i]
        )

        print(
            f"{d:10s} "
            f"rang={info['ranks'][i]}  "
            f"{STATUS[info['agent_status'][i]]:8s} "
            f"tours={laps:.2f}  "
            f"temps/tour="
            f"{[round(t, 1) for t in info['lap_times'][i]]}"
        )

    print("\n=== Diagnostic DNF ===")

    for i, d in enumerate(DRIVERS):
        print(
            f"{d:10s} "
            f"wall={wall_seen[i]}  "
            f"stagnation={stag_seen[i]}  "
            f"DNF_step={dnf_step[i]}"
        )

finally:
    sim.close()
