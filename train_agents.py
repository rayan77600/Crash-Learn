"""Entraîne trois pilotes par imitation et amélioration PPO, puis exporte en ONNX."""

import argparse
import copy
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

import env_simulation as sim
from agent_loader import validate_and_load_agent
from pilot_runtime import FEATURE_COUNT, SPEED_CENTER, SPEED_SCALE, STEERING_LIMIT
from pilot_runtime import decode_action, features
from rl_env import compute_reward


@dataclass(frozen=True)
class Scenario:
    circuit: str
    steps: int
    opponent: bool = False
    slot: int = 0


@dataclass(frozen=True)
class Config:
    seed: int
    scenarios: tuple[Scenario, ...]
    width: int
    expert_speed: float
    imitation_lr: float
    imitation_epochs: int
    batch: int
    ppo_lr: float
    discount: float
    exploration: float
    ppo_rounds: int
    recovery_samples: int = 0


CONFIGS = {
    "driver1": Config(41, (Scenario("example", 1500),),
                      96, 3.0, 0.0015, 85, 128, 0.00006, 0.98, 0.040, 2, recovery_samples=3),
    "driver2": Config(42, (Scenario("Oschersleben", 2100), Scenario("Montreal", 2200)),
                      160, 4.0, 0.001, 75, 192, 0.00008, 0.99, 0.055, 3, recovery_samples=1),
    "driver3": Config(43, (Scenario("IMS", 2150, True), Scenario("IMS", 2150, True, 1)),
                      128, 3.6, 0.0012, 70, 160, 0.00005, 0.995, 0.045, 3, recovery_samples=2),
}


class Actor(nn.Sequential):
    def __init__(self, width):
        super().__init__(nn.Linear(FEATURE_COUNT, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, 2), nn.Tanh())


class Expert:
    """Pure Pursuit sur la ligne centrale, utilisé pour produire les démonstrations."""

    def __init__(self):
        points = sim._get_sim()._waypoints
        if np.linalg.norm(points[0] - points[-1]) > 1e-6:
            points = np.vstack((points, points[0]))
        self.points = points
        self.arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        self.wheelbase = sim._PARAMS["lf"] + sim._PARAMS["lr"]

    def action(self, state, speed_limit, lane=0.0):
        x, y, _, speed, heading = state[:5]
        nearest = np.argmin(np.sum((self.points[:-1] - (x, y)) ** 2, axis=1))
        lookahead = 0.70 + max(0.0, speed) * 0.26
        along = (self.arc[nearest] + lookahead) % self.arc[-1]
        target = np.array([np.interp(along, self.arc, axis) for axis in self.points.T])
        segment = np.searchsorted(self.arc, along, side="right") - 1
        tangent = self.points[segment + 1] - self.points[segment]
        tangent_norm = np.linalg.norm(tangent)
        if lane and tangent_norm > 0.0:
            target += lane * np.array([-tangent[1], tangent[0]]) / tangent_norm
        dx, dy = target - (x, y)
        lateral = -math.sin(heading) * dx + math.cos(heading) * dy
        curvature = 2.0 * lateral / max(dx * dx + dy * dy, 0.04)
        steering = math.atan(self.wheelbase * curvature)
        speed = speed_limit / (1.0 + 0.35 * abs(curvature))
        return np.clip([(speed - SPEED_CENTER) / SPEED_SCALE, steering / STEERING_LIMIT],
                       -1.0, 1.0).astype(np.float32)


def episode(scenario, config, decision, *, expert_labels=False, augment=None, evaluation_seed=None):
    if sim.get_current_map() != scenario.circuit:
        # La recréation charge aussi les largeurs propres au circuit.
        sim.close()
        sim.set_map(scenario.circuit)
    simulation = sim._get_sim()
    if evaluation_seed is not None:
        simulation._rng = np.random.default_rng(evaluation_seed)
        simulation._last_scan_noise = None
    sim.reset(num_cars=2 if scenario.opponent else 1)
    engine = simulation._sim
    expert = Expert() if expert_labels or scenario.opponent else None
    slot = scenario.slot
    lane = -0.30 if slot == 0 else 0.30
    info = sim.get_step_info()
    progress = 0.0
    wall_hits = 0
    vehicle_hits = 0

    for step in range(1, scenario.steps + 1):
        obs = sim.get_obs(slot)
        state = features(obs)
        car = engine.agents[slot]
        label = None
        if expert_labels:
            label = expert.action(car.state, config.expert_speed, lane if scenario.opponent else 0.0)
        if augment is not None and step % 2 == 0:
            augment(obs, simulation, car, expert, slot, lane if scenario.opponent else 0.0)
        action, feedback = decision(state, label)
        sim.apply_action(slot, *decode_action(action))
        if scenario.opponent and info["agent_status"][1 - slot] == 1:
            opponent_action = expert.action(engine.agents[1 - slot].state, 2.3, lane=-lane)
            sim.apply_action(1 - slot, *decode_action(opponent_action))
        sim.simulation_step()
        info = sim.get_step_info()
        progress += info["progress_delta"][slot]
        wall_hits += info["collisions"]["wall"][slot]
        vehicle_hits += info["collisions"]["vehicle"][slot]
        lap_times = info["lap_times"][slot]
        dnf = info["agent_status"][slot] == 0
        if feedback is not None:
            reward = compute_reward(info, slot) - (5.0 if dnf and not info["stagnation"][slot] else 0.0)
            feedback(reward, dnf or bool(lap_times))
        if dnf or lap_times:
            break

    return {
        "circuit": scenario.circuit, "cars": 2 if scenario.opponent else 1,
        "slot": slot, "steps": step, "progress": round(progress, 5),
        "lap_seconds": lap_times[0] if lap_times else None, "dnf": dnf,
        "wall_hit_steps": wall_hits, "vehicle_hit_steps": vehicle_hits,
        "rank": info["ranks"][slot],
    }


def actor_action(actor, state):
    with torch.inference_mode():
        return actor(torch.from_numpy(state)).numpy()


def recovery_samples(obs, simulation, car, expert, slot, lane, config, rng, dataset):
    """Échantillonne des déports et des erreurs de cap autour d'une pose de course."""
    for _ in range(config.recovery_samples):
        state = car.state.copy()
        lateral = rng.uniform(-0.65, 0.65)
        angle = rng.uniform(-0.24, 0.24)
        state[:2] += lateral * np.array([-math.sin(state[4]), math.cos(state[4])])
        state[4] += angle
        lidar = car.scan_simulator.scan(state[[0, 1, 4]], None)
        if lidar.min() < 0.17:
            continue
        perturbed = dict(obs)
        perturbed["lidar"] = lidar
        perturbed["progress"] = (simulation._compute_progress(*state[:2])
                                 - simulation._progress_start[slot]) % 1.0
        perturbed["opponents"] = {}
        cos_angle, sin_angle = math.cos(angle), math.sin(angle)
        for index, opponent in obs["opponents"].items():
            x, y = opponent["x_rel"], opponent["y_rel"] - lateral
            perturbed["opponents"][index] = dict(
                opponent, x_rel=cos_angle * x + sin_angle * y,
                y_rel=-sin_angle * x + cos_angle * y,
                yaw_rel=(opponent["yaw_rel"] - angle + math.pi) % (2 * math.pi) - math.pi,
            )
        dataset.append((features(perturbed), expert.action(state, config.expert_speed, lane)))


def demonstrate(actor, config, dataset, rng, execute_expert):
    for scenario in config.scenarios:
        def decision(state, label):
            dataset.append((state, label))
            if execute_expert or rng.random() < 0.18:
                noise = rng.normal(0.0, (0.025, 0.065)).astype(np.float32)
                return label + noise, None
            return actor_action(actor, state), None

        def augment(obs, simulation, car, expert, slot, lane):
            recovery_samples(obs, simulation, car, expert, slot, lane, config, rng, dataset)

        result = episode(scenario, config, decision, expert_labels=True,
                         augment=augment if config.recovery_samples else None)
        print("Démonstration", result, flush=True)


def imitate(actor, config, dataset, epochs):
    states, labels = (torch.from_numpy(np.stack(rows)) for rows in zip(*dataset))
    optimizer = torch.optim.Adam(actor.parameters(), lr=config.imitation_lr)
    for _ in range(epochs):
        for indices in torch.randperm(len(states)).split(config.batch):
            error = actor(states[indices]) - labels[indices]
            loss = (0.25 * error[:, 0].square() + error[:, 1].square()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def refine(actor, critic, config, rng, round_index):
    """Une collecte de trajectoire et des mises à jour PPO avec avantage GAE."""
    samples = []
    scenario = config.scenarios[round_index % len(config.scenarios)]
    sigma = config.exploration

    def decision(state, label):
        mean = actor_action(actor, state)
        action = rng.normal(mean, sigma).astype(np.float32)
        return action, lambda reward, terminal: samples.append((state, mean, action, reward, terminal))

    result = episode(scenario, config, decision)
    states, means, actions, rewards, terminals = map(np.asarray, zip(*samples))
    states, means, actions = map(torch.from_numpy, (states, means, actions))
    with torch.no_grad():
        values = critic(states).squeeze(1)
        advantages = torch.zeros_like(values)
        future = 0.0
        bootstrap = 0.0
        if not terminals[-1]:
            final_state = features(sim.get_obs(scenario.slot))
            bootstrap = critic(torch.from_numpy(final_state)).item()
        for i in reversed(range(len(values))):
            next_value = values[i + 1] if i + 1 < len(values) else bootstrap
            alive = float(not terminals[i])
            delta = rewards[i] + config.discount * next_value * alive - values[i]
            future = delta + config.discount * 0.95 * alive * future
            advantages[i] = future
        returns = values + advantages
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)
        old_logp = -0.5 * ((actions - means) / sigma).square().sum(dim=1)

    optimizer = torch.optim.Adam([
        {"params": actor.parameters(), "lr": config.ppo_lr},
        {"params": critic.parameters(), "lr": 0.001},
    ])
    for _ in range(4):
        for indices in torch.randperm(len(states)).split(config.batch):
            logp = -0.5 * ((actions[indices] - actor(states[indices])) / sigma).square().sum(dim=1)
            ratio = torch.exp(logp - old_logp[indices])
            advantage = advantages[indices]
            policy = -torch.minimum(ratio * advantage, ratio.clamp(0.85, 1.15) * advantage).mean()
            value = nn.functional.mse_loss(critic(states[indices]).squeeze(1), returns[indices])
            optimizer.zero_grad()
            (policy + 0.5 * value).backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            optimizer.step()
    print("Collecte PPO", result, flush=True)


def score(results):
    return (sum(row["lap_seconds"] is not None for row in results),
            sum(min(1.0, row["progress"]) for row in results),
            -sum(row["vehicle_hit_steps"] + row["wall_hit_steps"] for row in results),
            -sum(row["steps"] for row in results))


def evaluate(config, session, seed_offset=0):
    def decision(state, label):
        return session.run(["action"], {"state": state[None, :]})[0][0], None

    return [episode(scenario, config, decision, evaluation_seed=config.seed + index + seed_offset)
            for index, scenario in enumerate(config.scenarios)]


def evaluate_export(config, directory, seed_offset=0):
    _, agent = validate_and_load_agent(directory)
    return evaluate(config, agent.session, seed_offset)


def onnx_model(actor):
    """Construit le graphe d'inférence en ONNX opset 17 et IR 8."""
    nodes, initializers = [], []
    incoming = "state"
    for i, layer in enumerate(actor):
        outgoing = "action" if i == len(actor) - 1 else f"layer_{i}"
        if isinstance(layer, nn.Linear):
            weight, bias = f"weight_{i}", f"bias_{i}"
            initializers.append(numpy_helper.from_array(layer.weight.detach().numpy(), weight))
            initializers.append(numpy_helper.from_array(layer.bias.detach().numpy(), bias))
            nodes.append(helper.make_node("Gemm", [incoming, weight, bias], [outgoing], transB=1))
        else:
            nodes.append(helper.make_node("Tanh", [incoming], [outgoing]))
        incoming = outgoing
    graph = helper.make_graph(
        nodes, "crashlearn_pilot",
        [helper.make_tensor_value_info("state", TensorProto.FLOAT, [1, FEATURE_COUNT])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, 2])], initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model


def train(name, config, output):
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    sim.close()
    actor = Actor(config.width)
    critic = nn.Sequential(nn.Linear(FEATURE_COUNT, 64), nn.Tanh(), nn.Linear(64, 1))
    dataset = []
    print(f"\n{name} — {config.scenarios}", flush=True)

    for _ in range(2):
        demonstrate(actor, config, dataset, rng, execute_expert=True)
    imitate(actor, config, dataset, epochs=config.imitation_epochs)
    best = None
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    for index in range(3 + config.ppo_rounds):
        if 0 < index < 3:
            demonstrate(actor, config, dataset, rng, execute_expert=False)
            imitate(actor, config, dataset, epochs=20)
        if index >= 3:
            actor.load_state_dict(best[2])
            refine(actor, critic, config, rng, round_index=index - 3)
        stage = f"imitation_{index}" if index < 3 else f"ppo_{index - 2}"
        session = onnxruntime.InferenceSession(
            onnx_model(actor).SerializeToString(), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        result = evaluate(config, session) + evaluate(config, session, seed_offset=200)
        print(stage, result, flush=True)
        if best is None or score(result) > best[0]:
            best = (score(result), stage, copy.deepcopy(actor.state_dict()))

    _, stage, weights = best
    actor.load_state_dict(weights)
    directory = output / name
    directory.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model(actor), directory / "model.onnx")
    shutil.copyfile(Path(__file__).with_name("pilot_runtime.py"), directory / "agent.py")
    # Mesure en boucle fermée avec le modèle ONNX livré.
    results = evaluate_export(config, directory)
    summary = {"config": asdict(config), "selected_stage": stage,
               "imitation_samples": len(dataset), "evaluation": results,
               "repeat_evaluation": evaluate_export(config, directory, seed_offset=200)}
    print("Modèle exporté", name, summary, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver", choices=["all", *CONFIGS], default="all")
    parser.add_argument("--output", type=Path, default=Path("submission"))
    parser.add_argument("--evaluate", action="store_true", help="Évalue les modèles ONNX existants.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    selection = CONFIGS if args.driver == "all" else {args.driver: CONFIGS[args.driver]}
    metrics_path = args.output / "training_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    try:
        for name, config in selection.items():
            if args.evaluate:
                print(name, json.dumps(evaluate_export(config, args.output / name), ensure_ascii=False))
                continue
            metrics[name] = train(name, config, args.output)
            metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    finally:
        sim.close()


if __name__ == "__main__":
    main()
