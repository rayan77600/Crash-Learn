# Crash-Learn Grand Prix

Crash-Learn is a Python racing simulator built on F1TENTH. This branch includes three trained agents, the training and evaluation scripts, and replays of each scenario.

| Agent | Scenario | Verified lap time |
| --- | --- | --- |
| driver1 | Solo on the example track | [54.40 s](recordings/scenarios/driver1_example.mp4) |
| driver2 | Solo on Oschersleben and Montreal | [68.50 s](recordings/scenarios/driver2_Oschersleben.mp4) and [74.10 s](recordings/scenarios/driver2_Montreal.mp4) |
| driver3 | Duel at Indianapolis from both starting slots | [83.60 s](recordings/scenarios/driver3_IMS_place1.mp4) and [82.45 s](recordings/scenarios/driver3_IMS_place2.mp4) |

The times are from the first evaluation run of each training scenario. The [training metrics](submission/training_metrics.json) include the parameters, both evaluation runs, and contact counts.

## Run the evaluation

From the repository root, build the Docker image and run the evaluation for all three agents.

```sh
docker compose build
docker compose run --rm sim python train_agents.py --evaluate
docker compose run --rm sim python verify_submission.py --submission submission --grandprix
```

To retrain the agents and export them to a new directory, run the training script with an explicit output path.

```sh
docker compose run --rm sim python train_agents.py --output /app/retrained-agents
```

See the [simulation instructions](INSTRUCTIONS.md) for recording and replay commands and the [French technical report](RAPPORT_CRASH_AND_LEARN.md) for simulator behavior.
