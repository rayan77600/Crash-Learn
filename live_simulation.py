
import os
import sys
import math
import importlib.util
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection

import env_simulation as sim


# ================= CONFIG =================

ROOT = Path(__file__).resolve().parent
AGENT_PATH = ROOT / "submission" / "driver1" / "agent.py"

DT_MS = 50
FOLLOW = False

CAR_LENGTH = 0.58
CAR_WIDTH = 0.31

BG = "#0D0D0D"
CAR_COLOR = "#FF6B35"


# ================= LOAD AGENT =================

spec = importlib.util.spec_from_file_location(
    "driver1_agent", AGENT_PATH
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

agent = module.Agent()

print("Driver1 ONNX loaded successfully!")


# ================= LOAD MAP =================

map_yaml = Path(sim._MAP_YAML)

with open(map_yaml) as f:
    meta = yaml.safe_load(f)

resolution = float(meta["resolution"])
ox, oy = meta["origin"][:2]

img = np.asarray(
    Image.open(str(map_yaml).replace(".yaml", ".png"))
)

if img.ndim == 3:
    img = img[..., 0]

h, w = img.shape

extent = [
    ox, ox + w * resolution,
    oy, oy + h * resolution
]


# ================= START SIMULATION =================

sim.reset(num_cars=1)

obs = sim.get_obs(0)
info = sim.get_step_info()

engine = sim._get_sim()

def get_pose():
    state = engine._sim.agents[0].state
    return float(state[0]), float(state[1]), float(state[4])


x, y, theta = get_pose()


# ================= DRAW WINDOW =================

fig, ax = plt.subplots(figsize=(13, 9))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)

ax.imshow(
    np.flipud(img),
    extent=extent,
    origin="lower",
    cmap="gray_r",
    alpha=0.9,
    interpolation="nearest"
)

ax.set_aspect("equal")
ax.set_xlim(extent[0], extent[1])
ax.set_ylim(extent[2], extent[3])
ax.axis("off")

corners = np.array([
    [ CAR_LENGTH/2,  CAR_WIDTH/2],
    [ CAR_LENGTH/2, -CAR_WIDTH/2],
    [-CAR_LENGTH/2, -CAR_WIDTH/2],
    [-CAR_LENGTH/2,  CAR_WIDTH/2],
])

car = Polygon(
    corners,
    closed=True,
    facecolor=CAR_COLOR,
    edgecolor="white",
    linewidth=1.2,
    zorder=5
)
ax.add_patch(car)

heading, = ax.plot(
    [], [], color="white", linewidth=2, zorder=6
)

trajectory, = ax.plot(
    [], [], color=CAR_COLOR, alpha=0.6,
    linewidth=1.3, zorder=3
)

lidar_lines = LineCollection(
    [], colors="#00DD66", linewidths=0.7,
    alpha=0.5, zorder=4
)
ax.add_collection(lidar_lines)

telemetry = ax.text(
    0.02, 0.97, "",
    transform=ax.transAxes,
    color="white",
    fontsize=11,
    family="monospace",
    va="top",
    bbox=dict(
        facecolor=BG,
        edgecolor="#555555",
        alpha=0.85
    )
)

# ================= LIVE STATE =================

paused = False
finished = False
step_count = 0

xs = []
ys = []

LIDAR_ANGLES = np.linspace(
    -math.pi, math.pi, 100
)

def update(frame):

    global obs, info, paused, finished, step_count

    if paused or finished:
        return car, heading, trajectory, lidar_lines, telemetry

    # AI prediction
    try:
        speed, steering = agent.predict(obs, info)
    except Exception as e:
        print("Agent error:", e)
        finished = True
        return car, heading, trajectory, lidar_lines, telemetry

    # Advance real physics
    sim.apply_action(0, float(speed), float(steering))
    sim.simulation_step()

    obs = sim.get_obs(0)
    info = sim.get_step_info()

    step_count += 1

    # Actual position from physics engine
    x, y, theta = get_pose()

    c = math.cos(theta)
    s = math.sin(theta)

    rotated = np.column_stack([
        corners[:, 0] * c - corners[:, 1] * s + x,
        corners[:, 0] * s + corners[:, 1] * c + y
    ])

    car.set_xy(rotated)

    heading.set_data(
        [x, x + 0.45*c],
        [y, y + 0.45*s]
    )

    xs.append(x)
    ys.append(y)

    trajectory.set_data(xs, ys)

    # Live LiDAR
    distances = np.asarray(obs["lidar"])

    angles = theta + LIDAR_ANGLES

    segments = np.zeros((100, 2, 2))

    segments[:, 0, :] = [x, y]
    segments[:, 1, 0] = x + distances * np.cos(angles)
    segments[:, 1, 1] = y + distances * np.sin(angles)

    lidar_lines.set_segments(segments)

    # Camera following
    #if FOLLOW:
       # ax.set_xlim(x - 15, x + 15)
        #ax.set_ylim(y - 15, y + 15)

    # Full track view — camera stays fixed
    #ax.set_xlim(extent[0], extent[1])
    #ax.set_ylim(extent[2], extent[3])
    cx = (extent[0] + extent[1]) / 2
    cy = (extent[2] + extent[3]) / 2

    zoom = 0.60

    width = (extent[1] - extent[0]) * zoom
    height = (extent[3] - extent[2]) * zoom

    ax.set_xlim(cx - width/2, cx + width/2)
    ax.set_ylim(cy - height/2, cy + height/2)

    status = info["agent_status"][0]

    telemetry.set_text(
        f"DRIVER 1 — LIVE AI\n"
        f"Step: {step_count}\n"
        f"Speed: {obs['velocity']:.2f} m/s\n"
        f"Steering: {steering:.3f}\n"
        f"Progress: {obs['progress']:.3f}\n"
        f"Lap: {obs['lap_count']}\n"
        f"Status: {'ACTIVE' if status == 1 else 'FINISHED / DNF'}\n"
        f"SPACE: Pause / Play\n"
        f"F: Follow camera\n"
        f"ESC: Exit"
    )

    if status != 1:
        finished = True
        print("Race ended. Status:", status)

    if step_count % 100 == 0:
        print(
            f"Step {step_count} | "
            f"Speed {obs['velocity']:.2f} | "
            f"Progress {obs['progress']:.3f}"
        )

    return car, heading, trajectory, lidar_lines, telemetry


def on_key(event):

    global paused, FOLLOW

    if event.key == " ":
        paused = not paused
        print("PAUSED" if paused else "PLAYING")

    elif event.key == "f":
        FOLLOW = not FOLLOW

    elif event.key == "escape":
        plt.close(fig)


def on_close(event):
    sim.close()


fig.canvas.mpl_connect("key_press_event", on_key)
fig.canvas.mpl_connect("close_event", on_close)

animation = FuncAnimation(
    fig,
    update,
    interval=DT_MS,
    blit=False,
    cache_frame_data=False
)

print("LIVE SIMULATION STARTED!")
print("SPACE = Pause / Play | F = Follow | ESC = Exit")

plt.show()
