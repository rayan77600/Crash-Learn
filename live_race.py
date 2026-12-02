"""live_race.py — visualisation live de plusieurs drivers sur la meme piste."""
import sys, math, importlib.util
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

ROOT = Path(__file__).resolve().parent
DRIVERS = sys.argv[1:] or ["driver1", "driver2"]
COLORS = ["#FF6B35", "#35A7FF", "#7CFF35", "#FF35E0"]
DT_MS = 50
CAR_LENGTH, CAR_WIDTH = 0.58, 0.31
BG = "#0D0D0D"
STATUS = {0: "DNF", 1: "actif", 2: "termine"}
N = len(DRIVERS)


def load_agent(driver):
    path = ROOT / "submission" / driver / "agent.py"
    spec = importlib.util.spec_from_file_location(f"agent_{driver}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Agent()


agents = [load_agent(d) for d in DRIVERS]

# ---- carte ----
map_yaml = Path(sim._MAP_YAML)
with open(map_yaml) as f:
    meta = yaml.safe_load(f)
res = float(meta["resolution"])
ox, oy = meta["origin"][:2]
img = np.asarray(Image.open(str(map_yaml).replace(".yaml", ".png")))
if img.ndim == 3:
    img = img[..., 0]
h, w = img.shape
extent = [ox, ox + w * res, oy, oy + h * res]

# ---- simulation ----
sim.reset(num_cars=N)
engine = sim._get_sim()
info = sim.get_step_info()
obs = [sim.get_obs(i) for i in range(N)]


def get_pose(i):
    s = engine._sim.agents[i].state
    return float(s[0]), float(s[1]), float(s[4])


last_pose = [get_pose(i) for i in range(N)]
trail_x = [[] for _ in range(N)]
trail_y = [[] for _ in range(N)]

# ---- dessin ----
fig, ax = plt.subplots(figsize=(13, 9))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.imshow(np.flipud(img), extent=extent, origin="lower", cmap="gray_r",
          alpha=0.9, interpolation="nearest")
ax.set_aspect("equal")
ax.set_xlim(extent[0], extent[1])
ax.set_ylim(extent[2], extent[3])
ax.axis("off")

corners = np.array([[CAR_LENGTH/2, CAR_WIDTH/2], [CAR_LENGTH/2, -CAR_WIDTH/2],
                    [-CAR_LENGTH/2, -CAR_WIDTH/2], [-CAR_LENGTH/2, CAR_WIDTH/2]])
LIDAR_ANGLES = np.linspace(-math.pi, math.pi, 100)

cars, trails, lidars = [], [], []
for i in range(N):
    p = Polygon(corners, closed=True, facecolor=COLORS[i], edgecolor="white",
                linewidth=1.2, zorder=5)
    ax.add_patch(p)
    cars.append(p)
    t, = ax.plot([], [], color=COLORS[i], alpha=0.6, linewidth=1.3, zorder=3)
    trails.append(t)
    lc = LineCollection([], colors=COLORS[i], linewidths=0.6, alpha=0.35, zorder=4)
    ax.add_collection(lc)
    lidars.append(lc)

telemetry = ax.text(0.02, 0.97, "", transform=ax.transAxes, color="white",
                    fontsize=10, family="monospace", va="top",
                    bbox=dict(facecolor=BG, edgecolor="#555555", alpha=0.85))

paused = False
finished = False
step_count = 0


def update(_):
    global info, obs, step_count, finished
    if paused or finished:
        return

    for i, agent in enumerate(agents):
        if info["agent_status"][i] != 1:
            continue
        try:
            speed, steer = agent.predict(obs[i], info)
        except Exception as e:
            print(f"Erreur agent {DRIVERS[i]} : {e}")
            speed, steer = 0.0, 0.0
        sim.apply_action(i, float(speed), float(steer))

    sim.simulation_step()
    info = sim.get_step_info()
    obs = [sim.get_obs(i) for i in range(N)]
    step_count += 1

    lines = [f"Step {step_count}  ({info['time_elapsed']:.1f} s)", ""]
    for i in range(N):
        status = info["agent_status"][i]
        if status == 1:                       # on ne met a jour la pose que si actif
            last_pose[i] = get_pose(i)
            trail_x[i].append(last_pose[i][0])
            trail_y[i].append(last_pose[i][1])
        x, y, th = last_pose[i]
        c, s = math.cos(th), math.sin(th)
        cars[i].set_xy(np.column_stack([corners[:, 0]*c - corners[:, 1]*s + x,
                                        corners[:, 0]*s + corners[:, 1]*c + y]))
        cars[i].set_alpha(1.0 if status == 1 else 0.35)
        trails[i].set_data(trail_x[i], trail_y[i])

        if status == 1:
            d = np.asarray(obs[i]["lidar"])
            ang = th + LIDAR_ANGLES
            seg = np.zeros((len(d), 2, 2))
            seg[:, 0, :] = [x, y]
            seg[:, 1, 0] = x + d * np.cos(ang)
            seg[:, 1, 1] = y + d * np.sin(ang)
            lidars[i].set_segments(seg)
        else:
            lidars[i].set_segments([])

        laps = len(info["lap_times"][i]) + info["max_progress"][i]
        lines.append(f"{DRIVERS[i]:8s} rang {info['ranks'][i]}  {STATUS[status]:8s} "
                     f"v={obs[i]['velocity']:4.1f}  tours={laps:.2f}")
    lines += ["", "SPACE: pause/play   ESC: quitter"]
    telemetry.set_text("\n".join(lines))

    if info["race_over"]:
        finished = True
        print("Course terminee.")
        for i in range(N):
            laps = len(info["lap_times"][i]) + info["max_progress"][i]
            print(f"  {DRIVERS[i]}: rang {info['ranks'][i]}, {STATUS[info['agent_status'][i]]}, "
                  f"tours={laps:.2f}, temps/tour={[round(t, 1) for t in info['lap_times'][i]]}")


def on_key(event):
    global paused
    if event.key == " ":
        paused = not paused
    elif event.key == "escape":
        plt.close(fig)


fig.canvas.mpl_connect("key_press_event", on_key)
fig.canvas.mpl_connect("close_event", lambda e: sim.close())
animation = FuncAnimation(fig, update, interval=DT_MS, blit=False, cache_frame_data=False)
print("SPACE = pause/play | ESC = quitter")
plt.show()