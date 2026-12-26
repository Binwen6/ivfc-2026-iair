"""Draw maneuvers returned by the planners on two hand-made layouts."""

import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from longtail_drive.perception.lidar import EGO_HALF_LENGTH as L
from longtail_drive.perception.lidar import EGO_HALF_WIDTH as W
from longtail_drive.planning.hybrid_astar import search, swept_clearance
from longtail_drive.planning.maneuver import plan_parallel

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42})
BLUE, PLUM, ORANGE = "#2F5AA0", "#97456F", "#C8752F"


def outline(x0, x1, y0, y1, step=0.12):
    xs, ys = np.arange(x0, x1 + 1e-6, step), np.arange(y0, y1 + 1e-6, step)
    return np.vstack([np.c_[xs, 0 * xs + y0], np.c_[xs, 0 * xs + y1], np.c_[0 * ys + x0, ys], np.c_[0 * ys + x1, ys]])


def body(x, y, h):
    c, s = math.cos(h), math.sin(h)
    return np.array([[L, W], [L, -W], [-L, -W], [-L, W]]) @ np.array([[c, s], [-s, c]]) + [x, y]


def draw(ax, cars, segments, start, end):
    for x0, x1, y0, y1 in cars:
        ax.add_patch(Polygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], fc="#F7DFCB", ec=ORANGE, lw=0.8))
    for poses, direction in segments:
        color = PLUM if direction < 0 else BLUE
        for p in poses[::8]:
            ax.add_patch(Polygon(body(*p), fc=color, ec=color, alpha=0.10, lw=0.3))
        ax.plot(poses[:, 0], poses[:, 1], color=color, lw=1.5)
    ax.add_patch(Polygon(body(*start), fill=False, ec="#23272F", lw=1))
    ax.add_patch(Polygon(body(*end), fill=False, ec="#23272F", lw=1, ls="--"))
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")


fig, axes = plt.subplots(2, 1, figsize=(3.35, 2.75))
# (a) reverse parallel parking, goal frame: the bay is centred on the origin
cars = [(-9.0, -4.05, -0.95, 0.95), (4.05, 9.0, -0.95, 0.95)]
pts = np.vstack([outline(*c) for c in cars])
score, R, xf, start, poses, clearance = plan_parallel(pts, 3.2, 0.9, 4.2)
draw(axes[0], cars, [(poses, -1)], (start[0], start[1], 0.0), poses[-1])
axes[0].set_title(f"(a) Two-arc reverse parking, clearance {clearance:.2f} m", fontsize=8)
# (b) back into a passing bay between two parked vehicles
cars = [(-9.6, -4.6, 1.75, 3.65), (4.6, 9.6, 1.75, 3.65), (-9.6, 12.0, -2.35, -2.1)]
pts = np.vstack([outline(*c) for c in cars])
goal = np.array([0.0, 2.7])
start = (7.4, -0.55, 0.0)
plan = search(pts, start, goal, 0.0, -1.35)
gap = min(swept_clearance(p, pts) for p, _ in plan)
draw(axes[1], cars, plan, start, plan[-1][0][-1])
axes[1].set_title(f"(b) Hybrid A* into a passing bay, clearance {gap:.2f} m", fontsize=8)
fig.tight_layout(pad=0.2, h_pad=0.6)
fig.savefig("maneuvers.pdf")
print("parking", R, round(float(xf), 2), round(clearance, 3), "bay", round(float(gap), 3))
