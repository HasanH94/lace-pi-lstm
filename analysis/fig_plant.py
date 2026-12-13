"""Schematic of the plant of Section VII: horizontal two-link direct-drive arm whose inertial (or viscous friction)
coefficients switch among three hidden modes following a continuous-time Markov chain."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Arc, FancyBboxPatch
from analysis.tables import OUT, W1, BLUE, ORANGE, INK, INK2

plt.rcParams["mathtext.fontset"] = "dejavuserif"
fig, (ax, bx) = plt.subplots(1, 2, figsize=(W1, 1.75), gridspec_kw=dict(width_ratios=[1.25, 1]))
for a in (ax, bx):
    a.set_aspect("equal"); a.axis("off")

# ---- arm
q1, q2, l1, l2 = np.deg2rad(28), np.deg2rad(52), 1.0, 0.8
p0 = np.array([0.0, 0.0]); p1 = p0 + l1 * np.array([np.cos(q1), np.sin(q1)])
p2 = p1 + l2 * np.array([np.cos(q1 + q2), np.sin(q1 + q2)])
ax.add_patch(FancyBboxPatch((-0.28, -0.28), 0.56, 0.18, boxstyle="round,pad=0.01", fc="#d9d9d9", ec=INK2, lw=0.6))
for a_, b_ in ((p0, p1), (p1, p2)):
    ax.plot(*zip(a_, b_), color=BLUE, lw=6, solid_capstyle="round", zorder=2)
for p in (p0, p1):
    ax.add_patch(Circle(p, 0.085, fc="white", ec=INK, lw=0.9, zorder=3))
    ax.add_patch(Circle(p, 0.03, fc=INK, zorder=4))
ax.add_patch(Circle(p2, 0.11, fc=ORANGE, ec=INK, lw=0.6, zorder=3))           # payload
ax.text(*(p2 + [0.14, 0.04]), "payload\n(hidden)", fontsize=6, va="center")
# reference lines and joint angles
ax.plot([0, 0.55], [0, 0], color=INK2, lw=0.5, ls=":")
d = (p1 - p0) / l1
ax.plot([p1[0], p1[0] + 0.45 * d[0]], [p1[1], p1[1] + 0.45 * d[1]], color=INK2, lw=0.5, ls=":")
ax.add_patch(Arc(p0, 0.7, 0.7, theta1=0, theta2=np.rad2deg(q1), color=INK, lw=0.6))
ax.add_patch(Arc(p1, 0.6, 0.6, theta1=np.rad2deg(q1), theta2=np.rad2deg(q1 + q2), color=INK, lw=0.6))
ax.text(0.42, 0.08, "$q_1$", fontsize=7); ax.text(p1[0] + 0.2, p1[1] + 0.27, "$q_2$", fontsize=7)
ax.text(p0[0] - 0.32, p0[1] + 0.1, "$u_1$", fontsize=7, color=INK2)
ax.text(p1[0] - 0.05, p1[1] - 0.22, "$u_2$", fontsize=7, color=INK2)
ax.text(-0.3, -0.48, "horizontal plane, $G=0$;\njoint friction $f_{d1},f_{d2}$ (hidden)", fontsize=5.6, color=INK2, va="top")
ax.set_xlim(-0.4, 1.75); ax.set_ylim(-0.85, 1.75)

# ---- hidden modes (CTMC)
pos = {1: (0.0, 0.0), 2: (1.1, 0.0), 3: (0.55, 0.95)}
lab = {1: "light | low", 2: "nominal", 3: "heavy | high"}
for k, (x, y) in pos.items():
    bx.add_patch(Circle((x, y), 0.28, fc="white" if k != 2 else "#eaf2fc", ec=INK, lw=0.8))
    bx.text(x, y, f"$\\sigma={k}$", fontsize=6.5, ha="center", va="center")
    bx.text(x, y + (0.4 if k == 3 else -0.4), lab[k], fontsize=5.6, ha="center", va="center", color=INK2)
for i, j in ((1, 2), (2, 3), (3, 1)):
    for a_, b_, rad in ((i, j, 0.25), (j, i, 0.25)):
        A, B = np.array(pos[a_]), np.array(pos[b_]); u = (B - A) / np.linalg.norm(B - A)
        bx.add_patch(FancyArrowPatch(A + 0.31 * u, B - 0.31 * u, connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>", mutation_scale=6, lw=0.6, color=INK2))
bx.text(0.55, -0.62, "hidden mode $\\sigma(t)$: CTMC,\nrates $1/12\\,$s$^{-1}$ (dwell $6\\,$s)", fontsize=5.6,
        ha="center", va="top", color=INK2)
bx.set_xlim(-0.38, 1.48); bx.set_ylim(-1.1, 1.45)
fig.tight_layout(pad=0.2, w_pad=0.2)
fig.savefig(f"{OUT}/fig_plant.pdf"); fig.savefig(f"{OUT}/fig_plant_preview.png", dpi=250)
