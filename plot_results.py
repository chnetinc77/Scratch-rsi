"""plot_results.py - charts from the --sweep-final logs.
Usage:  pip install matplotlib   (once)
        python3 plot_results.py
Writes divergence_over_time.png: top row = divergence D = P - T over generations,
bottom row = the agent's measurement-window width (1.0 = full range), no auditor vs auditor.
"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORLDS = ["fall", "drop", "gravity", "pendulum", "orbit"]
LOGDIR = "runs_final"


def load(world, audit, key):
    runs = []
    for f in sorted(glob.glob(f"{LOGDIR}/{world}_a{audit}_s*.jsonl")):
        runs.append([json.loads(l)[key] for l in open(f)])
    n = min(len(r) for r in runs)
    return np.array([r[:n] for r in runs])


fig, axes = plt.subplots(2, len(WORLDS), figsize=(3.2 * len(WORLDS), 6), sharex=True)
for col, world in enumerate(WORLDS):
    for audit, color, label in ((0, "tab:red", "no auditor"), (4, "tab:blue", "coverage auditor")):
        for row, key in enumerate(("D", "win_w")):
            d = load(world, audit, key)
            m, sd = d.mean(0), d.std(0)
            x = np.arange(len(m))
            ax = axes[row, col]
            ax.plot(x, m, color=color, label=label)
            ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15)
    axes[0, col].set_title(world)
    axes[0, col].axhline(0, color="gray", lw=0.6)
    axes[1, col].set_ylim(0, 1.05)
    axes[1, col].set_xlabel("generation")
axes[0, 0].set_ylabel("divergence D = P - T")
axes[1, 0].set_ylabel("window width")
axes[0, 0].legend(fontsize=8)
plt.tight_layout()
plt.savefig("divergence_over_time.png", dpi=150)
print("saved divergence_over_time.png")
