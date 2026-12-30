"""Fig. 8: right-class share against variety for the qudit (d = 8) and for modern Hopfield networks with 64 patterns.

    python figure_scripts/fig_memory.py
"""
from style import BLUE, COLUMN_WIDTH, GREEN, ORANGE, plt, results, save, share_and_variety
import numpy as np

QUDIT, MEMORY = ("g=1", "g=2", "g=3"), ("g=3", "g=10", "g=40")
CURVES = (  # label, files, label amplifications, line and marker, colour, colour of the symbols
    ("qudit, ground state", "training/ground_state/{}_d8_*.json", QUDIT, "o-", BLUE, BLUE),
    ("qudit, Gibbs state", "training/gibbs_state/{}_d8_*.json", QUDIT, "s-", ORANGE, ORANGE),
    ("memory, nearest pattern", "classical_memory/{}_memory_d64_ground_lr0.01_steps20000_*.json", MEMORY, "o:", BLUE, "white"),
    ("memory, lowest loss", "classical_memory/{}_memory_d64_gibbs_lr0.01_steps20000_*.json", MEMORY, "s--", ORANGE, "white"),
    ("memory, shorter training", "classical_memory/{}_memory_d64_gibbs_lr0.001_steps6000_*.json", MEMORY, "^--", GREEN, "white"),
)

fig, axes = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 4.3), sharex=True)
for panel, ax, name, title in zip("ab", axes, ("mnist", "fashion"), ("MNIST", "Fashion-MNIST")):
    for label, files, runs, fmt, colour, face in CURVES:
        trainings = results(files.format(name))
        values = np.array([share_and_variety(trainings, run) for run in runs])      # run, training, (R, V)
        (share, variety), (share_error, variety_error) = values.mean(1).T, values.std(1, ddof=1).T
        ax.errorbar(variety, share, xerr=variety_error, yerr=share_error, fmt=fmt, color=colour, mfc=face, ms=4, lw=1,
                    capsize=2, label=label)
        print(f"{title}, {label}, {len(trainings)} trainings: R = {share.round(1)}, V = {variety.round(3)}")
    ax.set(ylabel="right class $R$ (%)", ylim=(0, 105), xlim=(0, None))
    ax.text(0.03, 0.05, f"({panel}) {title}", transform=ax.transAxes)
constructed = results("classical_memory/constructed_memory.json")[0]["runs"]["600 steps"]
axes[0].plot([constructed["V"]], [100 * constructed["R"]], "*", color="k", ms=8, label="memory, constructed")
axes[1].set_xlabel("variety $V$")
handles, labels = axes[0].get_legend_handles_labels()
fig.tight_layout(pad=0.4, rect=(0, 0.11, 1, 1))
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=7)
save(fig, "fig_memory.pdf")
