"""Fig. 5: right-class share of qudits with fewer levels than classes, for two classifiers and three trainings.

    python figure_scripts/fig_levels.py
"""
import numpy as np

from style import COLUMN_WIDTH, DATA_SETS, plt, results, save

LEVELS = (2, 3, 4)

fig, axes = plt.subplots(1, 2, figsize=(COLUMN_WIDTH, 2.5), sharey=True)
for panel, ax, g in zip("ab", axes, (0, 3)):
    limits = [min(100, 10 * (d if g == 0 else d ** 2)) for d in LEVELS]
    position = -1.5
    for name, title, colour, marker in DATA_SETS:
        for classifier, face in (("regression", colour), ("network", "none")):
            for d, limit in zip(LEVELS, limits):
                rows = results(f"second_classifier/{name}_d{d}_ground_g{g}_seed*.json")
                shares = 100 * np.array([row[f"R_{classifier}"] for row in rows])
                ax.plot(np.full(len(shares), d + 0.17 * position), shares, marker, color=colour, mfc=face, ms=3.2,
                        mew=0.8, label=f"{title}, {classifier}" if d == 2 else None)
                print(f"g = {g}, {title}, {classifier}, d = {d}: {shares.round(1)}, limit {limit}")
            position += 1
    for d, limit in zip(LEVELS, limits):
        ax.plot([d - 0.4, d + 0.4], [limit, limit], "k--", lw=1, label="limit, commuting operators" if d == 2 else None)
    ax.set(xticks=LEVELS, xlim=(1.5, 4.5), ylim=(0, 104), xlabel="number of levels $d$")
    ax.text(0.05, 0.05, f"({panel}) $g={g}$", transform=ax.transAxes)
axes[0].set_ylabel("right class $R$ (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.tight_layout(pad=0.4, rect=(0, 0.2, 1, 1))
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=7)
save(fig, "fig_levels.pdf")
