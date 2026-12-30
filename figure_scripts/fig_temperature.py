"""Fig. 6: right-class share and variety for different temperatures T = 1/beta of the qudit (d = 8, g = 3).

    python figure_scripts/fig_temperature.py
"""
import numpy as np

from style import COLUMN_WIDTH, DATA_SETS, plt, results, save, share_and_variety

fig, axes = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.1), sharex=True)
for name, title, colour, marker in DATA_SETS:
    fixed = sorted(results(f"training/fixed_temperature/{name}_d8_*.json"), key=lambda training: -training["beta"])
    temperatures = [1 / training["beta"] for training in fixed]
    values = share_and_variety(fixed, "g=3")
    ground = share_and_variety(results(f"training/ground_state/{name}_d8_*.json"), "g=3").mean(0)
    trained = np.mean([1 / training["beta"] for training in results(f"training/gibbs_state/{name}_d8_*.json")])
    print(f"{title}: ground state R, V = {ground.round(3)}, trained T = {trained:.1f}")
    for temperature, (share, variety) in zip(temperatures, values):
        print(f"  T = {temperature:.2f}: R = {share:.1f}, V = {variety:.3f}")
    for column, ax in enumerate(axes):
        ax.plot(temperatures, values[:, column], marker + "-", color=colour, ms=3.5, lw=1, label=title)
        ax.axhline(ground[column], color=colour, lw=0.8, ls=":")
        ax.axvline(trained, color=colour, lw=0.6, ls="--")
axes[0].set(xscale="log", ylabel="right class $R$ (%)", ylim=(0, 105))
axes[1].set(ylabel="variety $V$", xlabel=r"temperature $T=1/\beta$", ylim=(0, 0.6))
axes[0].legend(frameon=False, fontsize=7, loc="lower left")
for panel, ax in zip("ab", axes):
    ax.text(0.98, 0.06, f"({panel})", transform=ax.transAxes, ha="right")
fig.tight_layout(pad=0.4)
save(fig, "fig_temperature.pdf")
