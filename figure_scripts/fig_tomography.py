"""Fig. 7: training with gradients from a finite number M of measurements of each observable (MNIST, d = 8, g = 3).

    python figure_scripts/fig_tomography.py
"""
import numpy as np

from style import BLUE, COLUMN_WIDTH, GREY, ORANGE, plt, results, save, share_and_variety

trainings = results("tomography/mnist_d8_tomography_M*_seed*.json")
numbers = sorted({t["measurements"] for t in trainings} - {0}) + [0]
reference = share_and_variety(results("training/ground_state/mnist_d8_*.json"), "g=3").mean(0)

# the exact expectation values have no finite M and are shown on a separate axis
fig, axes = plt.subplots(2, 2, figsize=(COLUMN_WIDTH, 2.8), sharex="col", sharey="row",
                         gridspec_kw={"width_ratios": (5, 1), "wspace": 0.05, "hspace": 0.12})
fig.subplots_adjust(left=0.145, right=0.985, bottom=0.135, top=0.985)
for number in numbers:
    values = np.array([[100 * t["R"], t["V"], 100 * t["accuracy"]] for t in trainings if t["measurements"] == number])
    print(f"M = {number or 'exact'}: {len(values)} trainings, R, V, accuracy = {values.mean(0).round(3)}"
          f" +- {values.std(0, ddof=1).round(3)}")
    offsets = np.arange(len(values)) - (len(values) - 1) / 2
    x = number * 10 ** (0.08 * offsets) if number else 0.5 + 0.2 * offsets
    share, variety = axes[:, 0 if number else 1]
    share.plot(x, values[:, 0], "o", color=BLUE, ms=3.5, label="right class $R$")
    share.plot(x, values[:, 2], "s", color=ORANGE, ms=3.5, mfc="white", label="classification of test images")
    variety.plot(x, values[:, 1], "o", color=BLUE, ms=3.5)
for row, value in zip(axes, reference):
    for ax in row:
        ax.axhline(value, color=GREY, lw=0.8, ls=":", zorder=0)
    row[1].set_facecolor("#EDF3F7")
    row[1].tick_params(left=False, bottom=False)
axes[0, 0].set(ylabel="share (%)", ylim=(86, 101.5), yticks=(90, 95, 100))
axes[1, 0].set(ylabel="variety $V$", ylim=(0, 0.3), xscale="log", xlim=(50, 20000),
               xlabel="number of measurements $M$ of each observable")
axes[1, 0].set_xticks([100, 1000, 10000])
axes[1, 0].minorticks_off()
axes[1, 1].set(xlim=(0, 1))
axes[1, 1].set_xticks([0.5], ["exact"])
axes[0, 0].tick_params(bottom=False)
fig.align_ylabels(axes[:, 0])
handles, labels = axes[0, 0].get_legend_handles_labels()
axes[0, 0].legend(handles[:2], labels[:2], frameon=False, fontsize=7, loc="lower right")
for panel, ax in zip("ab", axes[:, 0]):
    ax.text(0.02, 0.06, f"({panel})", transform=ax.transAxes)
save(fig, "fig_tomography.pdf")
