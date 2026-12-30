"""Fig. 3: recall of test images from their upper half (d = 8, one training, first test image of each class).

The images are written by scripts/recall.py, see README.md.

    python figure_scripts/fig_recall.py
"""
import os

import numpy as np

from style import COLUMN_WIDTH, RESULTS, plt, save

plt.rcParams.update({"font.size": 7})
fig, axes = plt.subplots(9, 10, figsize=(COLUMN_WIDTH, 3.35),
                         gridspec_kw=dict(height_ratios=[1] * 4 + [0.35] + [1] * 4, wspace=0.04, hspace=0.04))
for ax in axes.flat:
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_linewidth(0.3)
for ax in axes[4]:
    ax.axis("off")

for first_row, name, title in ((0, "mnist", "(a) MNIST"), (5, "fashion", "(b) Fashion-MNIST")):
    ground, gibbs = [np.load(os.path.join(RESULTS, "recall", f"{name}_{state}_seed0_lower.npz")) for state in ("ground", "gibbs")]
    chosen = [np.where(ground["labels"] == k)[0][0] for k in range(10)]
    rows = (("input", ground["incomplete"]), ("ground", ground["restored"]), ("Gibbs", gibbs["restored"]),
            ("original", ground["original"]))
    for row, (label, images) in zip(axes[first_row:], rows):
        for ax, i in zip(row, chosen):
            ax.imshow(images[i].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
            if label == "input":
                ax.axhspan(13.5, 27.5, color="#C9D6E3", lw=0)
        row[0].set_ylabel(label, rotation=0, ha="right", va="center", labelpad=2)
    axes[first_row, 0].set_title(title, loc="left", fontsize=7, pad=2)
save(fig, "fig_recall.pdf", bbox_inches="tight", pad_inches=0.02, dpi=300)
