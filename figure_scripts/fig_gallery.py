"""Fig. 4: test images and generated images (d = 8, g = 3), and the variety for different numbers of levels.

The first four generated images of each class are shown. They are stored with the trained qudits, see README.md.

    python figure_scripts/fig_gallery.py
"""
import glob
import os

import numpy as np

from style import COLUMN_WIDTH, DATA_SETS, MODELS, RESULTS, plt, results, save, share_and_variety
from common import N_CLASSES, load_data

N_SHOWN = 4


def mosaic(images):
    """One picture of the images (class, number, pixel) with one row for each class."""
    return np.concatenate([np.concatenate([image.reshape(28, 28) for image in row], 1) for row in images], 0)


plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.8})
fig = plt.figure(figsize=(COLUMN_WIDTH, 6.7))
for row, (name, title, _, _) in enumerate(DATA_SETS):
    data, rng = load_data(name), np.random.default_rng(0)
    pictures = [[data.x_test[data.y_test == k][rng.permutation((data.y_test == k).sum())[:N_SHOWN]] for k in range(N_CLASSES)]]
    for state in ("ground", "gibbs"):
        generated = np.load(os.path.join(MODELS, f"{name}_d8_{state}_seed0.npz"))["generated, g=3"]
        pictures.append(generated.reshape(N_CLASSES, -1, 784)[:, :N_SHOWN])
    for column, (images, heading) in enumerate(zip(pictures, ("test images", "ground state", "Gibbs state"))):
        ax = fig.add_axes([0.005 + 0.332 * column, 0.606 - 0.390 * row, 0.326, 0.368])
        ax.imshow(mosaic(images), cmap="gray_r", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(heading, fontsize=7, pad=2)
        ax.axis("off")

ax = fig.add_axes([0.13, 0.052, 0.85, 0.135])
for name, title, colour, marker in DATA_SETS:
    points = []
    for d in (2, 3, 4, 6, 8, 12, 16):
        pattern = f"training/ground_state/{name}_d{d}_*.json"
        if glob.glob(os.path.join(RESULTS, pattern)):
            variety = share_and_variety(results(pattern), "g=3")[:, 1]
            points.append((d, variety.mean(), variety.std(ddof=1) if len(variety) > 1 else 0))
            print(f"{title}, d = {d}, {len(variety)} trainings: V = {points[-1][1]:.3f} +- {points[-1][2]:.3f}")
    levels, mean, deviation = np.array(points).T
    ax.errorbar(levels, mean, yerr=deviation, fmt=marker + "-", color=colour, ms=3, lw=1, capsize=2, label=title)
ax.set_xlabel("number of levels $d$", labelpad=1)
ax.set(ylabel="variety $V$", xticks=[2, 3, 4, 6, 8, 12, 16], ylim=(0, None))
ax.tick_params(length=2)
ax.legend(frameon=False, loc="lower right")
for label, height in (("(a)", 0.982), ("(b)", 0.592), ("(c)", 0.193)):
    fig.text(0.005, height, label, fontsize=8)
save(fig, "fig_gallery.pdf", dpi=300)
