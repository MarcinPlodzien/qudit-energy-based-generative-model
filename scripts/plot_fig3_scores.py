"""Fig. 3: reconstruction error and scores of the generated images versus the qudit dimension d.

(a) relative reconstruction error of the test images, (b) variety V, (c) kernel-distance ratio delta_MMD and
(d) conditional accuracy of the generated images, for MNIST (blue circles) and Fashion-MNIST (orange squares).
Horizontal lines in the colour of each data set: the Gaussian samples before the ground-state map (dotted), further
training images of each class (thin solid) and the mean image of each class (dashed, panel c).

Reads results/encoder_<dataset>_d<d>_w0.npz and results/variety_mmd_<dataset>.npz (scripts/score_variety_mmd.py).
Output: figures/fig3_encoding_and_scores.pdf and .png.
Run:  python scripts/plot_fig3_scores.py
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qudit_ebm.figure_style import BLUE, GREY, ONE_COLUMN, ORANGE, panel_label, use_paper_style  # noqa: E402
from repository_paths import DATASETS, FIGURES, RESULTS, encoder_file  # noqa: E402

NAMES = {"mnist": "MNIST", "fashion": "Fashion-MNIST"}
STYLES = {"mnist": (BLUE, "o"), "fashion": (ORANGE, "s")}
V, MMD, ACC = 0, 1, 2                                        # columns of the stored scores


def main():
    use_paper_style()
    fig, axes = plt.subplots(4, 1, figsize=(ONE_COLUMN, 5.6), sharex=True, constrained_layout=True)
    for dataset in DATASETS:
        color, marker = STYLES[dataset]
        z = np.load(RESULTS / f"variety_mmd_{dataset}.npz")
        dims = z["dims"]
        errors = [float(np.load(encoder_file(dataset, d))["test_error"]) for d in dims]
        axes[0].plot(dims, errors, "-", marker=marker, color=color, label=NAMES[dataset])
        for axis, column in ((axes[1], V), (axes[2], MMD), (axes[3], ACC)):
            axis.plot(dims, z["generated"][:, column], "-", marker=marker, color=color)
            axis.axhline(z["gaussian"][column], color=color, linestyle=":", linewidth=1.0, zorder=0)
        for axis, column in ((axes[1], V), (axes[2], MMD)):
            axis.axhline(z["held_out_real"][column], color=color, linestyle="-", linewidth=0.6, alpha=0.7, zorder=0)
        axes[2].axhline(z["class_mean"][MMD], color=color, linestyle="--", linewidth=0.8, zorder=0)
    axes[0].set_ylabel("reconstruction\nerror")
    axes[1].set_ylabel(r"variety $\mathcal{V}$")
    axes[2].set_ylabel(r"$\delta_{\rm MMD}$")
    axes[3].set_ylabel("conditional\naccuracy")
    handles = [axes[3].plot([], [], ":", color=GREY, linewidth=1.0, label="Gaussian samples")[0],
               axes[3].plot([], [], "-", color=GREY, linewidth=0.6, label="further training images")[0],
               axes[3].plot([], [], "--", color=GREY, linewidth=0.8, label="class mean")[0]]
    axes[0].legend(loc="upper right")
    axes[3].legend(handles=handles, loc="lower right", fontsize=7)
    axes[0].set_ylim(0, 0.9)
    axes[1].set_ylim(0, 1.12)
    axes[2].set_yscale("log")
    axes[3].set_ylim(0, 1.04)
    axes[3].set_xscale("log", base=2)
    ticks = sorted({int(d) for dataset in DATASETS for d in np.load(RESULTS / f"variety_mmd_{dataset}.npz")["dims"]})
    axes[3].set_xticks(ticks)
    axes[3].set_xticklabels([str(t) for t in ticks])
    axes[3].xaxis.set_minor_locator(plt.NullLocator())
    axes[3].set_xlabel(r"qudit dimension $d$")
    for axis, label, x, y in zip(axes, ("(a)", "(b)", "(c)", "(d)"), (0.035, 0.035, 0.9, 0.035), (0.12, 0.55, 0.8, 0.6)):
        panel_label(axis, label, x=x, y=y)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig3_encoding_and_scores.pdf")
    fig.savefig(FIGURES / "fig3_encoding_and_scores.png", dpi=150)
    print("saved", FIGURES / "fig3_encoding_and_scores.pdf")


if __name__ == "__main__":
    main()
