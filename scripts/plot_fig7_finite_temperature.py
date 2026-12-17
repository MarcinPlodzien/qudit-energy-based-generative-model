"""Fig. 7: generation of MNIST digits at finite temperature.

(a) variety V and conditional accuracy and (b) kernel-distance ratio delta_MMD of the thermal map xbar_beta(z) versus
    beta times the median spectral gap of the Gaussian samples, at d = 32 (solid) and d = 8 (dashed), with the value of
    the class-mean generator of results/variety_mmd_mnist.npz (dashed grey);
(c), (d) the same scores after walk-jump sampling at d = 32 versus the number of Langevin steps, beta = 1000 (solid)
    and beta = 100 (dashed);
(e) thermal-map images of class two at d = 32 for several beta;
(f) walk (Langevin chain) and jump (ground-state map of the chain) images of class two at d = 32, beta = 1000.

Reads results/finite_temperature_mnist.npz (scripts/run_finite_temperature.py); score columns are named in its
`score_columns`. Output: figures/fig7_finite_temperature.pdf and .png.
Run:  python scripts/plot_fig7_finite_temperature.py
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qudit_ebm.figure_style import (BLUE, GREEN, GREY, ORANGE, TWO_COLUMNS, panel_label, show_image,  # noqa: E402
                                    use_paper_style)
from repository_paths import FIGURES, RESULTS  # noqa: E402

SCORES_TOP = (("variety", r"variety $\mathcal{V}$", BLUE, "o"), ("conditional_accuracy", "conditional accuracy", GREEN, "^"))
THERMAL_ROWS = (0.01, 0.03, 0.1, 0.3, np.inf)
LANGEVIN_SHOWN = (1000.0, 100.0)
STEP_ROWS = (0, 5, 20, 100, 500)
COLUMNS = 3


def as_picture(centred, mean):
    return np.clip(centred + mean, 0, 1).reshape(28, 28)


def image_grid(fig, spec, rows, row_labels, column_titles, mean):
    grid = spec.subgridspec(len(rows), len(rows[0]), wspace=0.04, hspace=0.06)
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in range(len(rows[0]))] for i in range(len(rows))])
    for i, row in enumerate(rows):
        for j, image in enumerate(row):
            show_image(axes[i, j], as_picture(image, mean))
        axes[i, 0].set_ylabel(row_labels[i], rotation=0, ha="right", va="center", labelpad=3)
    for j, title in column_titles:
        axes[0, j].set_title(title, fontsize=8, pad=3)
    return axes


def score_panels(fig, spec, x, curves, xlabel, xscale):
    """Two stacked axes over the same x: variety and accuracy on top, delta_MMD (log) below.

    curves: list of (scores (n, columns), column index map, linestyle, filled, label suffix or None).
    """
    grid = spec.subgridspec(2, 1, height_ratios=(1.6, 1.0), hspace=0.08)
    top, bottom = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    for scores, index, linestyle, filled, legend in curves:
        for key, name, color, marker in SCORES_TOP:
            top.plot(x, scores[:, index[key]], linestyle, marker=marker, color=color, mfc=color if filled else "white",
                     label=name if legend == "scores" else None)
        bottom.plot(x, scores[:, index["delta_MMD"]], linestyle, marker="s", color=ORANGE,
                    mfc=ORANGE if filled else "white")
    for axis in (top, bottom):
        if xscale == "log":
            axis.set_xscale("log")
        else:
            axis.set_xscale("symlog", linthresh=1)
            axis.set_xlim(-0.1, 700)
            axis.set_xticks([0, 1, 10, 100])
            axis.set_xticklabels(["0", "1", "10", "100"])
    top.tick_params(labelbottom=False)
    top.set_ylim(-0.04, 2.0)
    top.set_ylabel("score")
    bottom.set_yscale("log")
    bottom.yaxis.set_major_locator(plt.FixedLocator([1, 2, 5, 10]))
    bottom.yaxis.set_major_formatter(plt.FormatStrFormatter("%g"))
    bottom.yaxis.set_minor_formatter(plt.NullFormatter())
    bottom.set_ylabel(r"$\delta_{\rm MMD}$")
    bottom.set_xlabel(xlabel)
    return top, bottom


def main():
    use_paper_style()
    z = np.load(RESULTS / "finite_temperature_mnist.npz")
    index = {str(name): k for k, name in enumerate(z["score_columns"])}
    mean, betas, langevin_betas = z["mean"], z["thermal_betas"], z["langevin_betas"]
    snapshots = list(z["snapshots"])
    fig = plt.figure(figsize=(TWO_COLUMNS, 5.2), constrained_layout=True)
    outer = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.0))

    finite = np.isfinite(betas)
    curves, x = [], None
    for d, linestyle in ((32, "-"), (8, "--")):
        gap = z[f"d{d}_gap_quantiles"][1]
        scores = z[f"d{d}_thermal_scores"][finite]
        curves.append((scores, index, linestyle, d == 32, "scores" if d == 32 else None))
        x = betas[finite] * gap if x is None else x
    # both dimensions on their own beta * gap axis: draw them one by one
    grid = outer[0, 0]
    top, bottom = score_panels(fig, grid, betas[finite] * z["d32_gap_quantiles"][1], curves[:1],
                               r"$\beta\bar\Delta$  (inverse temperature times median gap)", "log")
    scores8 = z["d8_thermal_scores"][finite]
    x8 = betas[finite] * z["d8_gap_quantiles"][1]
    for key, name, color, marker in SCORES_TOP:
        top.plot(x8, scores8[:, index[key]], "--", marker=marker, color=color, mfc="white")
    bottom.plot(x8, scores8[:, index["delta_MMD"]], "--", marker="s", color=ORANGE, mfc="white")
    for axis in (top, bottom):
        axis.axvline(1.0, color=GREY, linewidth=0.6, linestyle=":")
    class_mean = float(np.load(RESULTS / "variety_mmd_mnist.npz")["class_mean"][1])
    bottom.axhline(class_mean, color=GREY, linewidth=0.8, linestyle="--", zorder=0)
    bottom.text(0.5, class_mean * 1.08, "class mean", color=GREY, fontsize=7, ha="left", va="bottom",
                transform=bottom.get_yaxis_transform())
    top.set_ylim(-0.04, 1.1)
    top.legend(loc="lower right", fontsize=7)
    dims = [bottom.plot([], [], "-", color=GREY, label=r"$d=32$")[0], bottom.plot([], [], "--", color=GREY, label=r"$d=8$")[0]]
    bottom.legend(handles=dims, loc="lower left", fontsize=7)
    panel_label(top, "(a)", x=0.04, y=0.88)
    panel_label(bottom, "(b)", x=0.92)

    rows, labels = [], []
    for beta in THERMAL_ROWS:
        k = int(np.flatnonzero(betas == beta)[0])
        rows.append(z["d32_thermal_examples"][k][:2 * COLUMNS])
        labels.append(r"$\beta=\infty$" if np.isinf(beta) else rf"$\beta={beta:g}$")
    axes = image_grid(fig, outer[0, 1], rows, labels, [], mean)
    panel_label(axes[0, 0], "(e)", x=-1.35, y=1.0)

    steps = np.array(snapshots, float)
    curves = []
    for beta, linestyle in zip(LANGEVIN_SHOWN, ("-", "--")):
        k = int(np.flatnonzero(langevin_betas == beta)[0])
        curves.append((z["d32_jump_scores"][k], index, linestyle, beta == LANGEVIN_SHOWN[0],
                       "scores" if beta == LANGEVIN_SHOWN[0] else None))
    top, bottom = score_panels(fig, outer[1, 0], steps, curves, "Langevin steps before the jump", "symlog")
    top.axhline(1.0, color=GREY, linewidth=0.6, linestyle=":")
    top.plot([], [], "-", color=GREY, label=r"$\beta=1000$")
    top.plot([], [], "--", color=GREY, label=r"$\beta=100$")
    top.legend(loc="upper left", fontsize=7)
    panel_label(top, "(c)", x=0.45, y=0.88)
    panel_label(bottom, "(d)", x=0.04)

    k = int(np.flatnonzero(langevin_betas == LANGEVIN_SHOWN[0])[0])
    rows, labels = [], []
    for step in STEP_ROWS:
        j = snapshots.index(step)
        rows.append(np.concatenate([z["d32_walk_examples"][k, j][:COLUMNS], z["d32_jump_examples"][k, j][:COLUMNS]]))
        labels.append(f"{step} steps")
    axes = image_grid(fig, outer[1, 1], rows, labels, [(1, "walk"), (COLUMNS + 1, "jump")], mean)
    panel_label(axes[0, 0], "(f)", x=-1.35, y=1.25)

    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig7_finite_temperature.pdf")
    fig.savefig(FIGURES / "fig7_finite_temperature.png", dpi=150)
    print("saved", FIGURES / "fig7_finite_temperature.pdf")


if __name__ == "__main__":
    main()
