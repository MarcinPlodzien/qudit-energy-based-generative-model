"""Figs. 4 and 5: generated MNIST digits and generated Fashion-MNIST images.

(a) one class: ten real test images of the class, set apart because they are shown only for comparison, then ten
Gaussian samples z of the class and their generated images xbar(z) at every qudit dimension (one sample per column); (b) generated images at d = 32, one row per class.
Fig. 4 shows the digit 2 of MNIST, Fig. 5 the class "sneaker" of Fashion-MNIST.

Reads results/gaussian_samples_<dataset>.npz and results/conditional_<dataset>_d<d>.npz.
Output: figures/fig4_generated_mnist.pdf, figures/fig5_generated_fashion.pdf and the .png versions.
Run:  python scripts/plot_fig45_galleries.py
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qudit_ebm.datasets import to_display  # noqa: E402
from qudit_ebm.figure_style import TWO_COLUMNS, show_image, use_paper_style  # noqa: E402
from repository_paths import FIGURES, IMAGE_DIMENSIONS, conditional_file, gaussian_samples_file  # noqa: E402

GALLERIES = (("mnist", 2, "fig4_generated_mnist"), ("fashion", 7, "fig5_generated_fashion"))
COLUMNS = 10


def draw_grid(fig, grid_spec, rows, mean):
    """Fill a grid of image axes; rows is a list of (row label, images (>= COLUMNS, D))."""
    for i, (label, images) in enumerate(rows):
        axes = [fig.add_subplot(grid_spec[i, j]) for j in range(COLUMNS)]
        for axis, image in zip(axes, to_display(images[:COLUMNS], mean)):
            show_image(axis, image)
        axes[0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)


def gallery(dataset, shown_class, name):
    gaussian = np.load(gaussian_samples_file(dataset))
    generated = {d: np.load(conditional_file(dataset, d))["examples"] for d in IMAGE_DIMENSIONS}
    mean, classes, d_max = gaussian["mean"], gaussian["classes"], IMAGE_DIMENSIONS[-1]
    rows_real = [("real", gaussian["test_examples"][shown_class])]
    rows_a = [(r"sample $\mathbf{z}$", gaussian["examples"][shown_class])]
    rows_a += [(f"$d={d}$", generated[d][shown_class]) for d in IMAGE_DIMENSIONS]
    rows_b = [(str(classes[c]), generated[d_max][c]) for c in range(len(classes))]

    fig = plt.figure(figsize=(TWO_COLUMNS, 3.1))
    row = (0.93 - 0.02) / (len(rows_a) + 1.5)           # height of one image row; a gap of half a row after "real"
    draw_grid(fig, fig.add_gridspec(1, COLUMNS, left=0.07, right=0.485, top=0.93, bottom=0.93 - row, wspace=0.04),
              rows_real, mean)
    draw_grid(fig, fig.add_gridspec(len(rows_a), COLUMNS, left=0.07, right=0.485, top=0.93 - 1.5 * row, bottom=0.02,
                                    wspace=0.04, hspace=0.04), rows_a, mean)
    draw_grid(fig, fig.add_gridspec(len(rows_b), COLUMNS, left=0.58, right=0.995, top=0.93, bottom=0.02,
                                    wspace=0.04, hspace=0.04), rows_b, mean)
    fig.text(0.005, 0.958, f"(a) class {classes[shown_class]}", fontsize=9)
    fig.text(0.515, 0.958, f"(b) all classes, $d={d_max}$", fontsize=9)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=150)
    print("saved", FIGURES / f"{name}.pdf")


def main():
    use_paper_style()
    FIGURES.mkdir(exist_ok=True)
    for dataset, shown_class, name in GALLERIES:
        gallery(dataset, shown_class, name)


if __name__ == "__main__":
    main()
