"""Fig. 2: energy landscape of a qudit of dimension d = 6 in a two-pixel image space.

(a), (b) ground-state energy E0(x) with the retrieval flow xbar(x) - x for commuting operators (six prototypes on a
circle of radius R = 2, white circles) and for the spin operators X_a = R F_a / F built with Quimera.jax; (c), (d) the
thermal weight Tr exp(-beta H(x)) at beta = 3, divided by its maximum. Needs no stored results.

Output: figures/fig2_energy_landscape.pdf and .png.
Run:  python scripts/plot_fig2_landscape.py
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qudit_ebm import landscape  # noqa: E402
from qudit_ebm.figure_style import ORANGE, TWO_COLUMNS, use_paper_style  # noqa: E402
from repository_paths import FIGURES  # noqa: E402

GRID = np.linspace(-3.2, 3.2, 161)          # image grid of the colour maps
ARROWS = np.linspace(-2.8, 2.8, 11)         # coarser grid of the flow arrows
LABELS = ["(a) commuting", "(b) spin", "(c) commuting", "(d) spin"]


def main():
    use_paper_style()
    configs = {"commuting": landscape.commuting_operators(), "spin": landscape.spin_operators()}
    prototypes = landscape.prototypes()
    fine = np.array([[a, b] for b in GRID for a in GRID])
    coarse = np.array([[a, b] for b in ARROWS for a in ARROWS])
    shape, extent = (len(GRID), len(GRID)), [GRID[0], GRID[-1]] * 2

    fig, axes = plt.subplots(1, 4, figsize=(TWO_COLUMNS, 2.05), sharey=True, constrained_layout=True)
    for col, (name, X) in enumerate(configs.items()):
        energy, _, weight = landscape.landscape(X, fine)
        _, flow, _ = landscape.landscape(X, coarse)
        energy_image = axes[col].imshow(energy.reshape(shape), origin="lower", extent=extent, cmap="Blues_r",
                                        vmin=0, vmax=6)
        axes[col].quiver(coarse[:, 0], coarse[:, 1], flow[:, 0], flow[:, 1], color=ORANGE,
                         angles="xy", scale_units="xy", scale=2.0, width=0.008)
        weight_image = axes[2 + col].imshow((weight / weight.max()).reshape(shape), origin="lower", extent=extent,
                                            cmap="Blues", vmin=0, vmax=1)
        if name == "commuting":
            for panel in (col, 2 + col):
                axes[panel].plot(prototypes[:, 0], prototypes[:, 1], "o", ms=3.5, mfc="none", mec="white", mew=1.0)
    for i, ax in enumerate(axes):
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$")
        ax.set_xticks([-2, 0, 2])
        ax.text(0.04, 0.96, LABELS[i], transform=ax.transAxes, va="top", color="white" if i < 2 else "black")
    axes[0].set_yticks([-2, 0, 2])
    axes[0].set_ylabel(r"$x_2$")
    fig.colorbar(energy_image, ax=axes[:2], shrink=0.85, pad=0.02, label=r"$E_0(\mathbf{x})$")
    fig.colorbar(weight_image, ax=axes[2:], shrink=0.85, pad=0.02, label=r"$p_\beta/\mathrm{max}\,p_\beta$")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig2_energy_landscape.pdf")
    fig.savefig(FIGURES / "fig2_energy_landscape.png", dpi=150)
    print("saved", FIGURES / "fig2_energy_landscape.pdf")


if __name__ == "__main__":
    main()
