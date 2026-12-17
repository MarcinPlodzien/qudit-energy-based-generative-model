"""Fig. 6: storage and retrieval of random binary patterns of D = 300 entries, averaged over three seeds.

(a) storage error versus K / d^2 at w = 0, light to dark for d = 2 to 10; (b) retrieval success after 30 steps at
eta = 1/2 from copies with a tenth of the entries reversed; (c) capacity K_c at w = 0 and w = 1 with the commuting value
K = d and the encoding bound K = d^2. The script also prints K_c.

Reads results/capacity_D300_w0.npz and results/capacity_D300_w1.npz (scripts/run_capacity.py).
Output: figures/fig6_capacity.pdf and .png.
Run:  python scripts/plot_fig6_capacity.py
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from qudit_ebm.capacity import capacity_crossing, seed_averaged  # noqa: E402
from qudit_ebm.figure_style import BLUE, GREY, ONE_COLUMN, ORANGE, panel_label, use_paper_style  # noqa: E402
from repository_paths import FIGURES, capacity_file  # noqa: E402

STEP_INDEX = 1                      # column of `success` for eta = 1/2
SHADES = LinearSegmentedColormap.from_list("light_to_dark_blue", ["#a9bfd4", "#46719c", BLUE, "#0d2438"])


def capacities(run, dims):
    """Capacity K_c at each dimension of a stored scan."""
    return [capacity_crossing(*seed_averaged(run, d, STEP_INDEX)[::2]) for d in dims]


def main():
    use_paper_style(legend_fontsize=7, legend_handlelength=2.0)
    runs = {w: np.load(capacity_file(w)) for w in (0, 1)}
    dims = np.unique(runs[0]["d"])
    fig, axes = plt.subplots(3, 1, figsize=(ONE_COLUMN, 5.0), constrained_layout=True)
    for i, d in enumerate(dims):
        color = SHADES(i / (len(dims) - 1))
        counts, error, success = seed_averaged(runs[0], d, STEP_INDEX)
        axes[0].plot(counts / d**2, error, "-", marker="o", color=color, label=f"$d={d}$")
        axes[1].plot(counts / d**2, success, "-", marker="o", color=color)
    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.axvline(1.0, color=GREY, lw=0.6, ls=":")
        ax.set_xlabel(r"number of patterns $K/d^2$")
    axes[0].set_ylabel("storage error")
    axes[1].set_ylabel("retrieval success")
    axes[0].legend(loc="upper left", ncol=2, bbox_to_anchor=(0.0, 0.88))
    axes[1].set_ylim(-0.04, 1.06)

    for w, color, marker, label in ((0, BLUE, "o", "$w=0$"), (1, ORANGE, "s", "$w=1$")):
        axes[2].plot(dims, capacities(runs[w], dims), "-", marker=marker, color=color, label=label)
    grid = np.linspace(dims[0], dims[-1], 100)
    axes[2].plot(grid, grid, "--", color=GREY, lw=0.8, label="$K=d$")
    axes[2].plot(grid, grid**2, ":", color=GREY, lw=0.8, label="$K=d^2$")
    axes[2].set_yscale("log")
    axes[2].set_xlabel(r"qudit dimension $d$")
    axes[2].set_ylabel(r"capacity $K_c$")
    axes[2].set_xticks(dims)
    axes[2].legend(loc="upper left", bbox_to_anchor=(0.06, 1.0))
    panel_label(axes[0], "(a) storage")
    panel_label(axes[1], "(b) retrieval", y=0.12)
    panel_label(axes[2], "(c) capacity", x=0.70, y=0.12)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig6_capacity.pdf")
    fig.savefig(FIGURES / "fig6_capacity.png", dpi=150)
    for w in (0, 1):
        print(f"w={w} K_c:", {int(d): round(k, 1) for d, k in zip(dims, capacities(runs[w], dims))})


if __name__ == "__main__":
    main()
