"""Matplotlib style of the paper figures: STIX fonts at 8 and 9 pt, inward ticks on all four sides, a muted palette,
and the widths of one (3.4 in) and two (7.0 in) journal columns."""
import matplotlib.pyplot as plt

BLUE, ORANGE, GREEN, GREY = "#1f4e79", "#c8691c", "#4f7d5c", "#6b6b6b"
ONE_COLUMN, TWO_COLUMNS = 3.4, 7.0


def use_paper_style(legend_fontsize=8, legend_handlelength=2.2):
    """Set the rcParams of the paper figures (the capacity figure uses a 7 pt legend with handle length 2.0)."""
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": legend_fontsize,
        "axes.linewidth": 0.5, "lines.linewidth": 1.1, "lines.markersize": 3.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "legend.frameon": False, "legend.handlelength": legend_handlelength,
        "axes.grid": False, "pdf.fonttype": 42, "savefig.dpi": 600,
    })


def panel_label(axis, text, x=0.035, y=0.955, **kwargs):
    """Write a panel label such as "(a)" in axes coordinates, top left by default."""
    axis.text(x, y, text, transform=axis.transAxes, ha="left", va="top", **kwargs)


def show_image(axis, image):
    """Draw one 28 x 28 grey-scale image in [0, 1] without ticks or frame."""
    axis.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)
