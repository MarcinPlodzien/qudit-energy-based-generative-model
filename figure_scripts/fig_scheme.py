"""Fig. 1: model, training, and the two uses of the trained qudit. The landscapes are sketches, the images are computed.

    python figure_scripts/fig_scheme.py models/mnist_d8_ground_seed0.npz
"""
import sys

import numpy as np
from matplotlib.lines import Line2D

from drawing import NOISY, Scheme
from style import BLUE, COLUMN_WIDTH, GREY, ORANGE, save
from common import (N_CLASSES, N_PIXELS, N_STEPS, S_MIN, S_STOP, descend, guided_target, haar_random_images, load_data,
                    noise_strength)
from qudit import TrainedQudit

qudit, data, eye = TrainedQudit(sys.argv[1]), load_data("mnist"), np.eye(N_CLASSES)


def denoised(label, number, s, seed):
    """Test image, the same image with noise, and the image measured for it."""
    clean = data.x_test[data.y_test == label][number][None]
    noisy = clean + s * np.random.default_rng(seed).normal(size=clean.shape)
    return clean, noisy, qudit.measured_images(noisy, eye[[label]], s)


def recall(label, shown_steps):
    """Recall of the first test image of the class from its upper half, without label and kicks."""
    x, hidden = data.x_test[data.y_test == label][:1].copy(), np.arange(N_PIXELS) >= N_PIXELS // 2
    x[:, hidden] = 0
    shown = [x.copy()]
    for step in range(1, max(shown_steps) + 1):
        x[:, hidden] = qudit.measured_images(x, np.zeros((1, N_CLASSES)), S_MIN)[:, hidden]
        if step in shown_steps:
            shown.append(x.copy())
    return shown


def generation(label, shown_steps, seed):
    """Images x^(t) at the chosen steps and the returned image."""
    rng, y = np.random.default_rng(seed), eye[[label]]
    target = lambda x, s: guided_target(qudit.measured_images, x, y, s, g=3)
    x, shown = haar_random_images(qudit.X, 1, rng), []
    for t in range(N_STEPS):
        if t in shown_steps:
            shown.append(x)
        x = descend(x, target, [noise_strength(t)], rng)
    return shown + [target(x, S_STOP)]


def landscape(rect, energy, span):
    """Sketch of an energy landscape, scaled to [0, 1]; returns the axes and the scaled energy."""
    u = np.linspace(*span, 400)
    low, high = energy(u).min(), energy(u).max()
    scaled = lambda u: (energy(u) - low) / (high - low)
    ax = scheme.figure.add_axes(rect)
    ax.plot(u, scaled(u), color=BLUE, lw=1.1)
    ax.set(xlim=span, ylim=(-0.12, 1.15))
    ax.axis("off")
    return ax, scaled


def two_valleys(u, strength=0.75, centres=np.array([-1.7, 1.45])):
    exponents = -(np.asarray(u)[..., None] - centres) ** 2 / (2 * strength ** 2)
    return -strength ** 2 * np.log(np.exp(exponents).sum(-1))


def many_valleys(u):
    """Valleys of different depth between two walls."""
    u = np.asarray(u)
    depth = ((-2.0, 0.55), (-1.05, 0.85), (-0.1, 0.60), (0.95, 1.0), (1.95, 0.50))
    return 0.012 * u ** 4 - sum(a * np.exp(-(u - centre) ** 2 / 0.09) for centre, a in depth)


scheme = Scheme(COLUMN_WIDTH, 5.25)
width = 0.165

# (a) model
scheme.heading(0.986, "(a) model")
_, image, measured = denoised(label=5, number=2, s=0.5, seed=3)
y = 0.868
scheme.picture(0.105, y, width, image, r"image $\mathbf{x}$", (-0.5, 1.5))
scheme.picture(0.895, y, width, measured, r"measured $\bar{\mathbf{x}}$")
scheme.text(0.5, 0.955, "trained operators " + r"$\hat X_{ij},\ \hat Y_k,\ \hat S$" + " (common to all images)", color=ORANGE)
scheme.box(0.5, y, 0.40, 0.112)
scheme.text(0.40, y, "qudit\n" + r"$\hat H(\mathbf{x},\mathbf{y},s)$", size=7)
for level, height in enumerate((-0.042, -0.012, 0.009, 0.026, 0.045)):
    colour, line = (BLUE, 1.4) if level == 0 else (GREY, 0.8)
    scheme.figure.add_artist(Line2D([0.53, 0.63], [y + height] * 2, lw=line, color=colour))
scheme.figure.add_artist(Line2D([0.58], [y - 0.042], marker="o", ms=4, color=BLUE))
scheme.text(0.66, y - 0.042, r"$\psi_0$", color=BLUE)
scheme.arrow((0.195, y), (0.29, y))
scheme.arrow((0.71, y), (0.805, y))
scheme.text(0.757, y + 0.012, r"$\langle\hat X_{ij}\rangle$")
scheme.arrow((0.5, 0.944), (0.5, y + 0.062), ORANGE)
scheme.arrow((0.5, y - 0.082), (0.5, y - 0.062))
scheme.text(0.5, y - 0.092, r"label $\mathbf{y}$, noise strength $s$")

# (b) training
scheme.heading(0.742, "(b) training")
clean, noisy, measured = denoised(label=2, number=1, s=0.5, seed=1)
ax, energy = landscape([0.03, 0.475, 0.94, 0.165], two_valleys, (-3.0, 3.1))
start, end, valley = -0.02, 0.98, 1.45
for u, colour in ((start, GREY), (end, BLUE), (valley, ORANGE)):
    ax.plot([u], [energy(u) + 0.06], "o", color=colour, ms=4.5, clip_on=False)
ax.annotate("", (end - 0.06, energy(end) + 0.15), (start + 0.08, energy(start) + 0.10),
            arrowprops=dict(arrowstyle="-|>", lw=1.0, color=BLUE, mutation_scale=8, connectionstyle="arc3,rad=-0.25"))
position = lambda u: 0.03 + 0.94 * (u + 3.0) / 6.1
scheme.picture(position(start) - 0.03, 0.675, 0.14, noisy, limits=(-0.5, 1.5), colour=GREY)
scheme.text(position(start) - 0.115, 0.675, r"noisy $\tilde{\mathbf{x}}$", ha="right")
scheme.picture(0.70, 0.675, 0.14, measured, colour=BLUE)
scheme.picture(0.91, 0.675, 0.14, clean, r"clean $\mathbf{x}$", colour=ORANGE)
scheme.text(0.70, 0.722, r"measured $\bar{\mathbf{x}}$", va="bottom")
scheme.figure.add_artist(Line2D([0.70, 0.70, 0.91, 0.91], [0.624, 0.614, 0.614, 0.624], lw=0.8, color=ORANGE))
scheme.text(0.765, 0.602, r"minimise $|\bar{\mathbf{x}}-\mathbf{x}|^2$", color=ORANGE)
scheme.text(0.03, 0.655, "energy " + r"$E(\mathbf{x},\mathbf{y},s)$", ha="left", color=BLUE)
scheme.text(0.5, 0.468, "a measurement is one step downhill, " + r"$\bar{\mathbf{x}}=\tilde{\mathbf{x}}-\nabla E$", color=BLUE)

# (c) two uses of the trained qudit
scheme.heading(0.430, "(c) two uses of the trained qudit")
columns, small = 0.445 + 0.158 * np.arange(4), 0.140
for y, title, note, images, names in (
        (0.292, "associative memory", "no label, no kicks", recall(6, (1, 10, 200)),
         ("upper half", "step 1", "step 10", "completed")),
        (0.088, "generation", "label 8, random kicks", generation(8, (0, 200, 400), seed=2),
         ("start", "$t=200$", "$t=400$", "returned"))):
    memory = title == "associative memory"
    scheme.text(0.03, y + 0.101, f"{title} ({note})", ha="left", size=7, color=BLUE if memory else ORANGE)
    for x, picture, name in zip(columns, images, names):
        limits = NOISY if name.startswith("$t") else (0, 1)
        if name == "start":
            limits = (picture.min(), picture.max())
        ax = scheme.picture(x, y, small, picture, name, limits, below=True)
        if name == "upper half":
            ax.axhspan(13.5, 27.5, color="#C9D6E3", lw=0)
    for left, right in zip(columns, columns[1:]):
        scheme.arrow((left + 0.071, y), (right - 0.071, y))

    ax, energy = landscape([0.01, y - 0.066, 0.335, 0.140], many_valleys, (-2.9, 2.9))
    if memory:
        start, end = -0.66, -1.05
        ax.plot([start], [energy(start) + 0.075], "o", ms=3.5, color=GREY)
        ax.plot([end], [energy(end) + 0.075], "o", ms=3.5, color=BLUE)
        ax.annotate("", (end + 0.12, energy(end) + 0.12), (start - 0.02, energy(start) + 0.10),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=BLUE, mutation_scale=6,
                                    connectionstyle="arc3,rad=0.25"))
    else:
        # the ball starts at a random place, and the kicks move it over the barriers until it stays in a valley
        places = np.array([-2.62, -2.0, -1.05, -0.1, 0.95])
        heights = energy(places) + 0.075
        for k in range(len(places) - 1):
            ax.annotate("", (places[k + 1], heights[k + 1] + 0.05), (places[k], heights[k] + 0.05),
                        arrowprops=dict(arrowstyle="-|>", lw=0.8, color=ORANGE, mutation_scale=6, shrinkA=1, shrinkB=1,
                                        connectionstyle=f"arc3,rad={-0.35 if k == 0 else -0.9}"))
        ax.plot(places[:1], heights[:1], "o", ms=3.5, color=GREY)
        ax.plot(places[1:-1], heights[1:-1], "o", ms=3.5, mfc="white", mec=ORANGE, mew=0.7)
        ax.plot(places[-1:], heights[-1:], "o", ms=3.5, color=ORANGE)
        ax.text(places[0] + 0.25, heights[0] + 0.06, "random start", fontsize=6, color=GREY, va="center")
        ax.text(-0.05, 0.70, "kicks", fontsize=6, color=ORANGE, va="center", ha="center")
save(scheme.figure, "fig_scheme.pdf")
