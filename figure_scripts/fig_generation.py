"""Fig. 2: generation of an image, (a) one step and (b) complete runs for two labels from the same start image.

    python figure_scripts/fig_generation.py models/mnist_d8_ground_seed0.npz
"""
import sys

import numpy as np

from drawing import NOISY, Scheme
from style import BLUE, COLUMN_WIDTH, GREY, ORANGE, save
from common import ETA, N_CLASSES, N_STEPS, haar_random_images, noise_strength
from qudit import TrainedQudit

LABELS, G, SEED = (3, 8), 3, 0
SHOWN_STEPS, SINGLE_STEP = (0, 150, 300, 450, 600), 100

qudit, rng = TrainedQudit(sys.argv[1]), np.random.default_rng(SEED)
y = np.eye(N_CLASSES)[list(LABELS)]
x = np.repeat(haar_random_images(qudit.X, 1, rng), 2, axis=0)      # the same start image and kicks for both labels
images, targets = {}, {}
for t in range(N_STEPS + 1):
    s = noise_strength(min(t, N_STEPS - 1))
    with_label, without_label = qudit.measured_images(x, y, s), qudit.measured_images(x, 0 * y, s)
    target = np.clip(with_label + G * (with_label - without_label), 0, 1)
    kick = np.sqrt(2 * ETA) * s * rng.normal(size=(1, x.shape[1]))
    following = x - ETA * (x - target) + kick
    if t in SHOWN_STEPS:
        images[t], targets[t] = x, target
    if t == SINGLE_STEP:
        single = [array[0] for array in (x, with_label, without_label, with_label - without_label, target, following)]
    x = following

scheme = Scheme(COLUMN_WIDTH, 4.6)
scheme.heading(0.982, "(a) one step")
image, with_label, without_label, difference, target, following = single
upper, middle, lower = 0.905, 0.815, 0.725
scheme.picture(0.093, middle, 0.135, image, r"image $\mathbf{x}^{(t)}$", NOISY)
scheme.box(0.335, upper, 0.225, 0.062, "with label\n" + r"$\hat H(\mathbf{x}^{(t)},\mathbf{y},s_t)$")
scheme.box(0.335, lower, 0.225, 0.062, "without label\n" + r"$\hat H(\mathbf{x}^{(t)},\mathbf{0},s_t)$")
scheme.arrow((0.158, middle + 0.02), (0.215, upper - 0.012))
scheme.arrow((0.158, middle - 0.02), (0.215, lower + 0.012))
scheme.picture(0.565, upper, 0.115, with_label, "measured")
scheme.picture(0.565, lower, 0.115, without_label, "measured", below=True)
scheme.arrow((0.455, upper), (0.503, upper))
scheme.arrow((0.455, lower), (0.503, lower))
largest = np.abs(difference).max()
scheme.picture(0.735, middle, 0.115, difference, "effect of\nthe label", (-largest, largest), below=True, cmap="RdBu_r")
scheme.arrow((0.627, upper - 0.015), (0.674, middle + 0.025))
scheme.arrow((0.627, lower + 0.015), (0.674, middle - 0.025))
scheme.picture(0.915, middle, 0.135, target, r"target $\bar{\mathbf{x}}_g^{(t)}$", colour=ORANGE)
scheme.arrow((0.796, middle), (0.844, middle))
scheme.arrow((0.627, upper + 0.005), (0.842, middle + 0.032), bend=-0.15)
scheme.text(0.825, middle - 0.015, r"$\times g$", color=GREY, size=6)
scheme.text(0.800, upper - 0.008, "$+$", color=GREY, size=8)

y_next = 0.585
scheme.picture(0.093, y_next, 0.135, following, r"image $\mathbf{x}^{(t+1)}$", NOISY, below=True)
scheme.box(0.55, y_next, 0.58, 0.066, "move by the fraction $\\eta$ towards the target\nand add a random kick (noise strength $s_t$)")
scheme.arrow((0.915, middle - 0.055), (0.845, y_next + 0.015), bend=-0.25)
scheme.arrow((0.255, y_next), (0.158, y_next))
scheme.arrow((0.085, y_next + 0.053), (0.085, middle - 0.053), BLUE)
scheme.text(0.10, 0.70, "next\nstep", ha="left", color=BLUE)

scheme.heading(0.492, "(b) two labels, the same start image")
scheme.arrow((0.70, 0.492), (0.79, 0.492), GREY)
scheme.text(0.805, 0.492, "$s_t$ decreases", ha="left", color=GREY)
rows = ((0.398, 0.293), (0.170, 0.065))
for k, (label, (y_image, y_target)) in enumerate(zip(LABELS, rows)):
    for column, t in enumerate(SHOWN_STEPS):
        x_centre = 0.215 + 0.173 * column
        scheme.picture(x_centre, y_image, 0.138, images[t][k], f"$t={t}$" if k == 0 else "", NOISY)
        scheme.picture(x_centre, y_target, 0.138, targets[t][k], colour=ORANGE)
    scheme.text(0.03, (y_image + y_target) / 2, f"label {label}", size=8, rotation=90)
    scheme.text(0.09, y_image, "image", rotation=90)
    scheme.text(0.09, y_target, "target", rotation=90, color=ORANGE)
save(scheme.figure, "fig_generation.pdf")
