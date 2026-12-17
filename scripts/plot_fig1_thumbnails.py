"""Image thumbnails of Fig. 1 (the schematic itself is drawn with TikZ in the manuscript).

(a) a test digit 3 and its reconstruction xbar(x) at d = 32; (b) a training digit 3; (c) a Gaussian sample z of the
class 3 and its generated image xbar(z) at d = 32.

Reads results/gaussian_samples_mnist.npz, results/conditional_mnist_d32.npz and results/encoder_mnist_d32_w0.npz.
Output: figures/fig1_thumb_{test,reconstruction,train,proposal,generated}.png.
Run:  python scripts/plot_fig1_thumbnails.py
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qudit_ebm.datasets import to_display  # noqa: E402
from qudit_ebm.ground_state import ground_state_map  # noqa: E402
from qudit_ebm.operators import as_operators  # noqa: E402
from repository_paths import FIGURES, conditional_file, encoder_file, gaussian_samples_file  # noqa: E402

DIMENSION, DIGIT, TEST_INDEX, SAMPLE_INDEX = 32, 3, 2, 12      # test digit and Gaussian sample within the class


def main():
    gaussian = np.load(gaussian_samples_file("mnist"))
    test_digit = gaussian["test_examples"][DIGIT, TEST_INDEX]
    X = as_operators(np.load(encoder_file("mnist", DIMENSION))["X"])
    thumbnails = {
        "train": gaussian["train_examples"][DIGIT],
        "test": test_digit,
        "reconstruction": np.asarray(ground_state_map(X, test_digit[None]))[0],
        "proposal": gaussian["examples"][DIGIT, SAMPLE_INDEX],
        "generated": np.load(conditional_file("mnist", DIMENSION))["examples"][DIGIT, SAMPLE_INDEX],
    }
    FIGURES.mkdir(exist_ok=True)
    for name, image in thumbnails.items():
        plt.imsave(FIGURES / f"fig1_thumb_{name}.png", to_display(image, gaussian["mean"]), cmap="gray", vmin=0, vmax=1)
    print("saved", ", ".join(f"fig1_thumb_{name}.png" for name in thumbnails), "to", FIGURES)


if __name__ == "__main__":
    main()
