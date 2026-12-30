"""Classical memory with 60 patterns which are constructed without training (MNIST, g = 0).

For each class the six patterns are the class mean plus a times the corners of a regular simplex in the space of the
five leading principal components of the class. Prints the right-class share R and the variety V.

    python scripts/constructed_memory.py --seed 0
"""
import argparse

import numpy as np

from common import (N_CLASSES, class_labels, distance_within_classes, fit_logistic_regression, load_data,
                    noisy_descent, random_test_images)

AMPLITUDE, N_COMPONENTS = 160.0, 5
BETA = 5 / AMPLITUDE ** 2
LABEL_STRENGTH = 50 / BETA


def simplex(n):
    """The n + 1 corners of a regular simplex of unit radius in n dimensions."""
    corners = np.linalg.svd(np.eye(n + 1) - 1 / (n + 1))[0][:, :n]
    return corners / np.linalg.norm(corners, axis=1, keepdims=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    data = load_data("mnist")

    patterns = []
    for k in range(N_CLASSES):
        images = data.x_train[data.y_train == k]
        components = np.linalg.eigh(np.cov(images.T))[1][:, ::-1][:, :N_COMPONENTS]
        patterns.append(images.mean(0) + AMPLITUDE * simplex(N_COMPONENTS) @ components.T)
    patterns = np.concatenate(patterns)
    pattern_labels = np.repeat(np.eye(N_CLASSES), N_COMPONENTS + 1, axis=0) * LABEL_STRENGTH
    constant = 0.5 * ((patterns ** 2).sum(1) + (pattern_labels ** 2).sum(1))

    labels = class_labels(100)
    y = np.eye(N_CLASSES)[labels]

    def target(x, s):
        e = constant - x @ patterns.T - y @ pattern_labels.T
        weights = np.exp(-BETA * (e - e.min(1, keepdims=True)))
        return np.clip(weights / weights.sum(1, keepdims=True) @ patterns, 0, 1)

    start = np.tile(data.x_train.mean(0), (len(labels), 1))
    images = noisy_descent(start, target, np.random.default_rng(args.seed))

    rng = np.random.default_rng(12345)
    classifier = fit_logistic_regression(data, rng)
    reference = distance_within_classes(random_test_images(data, 100, rng), labels)
    print(f"R = {classifier.score(images, labels):.3f}, V = {distance_within_classes(images, labels) / reference:.3f}")


if __name__ == "__main__":
    main()
