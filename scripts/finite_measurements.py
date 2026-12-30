"""Generation with a finite number of measurements (MNIST, ground state, g = 3, random kicks).

Each of the d^2 - 1 matrices Lambda_mu is measured M times in each ground state. One outcome is an eigenvalue of the
matrix with the Born probability, the mean of the M outcomes is the estimate of n_mu = <Lambda_mu>, and the pixels
follow from the estimates as sum_mu w_{ij,mu} n_mu. M = 0 stands for the exact expectation values.

    python scripts/finite_measurements.py models/mnist_d8_ground_seed0.npz --measurements 0 100 1000 10000
"""
import argparse
import time

import numpy as np

from common import (N_CLASSES, class_labels, distance_within_classes, fit_logistic_regression, guided_target,
                    haar_random_images, load_data, noisy_descent, random_test_images, write_json)
from qudit import TrainedQudit, eigensystems, operator_basis


class MeasuredQudit:
    """Qudit whose images are estimated from M projective measurements of each matrix Lambda_mu."""

    def __init__(self, qudit, n_measurements, rng):
        self.qudit, self.M, self.rng = qudit, n_measurements, rng
        self.matrices = operator_basis(qudit.d)[1:]
        self.outcomes, self.eigenvectors = np.linalg.eigh(self.matrices)
        self.coefficients = np.einsum("nij,mji->nm", qudit.X, self.matrices).real / 2
        self.offsets = np.einsum("nii->n", qudit.X).real / qudit.d

    def bloch_vectors(self, states):
        if self.M == 0:
            return np.einsum("bi,mij,bj->bm", states.conj(), self.matrices, states).real
        probabilities = np.abs(np.einsum("mik,bi->bmk", self.eigenvectors.conj(), states)) ** 2
        probabilities /= probabilities.sum(-1, keepdims=True)
        frequencies = self.rng.multinomial(self.M, probabilities) / self.M
        return (frequencies * self.outcomes).sum(-1)

    def measured_images(self, x, y, s):
        ground_states = eigensystems(self.qudit.Z, self.qudit.values(x, y, s))[1][:, :, 0]
        return self.offsets + self.bloch_vectors(ground_states) @ self.coefficients.T


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="file written by train_qudit.py")
    parser.add_argument("--measurements", type=int, nargs="+", default=[0, 100, 1000, 10000],
                        help="measurements of each matrix (0: exact expectation values)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-class", type=int, default=30, help="generated images of each class")
    parser.add_argument("--out", help="JSON file for the result")
    args = parser.parse_args()

    qudit = TrainedQudit(args.model)
    data = load_data("mnist")
    classifier = fit_logistic_regression(data, np.random.default_rng(1))
    labels = class_labels(args.per_class)
    y = np.eye(N_CLASSES)[labels]
    reference = distance_within_classes(random_test_images(data, args.per_class, np.random.default_rng(3)), labels)
    result = {"d": qudit.d, "images_per_class": args.per_class, "test_images_nearest_neighbour": reference, "runs": {}}
    for n_measurements in args.measurements:
        start = time.time()
        rng = np.random.default_rng(args.seed)            # the same start image and the same kicks for each number M
        measured = MeasuredQudit(qudit, n_measurements, np.random.default_rng(1000 + args.seed))
        x = haar_random_images(qudit.X, len(labels), rng)
        images = noisy_descent(x, lambda x, s: guided_target(measured.measured_images, x, y, s, g=3), rng)
        result["runs"][str(n_measurements)] = {"R": float(classifier.score(images, labels)),
                                               "V": distance_within_classes(images, labels) / reference}
        print(f"M = {n_measurements}:", result["runs"][str(n_measurements)], f"{time.time() - start:.0f} s", flush=True)
    if args.out:
        write_json(result, args.out)


if __name__ == "__main__":
    main()
