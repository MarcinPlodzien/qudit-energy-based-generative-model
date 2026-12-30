"""Training of the qudit with gradients obtained from quantum state tomography with a finite number of measurements.

For each training image the values n_mu = <Lambda_mu> are estimated in the ground states for the noisy image, for the
two images shifted by +-delta r along the residual r, and for the ten candidate labels. Each of the d^2 - 1 matrices is
measured M times in each of these states. The measured image, the class energies and the gradients of both terms of the
loss are calculated only from these estimates. The initial coefficients, the minibatches and the noise are the same as
in train_qudit.py for the same seed, so that the two trainings can be compared directly.

    python scripts/train_from_tomography.py --d 8 --seed 0 --measurements 1000 --shift 1

With --measurements 0 the exact expectation values are used. The trained qudit generates images with g = 3 and with
exact expectation values.
"""
import argparse
import os
import time

import numpy as np

from common import (N_CLASSES, N_PIXELS, ROOT, S_MAX, S_MIN, class_labels, distance_within_classes,
                    fit_logistic_regression, guided_target, haar_random_images, load_data, noisy_descent,
                    random_test_images, write_json)
from qudit import TrainedQudit, operator_basis


class Tomography:
    """Ground states of H(z) and estimates of n_mu = Tr[rho B_mu] for the operators Z_a = sum_mu w[a, mu] B_mu.

    B_0 is the normalised identity with the known value n_0 = sqrt(2/d), and B_mu = Lambda_mu for mu >= 1.
    """

    def __init__(self, d, n_measurements, rng):
        self.d, self.M, self.rng = d, n_measurements, rng
        self.basis = operator_basis(d)
        self.outcomes, eigenvectors = np.linalg.eigh(self.basis[1:])
        self.eigenvectors = eigenvectors.conj().transpose(0, 2, 1).reshape(-1, d)       # one bra in each row
        products = np.einsum("mij,njk->mnik", self.basis, self.basis)
        products = (products + products.conj().transpose(0, 1, 3, 2)) / 2               # {B_m, B_n} / 2
        self.structure = np.einsum("mnij,kji->mnk", products, self.basis).real / 2       # its coefficients in the basis

    def set_operators(self, w):
        self.w = w
        self.sum_of_squares = 0.5 * np.einsum("am,an,mnk->k", w, w, self.structure, optimize=True)

    def hamiltonian_coefficients(self, z):
        """Coefficients of H(z) in the basis, without the term |z|^2/2 which is common to all the states compared."""
        return self.sum_of_squares - z @ self.w

    def measure(self, z):
        """Estimates of n for the values z (N, A), shape (N, d^2)."""
        hamiltonians = np.tensordot(self.hamiltonian_coefficients(z), self.basis, 1)
        ground_states = np.linalg.eigh(hamiltonians)[1][:, :, 0]
        probabilities = np.abs(ground_states @ self.eigenvectors.T) ** 2
        probabilities = probabilities.reshape(len(z), self.d ** 2 - 1, self.d)
        probabilities /= probabilities.sum(-1, keepdims=True)
        if self.M:
            probabilities = self.rng.multinomial(self.M, probabilities) / self.M
        n = np.empty((len(z), self.d ** 2))
        n[:, 0] = np.sqrt(2 / self.d)
        n[:, 1:] = (probabilities * self.outcomes).sum(-1)
        return n

    def sum_of_observables(self, z, n, weights):
        """Sum over the states of weights * <dH/dw[a, mu]>, with dH/dw[a, mu] = {Z_a - z_a, B_mu} / 2."""
        weighted = weights[:, None] * n
        return self.w @ (self.structure @ weighted.sum(0)) - z.T @ weighted


def loss_and_gradient(tomography, w, log_gamma, x, y, noise, s, labels, shift, ce):
    """Loss and gradients with respect to w and ln(gamma), averaged over the minibatch.

    shift is the length |delta r| by which the noisy image is moved along the residual r.
    """
    tomography.set_operators(w)
    n_images = len(x)

    # reconstruction loss: noisy image, then the two images shifted along the residual
    z = np.concatenate([x + s[:, None] * noise, y, s[:, None]], 1)
    residual = np.zeros_like(z)
    residual[:, :N_PIXELS] = tomography.measure(z) @ w[:N_PIXELS].T - x
    delta = shift / np.linalg.norm(residual, axis=1)
    gradient = 0
    for sign in (1, -1):
        shifted = z + sign * delta[:, None] * residual
        gradient -= sign * tomography.sum_of_observables(shifted, tomography.measure(shifted), 1 / delta)

    # cross-entropy: clean image with each of the candidate labels
    gamma = np.exp(log_gamma)
    inputs, values, energies = [], [], []
    for k in range(N_CLASSES):
        candidate = np.eye(N_CLASSES)[np.full(n_images, k)]
        inputs.append(np.concatenate([x, candidate, np.full((n_images, 1), S_MIN)], 1))
        values.append(tomography.measure(inputs[k]))
        energies.append((tomography.hamiltonian_coefficients(inputs[k]) * values[k]).sum(1))
    energies = np.array(energies)
    probabilities = np.exp(-gamma * (energies - energies.min(0)))
    probabilities /= probabilities.sum(0)
    difference = np.eye(N_CLASSES)[labels].T - probabilities
    for k in range(N_CLASSES):
        gradient += ce * gamma * tomography.sum_of_observables(inputs[k], values[k], difference[k])
    gradient_log_gamma = ce * gamma * (difference * energies).sum()

    cross_entropy = -np.log(np.maximum(probabilities[labels, np.arange(n_images)], 1e-300)).mean()
    loss = (residual ** 2).sum(1).mean() + ce * cross_entropy
    return loss, gradient / n_images, gradient_log_gamma / n_images


class Adam:
    def __init__(self, lr):
        self.lr, self.step, self.first, self.second = lr, 0, 0.0, 0.0

    def update(self, gradient):
        self.step += 1
        self.first = 0.9 * self.first + 0.1 * gradient
        self.second = 0.999 * self.second + 0.001 * gradient ** 2
        return -self.lr * (self.first / (1 - 0.9 ** self.step)) / (np.sqrt(self.second / (1 - 0.999 ** self.step)) + 1e-8)


def minibatch(data, rng, size, drop):
    chosen = rng.integers(0, len(data.x_train), size)
    y = np.eye(N_CLASSES)[data.y_train[chosen]] * (rng.uniform(size=(size, 1)) > drop)
    s = np.exp(rng.uniform(np.log(S_MIN), np.log(S_MAX), size=size))
    noise = rng.normal(size=(size, N_PIXELS))
    rng.normal(size=(size, 1))                        # not used, see train_qudit.py
    return data.x_train[chosen], y, noise, s, data.y_train[chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", choices=("mnist", "fashion"), default="mnist", help="data set")
    parser.add_argument("--d", type=int, default=8, help="number of levels")
    parser.add_argument("--measurements", type=int, default=1000, help="measurements of each matrix (0: exact values)")
    parser.add_argument("--shift", type=float, default=1.0, help="length of the shift along the residual")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=6000, help="training steps")
    parser.add_argument("--batch", type=int, default=256, help="images in a minibatch")
    parser.add_argument("--lr", type=float, default=0.003, help="learning rate of the Adam algorithm")
    parser.add_argument("--ce", type=float, default=10.0, help="weight of the cross-entropy")
    parser.add_argument("--drop", type=float, default=0.15, help="probability with which the label is removed")
    parser.add_argument("--out", default=os.path.join(ROOT, "models"), help="output folder")
    args = parser.parse_args()

    data, d = load_data(args.name), args.d
    rng = np.random.default_rng(args.seed)
    w = np.concatenate([0.3 * rng.normal(size=(n, d * d)) / np.sqrt(d) for n in (N_PIXELS, N_CLASSES, 1)])
    rng.normal(size=(1, d * d))                       # not used, see train_qudit.py
    log_gamma, history, start = 0.0, [], time.time()
    tomography = Tomography(d, args.measurements, np.random.default_rng(1000 + args.seed))
    adam_w, adam_gamma = Adam(args.lr), Adam(args.lr)
    for step in range(1, args.steps + 1):
        batch = minibatch(data, rng, args.batch, args.drop)
        loss, gradient, gradient_log_gamma = loss_and_gradient(tomography, w, log_gamma, *batch, args.shift, args.ce)
        w = w + adam_w.update(gradient)
        log_gamma += adam_gamma.update(gradient_log_gamma)
        history.append(loss)
        if step in (1, 10) or step % 500 == 0:
            print(f"step {step}: loss {loss:.3f}, {time.time() - start:.0f} s", flush=True)

    file = os.path.join(args.out, f"{args.name}_d{d}_tomography_M{args.measurements}_seed{args.seed}")
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(file + ".npz", X=w[:N_PIXELS], Y=w[N_PIXELS:-1], S=w[-1:], log_gamma=log_gamma, log_beta=0.0)
    evaluate(args, data, file, history)


def evaluate(args, data, file, history):
    """Accuracy, right-class share and variety of the trained qudit with exact expectation values."""
    qudit = TrainedQudit(file + ".npz")
    exact = Tomography(qudit.d, 0, None)
    stored = np.load(file + ".npz")
    exact.set_operators(np.concatenate([stored["X"], stored["Y"], stored["S"]]))
    energies = []
    for k in range(N_CLASSES):
        z = np.concatenate([data.x_test, np.eye(N_CLASSES)[np.full(len(data.x_test), k)],
                            np.full((len(data.x_test), 1), S_MIN)], 1)
        energies.append((exact.hamiltonian_coefficients(z) * exact.measure(z)).sum(1))
    # The omitted term |z|^2/2 is the same for all the labels.
    accuracy = float((np.array(energies).argmin(0) == data.y_test).mean())

    classifier = fit_logistic_regression(data, np.random.default_rng(1))
    labels = class_labels(100)
    y = np.eye(N_CLASSES)[labels]
    reference = distance_within_classes(random_test_images(data, 100, np.random.default_rng(4)), labels)
    x = haar_random_images(qudit.X, len(labels), np.random.default_rng(10 + args.seed))
    images = noisy_descent(x, lambda x, s: guided_target(qudit.measured_images, x, y, s, g=3), np.random.default_rng(5))
    result = {"name": args.name, "d": args.d, "seed": args.seed, "measurements": args.measurements, "shift": args.shift,
              "steps": args.steps, "accuracy": accuracy, "R": float(classifier.score(images, labels)),
              "V": distance_within_classes(images, labels) / reference, "loss_every_step": np.round(history, 4).tolist()}
    write_json(result, file + ".json")
    print({key: value for key, value in result.items() if key != "loss_every_step"})


if __name__ == "__main__":
    main()
