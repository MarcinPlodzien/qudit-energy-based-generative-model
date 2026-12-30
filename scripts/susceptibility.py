"""Response of the measured image to the input image, and the variance of the generated images (MNIST, g = 0).

The susceptibility is chi_ij = 2 Re sum_{m>0} <0|X_i|m><m|X_j|0> / (E_m - E_0). Close to a minimum of the energy the
returned images vary along an eigenvector with the eigenvalue c with the variance c^2 s^2 / [(1-c)(1-eta(1-c)/2)]. The
sum over all the eigenvectors is compared with the variance of the generated images of each class. The target is not
restricted to [0, 1] in this comparison.

    python scripts/susceptibility.py models/mnist_d4_ground_seed0.npz --out results/susceptibility/mnist_d4_seed0.json
"""
import argparse

import numpy as np

from common import ETA, N_CLASSES, N_PIXELS, N_STEPS, S_STOP, class_labels, descend, load_data, noise_strength, write_json
from qudit import TrainedQudit, eigensystems

N_STATIONARY_STEPS = 300       # steps at the last noise strength after the generation
N_FIXED_POINT_STEPS = 3000     # largest number of steps without kicks


def response_eigenvalues(qudit, x, y):
    """The 2d - 2 eigenvalues of chi which can differ from zero, in decreasing order, for one image at s = S_STOP."""
    levels, states = eigensystems(qudit.Z, qudit.values(x[None], y[None], S_STOP))
    levels, ground_state, excited_states = levels[0], states[0][:, 0], states[0][:, 1:]
    columns = np.einsum("a,iab,bm->im", ground_state.conj(), qudit.X, excited_states, optimize=True)
    columns = columns * np.sqrt(2 / (levels[1:] - levels[0]))           # chi = Re[columns columns^dagger]
    real_columns = np.concatenate([columns.real, columns.imag], 1)
    return np.sort(np.linalg.eigvalsh(real_columns.T @ real_columns))[::-1]


def predicted_variance(eigenvalues):
    c = eigenvalues.clip(max=0.999)
    return c ** 2 * S_STOP ** 2 / ((1 - c) * (1 - ETA * (1 - c) / 2))


def number_of_directions(variances):
    """Participation ratio, i.e., the effective number of directions in which the images vary."""
    return variances.sum(-1) ** 2 / (variances ** 2).sum(-1)


def fixed_points(measure, x, y, tolerance=1e-6):
    """End points of the descent without kicks at s = S_STOP, and the number of images which have not converged."""
    x, active = x.copy(), np.arange(len(x))
    for _ in range(N_FIXED_POINT_STEPS):
        measured = measure(x[active], y[active], S_STOP)
        change = np.linalg.norm(measured - x[active], axis=1)
        x[active] = measured
        active = active[change > tolerance]
        if len(active) == 0:
            break
    return x, len(active)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="file written by train_qudit.py")
    parser.add_argument("--per-class", type=int, default=30, help="generated images of each class")
    parser.add_argument("--out", help="JSON file for the result")
    args = parser.parse_args()

    qudit = TrainedQudit(args.model)
    eye = np.eye(N_CLASSES)
    labels = class_labels(args.per_class)
    y = eye[labels]
    target = lambda x, s: qudit.measured_images(x, y, s)

    data = load_data("mnist")
    chosen = np.random.default_rng(0).permutation(len(data.x_test))[:200]
    spectrum = np.mean([response_eigenvalues(qudit, data.x_test[i], eye[data.y_test[i]]) for i in chosen], 0)

    # Generation, continued at the last noise strength until the distribution of the images is stationary.
    rng = np.random.default_rng(500)
    x = 0.3 * rng.normal(size=(len(labels), N_PIXELS))
    x = descend(x, target, [noise_strength(t) for t in range(N_STEPS)] + [S_STOP] * N_STATIONARY_STEPS, rng)
    generated = target(x, S_STOP)
    end_points, not_converged = fixed_points(qudit.measured_images, x, y)

    classes = []
    for k in range(N_CLASSES):
        measured = np.linalg.svd(generated[labels == k] - generated[labels == k].mean(0), compute_uv=False) ** 2
        measured /= args.per_class - 1
        eigenvalues = np.array([response_eigenvalues(qudit, point, eye[k]) for point in end_points[labels == k]])
        predicted = predicted_variance(eigenvalues)
        classes.append({"class": k, "variance_measured": float(measured.sum()),
                        "variance_linear_response": float(predicted.sum(1).mean()),
                        "directions_measured": float(number_of_directions(measured)),
                        "directions_linear_response": float(number_of_directions(predicted).mean()),
                        "largest_eigenvalue": float(eigenvalues[:, 0].mean()),
                        "mean_eigenvalues": eigenvalues.mean(0).tolist()})
    mean = {key: float(np.mean([row[key] for row in classes])) for key in classes[0]
            if key not in ("class", "mean_eigenvalues")}
    result = {"d": qudit.d, "images_per_class": args.per_class, "not_converged": not_converged,
              "mean_eigenvalues_test_images": spectrum.tolist(), "mean_over_classes": mean, "classes": classes}
    print({"d": qudit.d, "not_converged": not_converged, **mean})
    if args.out:
        write_json(result, args.out)


if __name__ == "__main__":
    main()
