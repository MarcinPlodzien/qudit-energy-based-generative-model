"""Check of the energies and of the measured images from Quimera.jax against a direct diagonalisation in NumPy.

For each trained qudit 20 noisy test images are used at the noise strengths 0.05, 0.4 and 1.5, with and without the
label, in the ground state or, for a qudit trained in the Gibbs state, at the trained temperature.

    python scripts/check_with_quimera.py mnist models/mnist_d8_ground_seed0.npz models/mnist_d8_gibbs_seed0.npz
"""
import argparse
import os

import numpy as np

from common import N_CLASSES, S_MAX, S_MIN, S_STOP, load_data, write_json
from qudit import TrainedQudit, eigensystems

N_IMAGES = 20


def direct_diagonalisation(qudit, z, beta):
    """Energies and measured image for one set of values z, with the Hamiltonian written as a sum of squares."""
    shifted = qudit.Z - z[:, None, None] * np.eye(qudit.d)
    levels, states = np.linalg.eigh(0.5 * np.einsum("aij,ajk->ik", shifted, shifted))
    populations = np.eye(qudit.d)[0] if beta is None else np.exp(-beta * (levels - levels[0]))
    density_matrix = (states * populations / populations.sum()) @ states.conj().T
    return levels, np.einsum("ij,aji->a", density_matrix, qudit.X).real


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=("mnist", "fashion"), help="data set of the training")
    parser.add_argument("models", nargs="+", help="files written by train_qudit.py")
    parser.add_argument("--out", help="JSON file for the result")
    args = parser.parse_args()

    data, results = load_data(args.name), []
    for file in args.models:
        qudit = TrainedQudit(file)
        beta = qudit.beta if "_gibbs_" in os.path.basename(file) else None
        rng = np.random.default_rng(0)
        chosen = rng.permutation(len(data.x_test))[:N_IMAGES]
        deviation_energy = deviation_pixel = 0.0
        for s in (S_MIN, S_STOP, S_MAX):
            x = data.x_test[chosen] + s * rng.normal(size=(N_IMAGES, qudit.X.shape[0]))
            for y in (np.zeros((N_IMAGES, N_CLASSES)), np.eye(N_CLASSES)[data.y_test[chosen]]):
                z = qudit.values(x, y, s)
                levels, images = eigensystems(qudit.Z, z)[0], qudit.measured_images(x, y, s, beta)
                for n in range(N_IMAGES):
                    direct_levels, direct_image = direct_diagonalisation(qudit, z[n], beta)
                    deviation_energy = max(deviation_energy, np.abs(levels[n] - direct_levels).max())
                    deviation_pixel = max(deviation_pixel, np.abs(images[n] - direct_image).max())
        results.append({"model": os.path.basename(file), "d": qudit.d, "state": "ground" if beta is None else "gibbs",
                        "largest_deviation_of_a_pixel": float(deviation_pixel),
                        "largest_deviation_of_an_energy": float(deviation_energy)})
        print(results[-1], flush=True)
    if args.out:
        write_json(results, args.out)


if __name__ == "__main__":
    main()
