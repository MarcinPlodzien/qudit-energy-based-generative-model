"""Two copies of a trajectory: does the generation select one of many stored images?

The generation is carried out until a chosen step, the current image is copied, and the copy is continued with other
random kicks, see G. Biroli, T. Bonnaire, V. de Bortoli and M. Mezard, Nat. Commun. 15, 9957 (2024). The script gives
the distance of the two final images as a function of the noise strength at which they are separated (MNIST, g = 3).

    python scripts/two_copies.py models/mnist_d8_ground_seed0.npz --out results/two_copies/mnist_d8.json
"""
import argparse

import numpy as np

from common import (N_CLASSES, N_STEPS, S_STOP, class_labels, descend, distance_within_classes, guided_target,
                    haar_random_images, load_data, noise_strength, noisy_descent, random_test_images, write_json)
from qudit import TrainedQudit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="file written by train_qudit.py")
    parser.add_argument("--g", type=float, default=3.0, help="label amplification")
    parser.add_argument("--per-class", type=int, default=50, help="trajectories for each class")
    parser.add_argument("--out", help="JSON file for the result")
    args = parser.parse_args()

    qudit = TrainedQudit(args.model)
    labels = class_labels(args.per_class)
    y = np.eye(N_CLASSES)[labels]
    test_images = random_test_images(load_data("mnist"), 100, np.random.default_rng(4))
    reference = distance_within_classes(test_images, class_labels(100))
    target = lambda x, s: guided_target(qudit.measured_images, x, y, s, args.g)

    separations = list(range(0, N_STEPS, N_STEPS // 12)) + [N_STEPS - 1]
    x = haar_random_images(qudit.X, len(labels), np.random.default_rng(100))
    rng, stored = np.random.default_rng(200), {}
    for t in range(N_STEPS):
        if t in separations:
            stored[t] = x
        x = descend(x, target, [noise_strength(t)], rng)
    first = target(x, S_STOP)
    result = {"d": qudit.d, "g": args.g, "trajectories": len(labels),
              "test_images_nearest_neighbour": reference, "separations": []}
    for i, t in enumerate(separations):
        second = noisy_descent(stored[t], target, np.random.default_rng(300 + i), first_step=t)
        distance = float(np.linalg.norm(first - second, axis=1).mean())
        result["separations"].append({"step": t, "noise_strength": noise_strength(t), "distance": distance,
                                      "distance_in_units_of_the_test_images": distance / reference})
        print(result["separations"][-1], flush=True)
    if args.out:
        write_json(result, args.out)


if __name__ == "__main__":
    main()
