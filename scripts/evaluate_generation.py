"""Right-class share R and variety V of a trained qudit for a chosen state, temperature and label amplification.

The script is used for the comparison with the limits for commuting operators (g = 0 and g = 3) and for the use of a
trained qudit at another temperature than the one of its training.

    python scripts/evaluate_generation.py models/mnist_d2_ground_seed0.npz --g 0
    python scripts/evaluate_generation.py models/mnist_d8_gibbs_seed0.npz --state ground        trained in the Gibbs state
    python scripts/evaluate_generation.py models/mnist_d8_ground_seed0.npz --state gibbs --beta 0.03
"""
import argparse

import numpy as np

from common import (N_CLASSES, class_labels, distance_within_classes, fit_logistic_regression, generate, load_data,
                    random_test_images, write_json)
from qudit import TrainedQudit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="file written by train_qudit.py")
    parser.add_argument("--name", choices=("mnist", "fashion"), default="mnist", help="data set of the training")
    parser.add_argument("--state", choices=("ground", "gibbs"), default="ground")
    parser.add_argument("--beta", type=float, help="inverse temperature of the Gibbs state (default: the trained one)")
    parser.add_argument("--g", type=float, default=3.0, help="label amplification")
    parser.add_argument("--seed", type=int, default=600)
    parser.add_argument("--per-class", type=int, default=100, help="generated images of each class")
    parser.add_argument("--out", help="JSON file for the result")
    args = parser.parse_args()

    data = load_data(args.name)
    qudit = TrainedQudit(args.model)
    beta = None if args.state == "ground" else (args.beta or qudit.beta)
    labels = class_labels(args.per_class)
    images = generate(qudit, labels, args.g, np.random.default_rng(args.seed), beta)

    classifier = fit_logistic_regression(data, np.random.default_rng(1))
    correct = (classifier.predict(images) == labels).reshape(N_CLASSES, -1).mean(1)
    reference = distance_within_classes(random_test_images(data, args.per_class, np.random.default_rng(4)), labels)
    n_images = qudit.d if args.g == 0 else qudit.d ** 2
    result = {"name": args.name, "d": qudit.d, "state": args.state, "beta": beta, "g": args.g, "seed": args.seed,
              "images_per_class": args.per_class, "R": float(correct.mean()), "R_of_each_class": correct.tolist(),
              "limit_commuting_operators": min(1.0, n_images / N_CLASSES),
              "V": distance_within_classes(images, labels) / reference}
    print(result)
    if args.out:
        write_json(result, args.out)


if __name__ == "__main__":
    main()
