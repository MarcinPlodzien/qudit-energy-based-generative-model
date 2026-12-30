"""Distances between generated images and test images, in the pixels and in the features of the network.

For each class 100 generated images G are compared with two disjoint sets A and B of 100 test images.
    test to generated:  mean distance from an image of A to the nearest image of G, divided by the one to B
    generated to test:  mean distance from an image of G to the nearest image of A, divided by the one from B to A
A value of one means that the images are as close as test images are to each other. The features are the 128 outputs
of the first dense layer of the network of second_classifier.py. As a reference the class mean with white noise is
used, whose strength is chosen such that the variety V is the same as in the Gibbs state.

The script reads the images which are stored by train_qudit.py for d = 8 and the seeds 0, 1 and 2, in both states.

    python scripts/distances_to_test_images.py mnist --out results/distances_to_test_images/mnist.json
"""
import argparse
import os

import numpy as np
import torch

from common import (N_CLASSES, N_PIXELS, ROOT, class_labels, distance_within_classes, fit_logistic_regression,
                    load_data, load_network, network_outputs, random_test_images, squared_distances, write_json)

COMPARED = {"mnist": (("ground", 1), ("ground", 3), ("gibbs", 3)),
            "fashion": (("ground", 2), ("ground", 3), ("gibbs", 3))}


def mean_distance_to_nearest(a, b):
    return np.sqrt(squared_distances(a, b).min(1)).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=("mnist", "fashion"), help="data set")
    parser.add_argument("--models", default=os.path.join(ROOT, "models"), help="folder with the trained qudits")
    parser.add_argument("--out", help="JSON file for the result")
    args = parser.parse_args()
    torch.set_num_threads(1)

    data = load_data(args.name)
    rng = np.random.default_rng(12345)
    classifier = fit_logistic_regression(data, rng)
    test_images = random_test_images(data, 200, rng).reshape(N_CLASSES, 200, N_PIXELS)
    set_a, set_b = test_images[:, :100], test_images[:, 100:]
    labels = class_labels(100)
    reference = distance_within_classes(set_a.reshape(-1, N_PIXELS), labels)
    network, _ = load_network(args.name)
    features = lambda images: network_outputs(network[:-2], images).astype(float)

    def compare(images):
        by_class = images.reshape(N_CLASSES, 100, N_PIXELS).astype(float)
        result = {"R": float(classifier.score(images, labels)), "V": distance_within_classes(images, labels) / reference}
        for space, transform in (("pixels", lambda images: images), ("features", features)):
            d = np.zeros(4)
            for k in range(N_CLASSES):
                g, a, b = transform(by_class[k]), transform(set_a[k]), transform(set_b[k])
                d += [mean_distance_to_nearest(a, g), mean_distance_to_nearest(a, b),
                      mean_distance_to_nearest(g, a), mean_distance_to_nearest(b, a)]
            result[space] = {"test to generated": d[0] / d[1], "generated to test": d[2] / d[3]}
        return result

    result = {}
    for state, g in COMPARED[args.name]:
        files = [os.path.join(args.models, f"{args.name}_d8_{state}_seed{seed}.npz") for seed in range(3)]
        result[f"{state} state, g={g}"] = [compare(np.load(file)[f"generated, g={g}"].astype(float)) for file in files]

    variety = np.mean([row["V"] for row in result["gibbs state, g=3"]])
    rng = np.random.default_rng(0)
    class_means = np.array([data.x_train[data.y_train == k].mean(0) for k in range(N_CLASSES)])
    low, high = 0.0, 0.5
    for _ in range(12):
        strength = (low + high) / 2
        images = np.clip(class_means[labels] + strength * rng.normal(size=(len(labels), N_PIXELS)), 0, 1)
        noisy_means = compare(images)
        low, high = (strength, high) if noisy_means["V"] < variety else (low, strength)
    result["class mean with noise"] = [noisy_means]

    for model, rows in result.items():
        print(model, {"R": np.mean([row["R"] for row in rows]).round(3), "V": np.mean([row["V"] for row in rows]).round(3)},
              {space: {key: np.mean([row[space][key] for row in rows]).round(3) for key in rows[0][space]}
               for space in ("pixels", "features")})
    if args.out:
        write_json(result, args.out)


if __name__ == "__main__":
    main()
