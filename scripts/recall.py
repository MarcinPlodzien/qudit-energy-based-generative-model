"""Recall of incomplete images: one half of the pixels of 300 test images is hidden and restored by the qudit.

The visible pixels are kept, and the hidden ones start from zero and are replaced by the measured ones at each of 200
steps, without a label and without random kicks. The restored images are assigned by the network of second_classifier.py.

    python scripts/recall.py mnist models/mnist_d8_ground_seed0.npz --hidden lower --out results/recall/mnist_ground_seed0_lower
"""
import argparse

import numpy as np

from common import N_CLASSES, N_PIXELS, S_MIN, load_data, load_network, network_outputs, write_json
from qudit import TrainedQudit

N_IMAGES, N_RECALL_STEPS = 300, 200
STORED_STEPS = (1, 3, 10, 30, 100, 200)


def hidden_pixels(kind):
    pixels = np.arange(N_PIXELS)
    if kind == "lower":
        return pixels >= N_PIXELS // 2
    if kind == "upper":
        return pixels < N_PIXELS // 2
    return np.isin(pixels, np.random.default_rng(7).permutation(N_PIXELS)[:N_PIXELS // 2])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=("mnist", "fashion"), help="data set")
    parser.add_argument("model", help="file written by train_qudit.py")
    parser.add_argument("--state", choices=("ground", "gibbs"), default="ground")
    parser.add_argument("--hidden", choices=("lower", "upper", "random"), default="lower", help="hidden half")
    parser.add_argument("--out", help="output files without extension (.json: values, .npz: images)")
    args = parser.parse_args()

    data = load_data(args.name)
    network, _ = load_network(args.name)
    original, labels = data.x_test[:N_IMAGES], data.y_test[:N_IMAGES]
    hidden = hidden_pixels(args.hidden)
    qudit = TrainedQudit(args.model)
    beta = qudit.beta if args.state == "gibbs" else None
    no_label = np.zeros((N_IMAGES, N_CLASSES))
    accuracy = lambda images: float((network_outputs(network, images).argmax(1) == labels).mean())
    error = lambda images: float(((images - original)[:, hidden] ** 2).sum(1).mean())

    x = original.copy()
    x[:, hidden] = 0
    incomplete = x.copy()
    with_mean_image = x.copy()
    with_mean_image[:, hidden] = data.x_train.mean(0)[hidden]
    result = {"name": args.name, "d": qudit.d, "state": args.state, "hidden": args.hidden,
              "accuracy_original": accuracy(original), "accuracy_incomplete": accuracy(incomplete),
              "accuracy_mean_image": accuracy(with_mean_image), "error_incomplete": error(incomplete),
              "error_mean_image": error(with_mean_image), "steps": []}
    for step in range(1, N_RECALL_STEPS + 1):
        x[:, hidden] = qudit.measured_images(x, no_label, S_MIN, beta)[:, hidden]
        if step in STORED_STEPS:
            result["steps"].append({"step": step, "error": error(x), "accuracy": accuracy(x)})
    print(result)
    if args.out:
        write_json(result, args.out + ".json")
        np.savez_compressed(args.out + ".npz", original=original, incomplete=incomplete, restored=x, labels=labels)


if __name__ == "__main__":
    main()
