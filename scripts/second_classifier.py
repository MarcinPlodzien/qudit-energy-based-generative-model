"""Second classifier: a convolutional network trained on the 60 000 training images.

    python scripts/second_classifier.py train mnist
        trains the network and writes models/cnn_mnist.pt
    python scripts/second_classifier.py evaluate mnist models/mnist_d2_ground_seed0.npz --g 3 --out result.json
        generates 100 images of each class with a trained qudit (ground state, or Gibbs state with --state gibbs) and
        assigns them with the logistic regression and with the network
"""
import argparse
import os

import numpy as np
import torch

from common import (N_CLASSES, ROOT, class_labels, convolutional_network, distance_within_classes,
                    fit_logistic_regression, generate, load_data, load_network, network_outputs, random_test_images,
                    write_json)
from qudit import TrainedQudit

SEED = 2026


def train(name, epochs=6, batch=128):
    torch.manual_seed(0)
    data = load_data(name)
    network = convolutional_network()
    optimiser = torch.optim.Adam(network.parameters(), 1e-3)
    images = torch.tensor(data.x_train.reshape(-1, 1, 28, 28), dtype=torch.float32)
    labels = torch.tensor(data.y_train)
    rng = np.random.default_rng(0)
    for epoch in range(epochs):
        network.train()
        order = rng.permutation(len(images))
        for i in range(0, len(images), batch):
            chosen = order[i:i + batch]
            loss = torch.nn.functional.cross_entropy(network(images[chosen]), labels[chosen])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        network.eval()
        accuracy = float((network_outputs(network, data.x_test).argmax(1) == data.y_test).mean())
        print(f"{name}, epoch {epoch + 1}: accuracy for the test images {accuracy:.4f}", flush=True)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    torch.save({"state": network.state_dict(), "test_acc": accuracy}, os.path.join(ROOT, "models", f"cnn_{name}.pt"))


def evaluate(args):
    data = load_data(args.name)
    network, accuracy_network = load_network(args.name)
    qudit = TrainedQudit(args.model)
    labels = class_labels(100)
    beta = qudit.beta if args.state == "gibbs" else None
    images = generate(qudit, labels, args.g, np.random.default_rng(SEED), beta)

    rng = np.random.default_rng(12345)
    classifier = fit_logistic_regression(data, rng)
    reference = distance_within_classes(random_test_images(data, 100, rng), labels)
    by_regression = classifier.predict(images)
    by_network = network_outputs(network, images).argmax(1)
    share_of_each_class = lambda predicted: (predicted == labels).reshape(N_CLASSES, -1).mean(1).tolist()
    result = {"name": args.name, "d": qudit.d, "state": args.state, "g": args.g,
              "R_regression": float((by_regression == labels).mean()), "R_network": float((by_network == labels).mean()),
              "same_class_by_both": float((by_regression == by_network).mean()),
              "V": distance_within_classes(images, labels) / reference,
              "R_of_each_class_regression": share_of_each_class(by_regression),
              "R_of_each_class_network": share_of_each_class(by_network),
              "accuracy_regression": float(classifier.score(data.x_test, data.y_test)),
              "accuracy_network": accuracy_network}
    print(result)
    if args.out:
        write_json(result, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("name", choices=("mnist", "fashion"))
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("name", choices=("mnist", "fashion"))
    evaluation.add_argument("model", help="file written by train_qudit.py")
    evaluation.add_argument("--g", type=float, default=3.0, help="label amplification")
    evaluation.add_argument("--state", choices=("ground", "gibbs"), default="ground")
    evaluation.add_argument("--out", help="JSON file for the result")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "train":
        train(args.name)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
