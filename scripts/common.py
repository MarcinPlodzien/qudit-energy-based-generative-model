"""Data, classifiers, generation and measures which are shared by the scripts."""
import json
import os
from types import SimpleNamespace

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_FILES = {"mnist": "mnist.npz", "fashion": "fashion_mnist.npz"}

N_PIXELS, N_CLASSES = 784, 10
S_MIN, S_MAX = 0.05, 1.5      # smallest and largest noise strength in the training
S_STOP = 0.4                  # noise strength at the end of the generation
ETA, N_STEPS = 0.05, 600      # step size and number of steps of the generation


# ---------------------------------------------------------------- data and files
def load_data(name):
    """Images (rescaled to [0, 1], one row for each image) and labels of 'mnist' or 'fashion'."""
    file = os.path.join(ROOT, "data", DATA_FILES[name])
    if not os.path.exists(file):
        raise SystemExit(f"{file} is missing. The section 'Data' of README.md describes how to obtain it.")
    stored = np.load(file)
    images = lambda key: stored[key].reshape(-1, N_PIXELS) / 255.0
    labels = lambda key: stored[key].astype(int).ravel()
    return SimpleNamespace(x_train=images("x_train"), y_train=labels("y_train"),
                           x_test=images("x_test"), y_test=labels("y_test"))


def write_json(content, file):
    os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True)
    with open(file, "w") as f:
        json.dump(content, f, indent=1)


# ---------------------------------------------------------------- classifiers of the generated images
def fit_logistic_regression(data, rng):
    """Independent classifier: multinomial logistic regression, trained on 20 000 training images."""
    from sklearn.linear_model import LogisticRegression
    subset = rng.permutation(len(data.x_train))[:20000]
    return LogisticRegression(max_iter=300).fit(data.x_train[subset], data.y_train[subset])


def convolutional_network():
    """Second classifier: three convolutional and two dense layers."""
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Dropout(0.3),
        nn.Linear(64 * 49, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, N_CLASSES))


def load_network(name):
    """Trained network and its accuracy for the test images (file written by 'second_classifier.py train')."""
    import torch
    stored = torch.load(os.path.join(ROOT, "models", f"cnn_{name}.pt"))
    network = convolutional_network()
    network.load_state_dict(stored["state"])
    return network.eval(), stored["test_acc"]


def network_outputs(network, images, batch=1000):
    import torch
    with torch.no_grad():
        parts = [network(torch.tensor(images[i:i + batch].reshape(-1, 1, 28, 28), dtype=torch.float32))
                 for i in range(0, len(images), batch)]
    return torch.cat(parts).numpy()


# ---------------------------------------------------------------- measures
def squared_distances(a, b):
    return np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T, 0)


def nearest_neighbour_distance(images):
    """Mean distance of an image to the nearest other image of the set."""
    d2 = squared_distances(images, images)
    np.fill_diagonal(d2, np.inf)
    return float(np.sqrt(d2.min(1)).mean())


def distance_within_classes(images, labels):
    """Mean over the classes of the nearest-neighbour distance; numerator and denominator of the variety V."""
    return float(np.mean([nearest_neighbour_distance(images[labels == k]) for k in range(N_CLASSES)]))


def random_test_images(data, per_class, rng):
    """Randomly chosen test images, sorted by class."""
    parts = []
    for k in range(N_CLASSES):
        images = data.x_test[data.y_test == k]
        parts.append(images[rng.permutation(len(images))[:per_class]])
    return np.concatenate(parts)


def class_labels(per_class):
    return np.repeat(np.arange(N_CLASSES), per_class)


# ---------------------------------------------------------------- generation
def noise_strength(t):
    """Noise strength of step t, which decreases geometrically from S_MAX to S_STOP."""
    return S_MAX * (S_STOP / S_MAX) ** (t / (N_STEPS - 1))


def haar_random_images(X, n_images, rng):
    """Expectation values of the pixel operators X in Haar-random states."""
    d = X.shape[-1]
    states = rng.normal(size=(n_images, d)) + 1j * rng.normal(size=(n_images, d))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    return np.einsum("na,iab,nb->ni", states.conj(), X, states, optimize=True).real


def guided_target(measure, x, y, s, g, restrict=True):
    """Target of the generation: measured image with the label amplification g, restricted to [0, 1]."""
    with_label = measure(x, y, s)
    target = with_label if g == 0 else with_label + g * (with_label - measure(x, 0 * y, s))
    return np.clip(target, 0, 1) if restrict else target


def descend(x, target, noise_strengths, rng, eta=ETA):
    """Steps of the noisy descent towards target(x, s), one for each noise strength; returns the last image.

    rng = None omits the random kicks.
    """
    for s in noise_strengths:
        x = x - eta * (x - target(x, s))
        if rng is not None:
            x = x + np.sqrt(2 * eta) * s * rng.normal(size=x.shape)
    return x


def noisy_descent(x, target, rng, first_step=0):
    """Generation from the image x, starting at the step first_step; returns the target at the last image."""
    x = descend(x, target, [noise_strength(t) for t in range(first_step, N_STEPS)], rng)
    return target(x, S_STOP)


def generate(qudit, labels, g, rng, beta=None):
    """Images generated by a trained qudit for the requested labels, in the ground state or in the Gibbs state."""
    y = np.eye(N_CLASSES)[labels]
    measure = lambda x, y, s: qudit.measured_images(x, y, s, beta)
    x = haar_random_images(qudit.X, len(labels), rng)
    return noisy_descent(x, lambda x, s: guided_target(measure, x, y, s, g), rng)
