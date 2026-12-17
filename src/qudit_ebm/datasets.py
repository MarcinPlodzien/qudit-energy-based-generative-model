"""MNIST and Fashion-MNIST as centred pixel vectors.

Each 28 x 28 grey-scale image is flattened to a vector of D = 784 pixels, divided by 255 and centred by the mean
training image, so that the zero vector is the average image. Every data set contributes the first N_TRAIN training
and N_TEST test images, with all ten classes.

The arrays are read from <data_dir>/mnist.npz and <data_dir>/fashion_mnist.npz, each with the uint8 arrays x_train,
y_train, x_test, y_test in the original order of the data sets; scripts/prepare_datasets.py downloads and writes them.
Sources: LeCun et al., Proc. IEEE 86, 2278 (1998), doi:10.1109/5.726791 (MNIST);
Xiao, Rasul and Vollgraf, arXiv:1708.07747 (2017) (Fashion-MNIST).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_TRAIN, N_TEST = 20000, 2000
FILE_NAMES = {"mnist": "mnist.npz", "fashion": "fashion_mnist.npz"}
CLASS_NAMES = {
    "mnist": [str(k) for k in range(10)],
    "fashion": ["tshirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"],
}
IMAGE_SHAPE = (28, 28)


@dataclass(frozen=True)
class ImageData:
    """Centred training and test images (float32, (n, D)) with integer labels, and the mean training image (D,).

    train + mean are the uncentred images in [0, 1], on which the classifier of scores.py is trained.
    """
    train: np.ndarray
    train_labels: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray
    mean: np.ndarray
    uncentred_train: np.ndarray
    classes: list


def data_file(dataset, data_dir):
    """Path of the prepared npz file of a data set ("mnist" or "fashion")."""
    if dataset not in FILE_NAMES:
        raise ValueError(f"dataset must be one of {tuple(FILE_NAMES)}, got {dataset!r}")
    return Path(data_dir) / FILE_NAMES[dataset]


def load_images(dataset, data_dir, n_train=N_TRAIN, n_test=N_TEST):
    """The first n_train training and n_test test images of a data set, scaled to [0, 1] and centred."""
    path = data_file(dataset, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/prepare_datasets.py first")
    with np.load(path) as arrays:
        train = arrays["x_train"][:n_train].reshape(n_train, -1).astype(np.float32) / 255
        test = arrays["x_test"][:n_test].reshape(n_test, -1).astype(np.float32) / 255
        train_labels = np.asarray(arrays["y_train"][:n_train]).astype(int)
        test_labels = np.asarray(arrays["y_test"][:n_test]).astype(int)
    mean = train.mean(0)
    return ImageData(train - mean, train_labels, test - mean, test_labels, mean, train, CLASS_NAMES[dataset])


def first_of_each_class(images, labels, num_classes, per_class):
    """The first `per_class` images of every class, ordered by class; returns (num_classes * per_class, D)."""
    return np.concatenate([images[labels == c][:per_class] for c in range(num_classes)])


def to_display(images, mean):
    """Centred images (..., D) as displayable 28 x 28 images: the mean image added and clipped to [0, 1]."""
    return np.clip(np.asarray(images) + mean, 0, 1).reshape(*np.shape(images)[:-1], *IMAGE_SHAPE)
