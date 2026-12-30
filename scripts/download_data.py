"""Download of MNIST and Fashion-MNIST, written to data/mnist.npz and data/fashion_mnist.npz.

    python scripts/download_data.py
"""
import gzip
import os
import urllib.request

import numpy as np

from common import DATA_FILES, ROOT

SOURCES = {"mnist": "https://storage.googleapis.com/cvdf-datasets/mnist/",
           "fashion": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"}
FILES = {"x_train": "train-images-idx3-ubyte.gz", "y_train": "train-labels-idx1-ubyte.gz",
         "x_test": "t10k-images-idx3-ubyte.gz", "y_test": "t10k-labels-idx1-ubyte.gz"}


def read(url):
    """Array of an idx file: images (N, 28, 28) after a header of 16 bytes, labels (N,) after a header of 8 bytes."""
    with urllib.request.urlopen(url) as response:
        content = gzip.decompress(response.read())
    if "images" in url:
        return np.frombuffer(content, np.uint8, offset=16).reshape(-1, 28, 28)
    return np.frombuffer(content, np.uint8, offset=8)


def main():
    for name, source in SOURCES.items():
        file = os.path.join(ROOT, "data", DATA_FILES[name])
        if os.path.exists(file):
            print("exists:", file)
            continue
        os.makedirs(os.path.dirname(file), exist_ok=True)
        np.savez_compressed(file, **{key: read(source + address) for key, address in FILES.items()})
        print("written:", file)


if __name__ == "__main__":
    main()
