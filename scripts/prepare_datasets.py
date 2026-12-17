"""Download MNIST and Fashion-MNIST and write the npz files that qudit_ebm.datasets reads.

Produces data/mnist.npz and data/fashion_mnist.npz (uint8 arrays x_train, y_train, x_test, y_test in the original
order); the downloaded files stay in data/raw/. Neither folder is committed to the repository.

Sources: the MNIST archive of the Keras dataset mirror (LeCun et al., Proc. IEEE 86, 2278 (1998)) and the
Fashion-MNIST IDX files of Zalando Research (Xiao, Rasul and Vollgraf, arXiv:1708.07747),
https://github.com/zalandoresearch/fashion-mnist.

Run:  python scripts/prepare_datasets.py
"""
import argparse
import gzip
import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np

from repository_paths import DATA

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
FASHION_URL = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
FASHION_FILES = {"x_train": "train-images-idx3-ubyte.gz", "y_train": "train-labels-idx1-ubyte.gz",
                 "x_test": "t10k-images-idx3-ubyte.gz", "y_test": "t10k-labels-idx1-ubyte.gz"}


def download(url, path):
    """Download url to path unless the file is already there; an interrupted download leaves only a .part file."""
    if not path.exists():
        print("downloading", url, flush=True)
        partial = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
        partial.rename(path)
    return path


def read_idx(path):
    """Array stored in a gzipped IDX file (unsigned bytes; 16-byte header for images, 8-byte header for labels)."""
    with gzip.open(path, "rb") as f:
        raw = f.read()
    dimensions = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(dimensions))
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * dimensions).reshape(shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=DATA, type=Path)
    args = parser.parse_args()
    raw = args.data_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    mnist = download(MNIST_URL, raw / "mnist.npz")
    if hashlib.sha256(mnist.read_bytes()).hexdigest() != MNIST_SHA256:
        raise RuntimeError(f"{mnist} does not have the expected SHA-256 checksum")
    shutil.copyfile(mnist, args.data_dir / "mnist.npz")

    fashion = {key: read_idx(download(FASHION_URL + name, raw / name)) for key, name in FASHION_FILES.items()}
    np.savez_compressed(args.data_dir / "fashion_mnist.npz", **fashion)
    print("wrote", args.data_dir / "mnist.npz", "and", args.data_dir / "fashion_mnist.npz")


if __name__ == "__main__":
    main()
