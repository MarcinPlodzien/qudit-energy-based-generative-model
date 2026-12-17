"""Variety V and kernel-distance ratio delta_MMD (qudit_ebm.scores) of the generated images at every qudit dimension,
of the Gaussian samples and of two reference generators (held-out real images, the class mean).

The Gaussian samples are drawn exactly as in scripts/generate_conditional.py (same seed, same draws), and the generated
images are their ground-state maps with the stored operators.

Output: results/variety_mmd_<dataset>.npz.
Run (a few minutes per data set):  QUIMERAJAX_PRECISION=single nice -n 10 python scripts/score_variety_mmd.py --dataset mnist
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402

import numpy as np  # noqa: E402

from qudit_ebm.datasets import load_images  # noqa: E402
from qudit_ebm.generation import class_gaussian_samples, generate  # noqa: E402
from qudit_ebm.operators import as_operators  # noqa: E402
from qudit_ebm.scores import conditional_accuracy, fit_classifier, variety_and_mmd  # noqa: E402
from repository_paths import DATA, DATASETS, IMAGE_DIMENSIONS, RESULTS, encoder_file  # noqa: E402

SAMPLES_PER_CLASS = 200


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    data = load_images(args.dataset, DATA)
    C = len(data.classes)
    rng = np.random.default_rng(args.seed)
    rng.choice(len(data.test), 500, replace=False)            # the same draws as scripts/generate_conditional.py
    samples, requested = class_gaussian_samples(data.train, data.train_labels, C, SAMPLES_PER_CLASS, rng)
    classifier = fit_classifier(data.uncentred_train, data.train_labels)

    def score(name, images, labels=requested):
        V, M = variety_and_mmd(images, labels, data.train, data.train_labels, data.test, data.test_labels, C)
        acc = conditional_accuracy(classifier, images, data.mean, labels)
        print(f"  {name:22s} V = {V:.3f}   delta_MMD = {M:.3f}   accuracy = {acc:.3f}", flush=True)
        return np.array([V, M, acc])

    out = {"dataset": args.dataset, "dims": np.array(IMAGE_DIMENSIONS), "columns": np.array(["V", "delta_MMD", "acc"])}
    # held-out real images: training images of each class after the first SAMPLES_PER_CLASS (disjoint from the reference)
    held = np.concatenate([data.train[data.train_labels == c][SAMPLES_PER_CLASS:2 * SAMPLES_PER_CLASS] for c in range(C)])
    held_labels = np.repeat(np.arange(C), SAMPLES_PER_CLASS)
    out["held_out_real"] = score("held-out real images", held, held_labels)
    means = np.stack([data.train[data.train_labels == c].mean(0) for c in range(C)])
    out["class_mean"] = score("class mean", means[requested])
    out["gaussian"] = score("Gaussian samples", samples)
    rows = []
    for d in IMAGE_DIMENSIONS:
        X = as_operators(np.load(encoder_file(args.dataset, d))["X"])
        rows.append(score(f"ground-state map d={d}", np.asarray(generate(X, samples))))
    out["generated"] = np.array(rows)
    np.savez_compressed(RESULTS / f"variety_mmd_{args.dataset}.npz", **out)
    print("saved", RESULTS / f"variety_mmd_{args.dataset}.npz")


if __name__ == "__main__":
    main()
