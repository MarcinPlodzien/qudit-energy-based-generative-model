"""Conditional generation from class-wise Gaussian samples and its scores (input of Figs. 1, 3, 4 and 5).

For every class a Gaussian distribution is fitted to the centred training images of the class, 200 samples are drawn
per class, and each sample z is mapped to the generated image xbar(z) by the trained operators of every qudit
dimension. Generated images and the Gaussian samples themselves are scored against the 2000 test images by k-NN
precision and recall (k = 5) and by the conditional accuracy of a logistic-regression classifier.

Output:
    results/gaussian_samples_<dataset>.npz   scores of the Gaussian samples, the first 20 samples of every class, the
                                             first 10 test images and the first training image of every class, the
                                             mean image and the class names
    results/conditional_<dataset>_d<d>.npz   scores of the generated images (Fig. 3(b), (c)) and the generated images
                                             of the first 20 samples of every class (Figs. 4, 5)

Needs data/ (scripts/prepare_datasets.py) and results/encoder_<dataset>_d<d>_w0.npz (scripts/train_encoder.py).
Run (a few minutes per data set):
    nice -n 10 python scripts/generate_conditional.py --dataset mnist
    nice -n 10 python scripts/generate_conditional.py --dataset fashion
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402

import numpy as np  # noqa: E402

from qudit_ebm.datasets import first_of_each_class, load_images  # noqa: E402
from qudit_ebm.generation import class_gaussian_samples, generate  # noqa: E402
from qudit_ebm.operators import as_operators  # noqa: E402
from qudit_ebm.scores import conditional_accuracy, fit_classifier, precision_recall  # noqa: E402
from repository_paths import (DATA, DATASETS, IMAGE_DIMENSIONS, RESULTS, conditional_file, encoder_file,  # noqa: E402
                              gaussian_samples_file)

SAMPLES_PER_CLASS = 200
EXAMPLES_PER_CLASS = 20               # generated images stored per class for the galleries
TEST_EXAMPLES_PER_CLASS = 10


def scores(images, data, classifier, requested):
    """Precision, recall and conditional accuracy of centred images against the test images."""
    precision, recall = precision_recall(data.test, images)
    accuracy = conditional_accuracy(classifier, images, data.mean, requested)
    print(f"    precision {precision:.3f}  recall {recall:.3f}  conditional accuracy {accuracy:.3f}", flush=True)
    return dict(precision=precision, recall=recall, conditional_accuracy=accuracy)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--d", type=int, nargs="+", default=list(IMAGE_DIMENSIONS), help="qudit dimensions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default=DATA)
    parser.add_argument("--encoder-dir", default=RESULTS)
    parser.add_argument("--output-dir", default=RESULTS)
    args = parser.parse_args()

    data = load_images(args.dataset, args.data_dir)
    num_classes = len(data.classes)
    rng = np.random.default_rng(args.seed)
    # The runs of the paper drew one subset of 500 test images from this generator before the Gaussian samples (for a
    # kernel-width estimate of a score not used in the paper); the draw is repeated so that the samples are the same.
    rng.choice(len(data.test), 500, replace=False)
    samples, requested = class_gaussian_samples(data.train, data.train_labels, num_classes, SAMPLES_PER_CLASS, rng)
    classifier = fit_classifier(data.uncentred_train, data.train_labels)
    stored = np.arange(num_classes)[:, None] * SAMPLES_PER_CLASS + np.arange(EXAMPLES_PER_CLASS)[None]

    os.makedirs(args.output_dir, exist_ok=True)
    print("Gaussian samples", flush=True)
    np.savez_compressed(
        gaussian_samples_file(args.dataset, args.output_dir), dataset=args.dataset, seed=args.seed,
        samples_per_class=SAMPLES_PER_CLASS, examples=samples[stored], mean=data.mean, classes=np.array(data.classes),
        test_examples=first_of_each_class(data.test, data.test_labels, num_classes, TEST_EXAMPLES_PER_CLASS
                                          ).reshape(num_classes, TEST_EXAMPLES_PER_CLASS, -1),
        train_examples=first_of_each_class(data.train, data.train_labels, num_classes, 1),
        **scores(samples, data, classifier, requested))

    for d in args.d:
        X = as_operators(np.load(encoder_file(args.dataset, d, 0.0, args.encoder_dir))["X"])
        print(f"d={d}", flush=True)
        generated = generate(X, samples)
        np.savez_compressed(conditional_file(args.dataset, d, args.output_dir), dataset=args.dataset, d=d,
                            seed=args.seed, samples_per_class=SAMPLES_PER_CLASS, examples=generated[stored],
                            **scores(generated, data, classifier, requested))


if __name__ == "__main__":
    main()
