"""Tests of qudit_ebm.scores: the participation ratio, the kernel distance and the variety and delta_MMD of the paper,
precision and recall against their Heaviside formula, and the scores stored in results/ when the data sets are
available."""
from pathlib import Path

import numpy as np
import pytest

from qudit_ebm import scores

REPOSITORY = Path(__file__).resolve().parents[1]


def brute_force_precision_recall(real, generated, k):
    """P = 1/n sum_i Theta[-min_j (|x_i - y_j| - r_k(y_j))], R likewise with the roles exchanged, Theta(0) = 1."""
    def radius(points, i):
        return np.sort([np.linalg.norm(points[i] - p) for p in points])[k]
    real_radii = [radius(real, j) for j in range(len(real))]
    generated_radii = [radius(generated, i) for i in range(len(generated))]
    precision = np.mean([min(np.linalg.norm(x - y) - r for y, r in zip(real, real_radii)) <= 0 for x in generated])
    recall = np.mean([min(np.linalg.norm(y - x) - r for x, r in zip(generated, generated_radii)) <= 0 for y in real])
    return precision, recall


def test_precision_recall_against_definition():
    rng = np.random.default_rng(0)
    real = rng.normal(size=(60, 5))
    for generated in (rng.normal(size=(50, 5)), 0.3 * rng.normal(size=(50, 5)), rng.normal(size=(50, 5)) + 1.5):
        np.testing.assert_allclose(scores.precision_recall(real, generated, k=5),
                                   brute_force_precision_recall(real, generated, 5), atol=1e-12)


@pytest.mark.skipif(not (REPOSITORY / "data" / "mnist.npz").exists(), reason="MNIST not prepared")
def test_stored_scores_of_the_gaussian_samples_and_of_d2():
    """Regenerate the MNIST Gaussian samples and their images at d = 2 and score them as in the paper."""
    from qudit_ebm.datasets import load_images
    from qudit_ebm.generation import class_gaussian_samples, generate
    from qudit_ebm.operators import as_operators

    data = load_images("mnist", REPOSITORY / "data")
    rng = np.random.default_rng(0)
    rng.choice(len(data.test), 500, replace=False)            # the draw of scripts/generate_conditional.py
    samples, _ = class_gaussian_samples(data.train, data.train_labels, 10, 200, rng)
    stored = np.load(REPOSITORY / "results" / "gaussian_samples_mnist.npz")
    np.testing.assert_array_equal(samples.reshape(10, 200, -1)[:, :20], stored["examples"])
    assert scores.precision_recall(data.test, samples) == (float(stored["precision"]), float(stored["recall"]))
    generated = generate(as_operators(np.load(REPOSITORY / "results" / "encoder_mnist_d2_w0.npz")["X"]), samples)
    stored = np.load(REPOSITORY / "results" / "conditional_mnist_d2.npz")
    np.testing.assert_allclose(scores.precision_recall(data.test, generated),
                               (float(stored["precision"]), float(stored["recall"])), atol=1e-3)


def test_participation_ratio_counts_directions_of_equal_variance():
    rng = np.random.default_rng(1)
    for n in (1, 3, 7):
        basis = np.linalg.qr(rng.standard_normal((50, n)))[0].T          # n orthonormal directions in 50 dimensions
        images = np.concatenate([basis, -basis])                          # equal variance along each direction
        assert np.isclose(scores.participation_ratio(images), n)
    images = rng.standard_normal((400, 3)) * np.array([1.0, 1.0, 1e-3])
    assert scores.participation_ratio(images) == pytest.approx(2.0, rel=0.1)


def test_squared_mmd_vanishes_for_identical_sets_and_grows_with_separation():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((100, 16))
    widths = scores.kernel_widths(16)
    assert abs(scores.squared_mmd(a, a, widths)) < 1e-12
    distances = [scores.squared_mmd(a, a + shift, widths) for shift in (0.1, 0.5, 2.0)]
    assert distances[0] < distances[1] < distances[2]


@pytest.mark.skipif(not (REPOSITORY / "data" / "mnist.npz").exists(), reason="MNIST not prepared")
def test_stored_variety_and_mmd_of_the_gaussian_samples():
    """Variety and delta_MMD of the MNIST Gaussian samples as stored by scripts/score_variety_mmd.py."""
    from qudit_ebm.datasets import load_images
    from qudit_ebm.generation import class_gaussian_samples

    data = load_images("mnist", REPOSITORY / "data")
    rng = np.random.default_rng(0)
    rng.choice(len(data.test), 500, replace=False)
    samples, requested = class_gaussian_samples(data.train, data.train_labels, 10, 200, rng)
    stored = np.load(REPOSITORY / "results" / "variety_mmd_mnist.npz")
    v, delta = scores.variety_and_mmd(samples, requested, data.train, data.train_labels, data.test, data.test_labels, 10)
    np.testing.assert_allclose((v, delta), stored["gaussian"][:2], rtol=1e-6)
