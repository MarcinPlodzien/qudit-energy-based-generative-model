"""End-to-end smoke test: a few training steps at d = 2 on a few random images, the ground-state map, generation from
Gaussian samples, retrieval and the scores."""
import jax
import numpy as np

from qudit_ebm import generation, retrieval, scores, training
from qudit_ebm.ground_state import ground_state_map_in_chunks


def test_train_generate_retrieve_and_score():
    rng = np.random.default_rng(0)
    images = rng.normal(size=(40, 16)).astype(np.float32)
    labels = np.repeat([0, 1], 20)
    images[labels == 1] += 1.0
    X, history, _ = training.train_operators(images, d=2, w=0.0, steps=30, batch_size=10, learning_rate=3e-2, seed=0,
                                             log_every=None)
    X = np.asarray(X)
    assert X.shape == (16, 2, 2) and np.allclose(X, X.conj().swapaxes(1, 2))
    assert np.isfinite(history[-1, 1])
    initial_loss = float(training.qcml_loss(
        training.init_real_parameters(jax.random.PRNGKey(0), 16, 2, images.std()), images, 0.0))
    assert history[-1, 1] < initial_loss

    _, xbar, sigma2 = ground_state_map_in_chunks(X, images)
    assert xbar.shape == images.shape and np.all(sigma2 > -1e-9)
    samples, requested = generation.class_gaussian_samples(images, labels, 2, 15, rng)
    generated = generation.generate(X, samples)
    final = retrieval.retrieve(X, samples, 5, 0.5)
    _, distances = retrieval.retrieve_with_distances(X, samples, generated, 5, 1.0)
    assert generated.shape == final.shape == samples.shape and distances.shape == (6, len(samples))
    np.testing.assert_allclose(distances[1], 0, atol=1e-10)         # one step at eta = 1 is the ground-state map
    precision, recall = scores.precision_recall(images, generated, k=3)
    assert 0 <= precision <= 1 and 0 <= recall <= 1
    classifier = scores.fit_classifier(images + 0.5, labels)
    assert 0 <= scores.conditional_accuracy(classifier, generated, 0.5, requested) <= 1
