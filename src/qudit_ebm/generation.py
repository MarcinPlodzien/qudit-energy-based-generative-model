"""Conditional generation: a Gaussian sample of the requested class passed once through the ground-state map.

For every class c a Gaussian distribution N(m_c, Sigma_c) is fitted to the centred training images of that class,
with the sample mean m_c and the sample covariance Sigma_c regularised by COVARIANCE_REGULARISATION times the
identity. A generated image is

    x = xbar(z),    z ~ N(m_c, Sigma_c + 1e-4 I),

one step of retrieval at eta = 1 started at the Gaussian sample (paper, Eq. (proposal)). The qudit is trained on all
classes together, so the class is set by the Gaussian and the shape by the images that the qudit carries.
"""
import numpy as np

from .ground_state import ground_state_map_in_chunks

COVARIANCE_REGULARISATION = 1e-4


def gaussian_samples(images, num_samples, rng):
    """Samples (num_samples, D), float32, of the Gaussian with the mean and regularised covariance of images (n, D)."""
    covariance = np.cov(images.T) + COVARIANCE_REGULARISATION * np.eye(images.shape[1])
    cholesky = np.linalg.cholesky(covariance)
    return (images.mean(0) + rng.normal(size=(num_samples, images.shape[1])) @ cholesky.T).astype(np.float32)


def class_gaussian_samples(images, labels, num_classes, samples_per_class, rng):
    """Gaussian samples of every class in turn; returns the samples (num_classes * samples_per_class, D) and the
    requested class of each sample."""
    samples = np.concatenate([gaussian_samples(images[labels == c], samples_per_class, rng)
                              for c in range(num_classes)])
    return samples, np.repeat(np.arange(num_classes), samples_per_class)


def generate(X, samples):
    """Generated images xbar(z) of Gaussian samples z (n, D) for pixel operators X; returns (n, D)."""
    return ground_state_map_in_chunks(X, samples)[1]
