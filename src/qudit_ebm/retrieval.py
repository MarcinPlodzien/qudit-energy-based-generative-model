"""Retrieval: gradient descent on the energy of an image.

By the Hellmann-Feynman theorem the force on an image is grad_x E0(x) = x - xbar(x), so a descent step of size eta is

    x_{n+1} = x_n - eta (x_n - xbar(x_n)) = (1 - eta) x_n + eta xbar(x_n)

(paper, Eq. (retrieval)). Every step with 0 < eta < 2 lowers the energy. Near a fixed point x = xbar(x) a deviation
along an eigenvector of the response matrix chi with eigenvalue lambda is multiplied by 1 - eta + eta lambda, so the
fixed point attracts when every eigenvalue of chi lies below one (ground_state.response_eigenvalues).
"""
import jax
import jax.numpy as jnp
import numpy as np

from .ground_state import ground_state_map


def _as_real_images(X, images):
    """Images as a JAX array of the real dtype that matches the operators (float32 for complex64)."""
    return jnp.asarray(images, dtype=jnp.finfo(X.dtype).dtype)


def retrieve(X, images, num_steps, step_size):
    """Images (B, D) after num_steps retrieval steps of size step_size; returns a NumPy array (B, D)."""
    def step(x, _):
        return x - step_size * (x - ground_state_map(X, x)), None

    final, _ = jax.lax.scan(step, _as_real_images(X, images), None, length=num_steps)
    return np.asarray(final)


def retrieve_with_distances(X, images, references, num_steps, step_size):
    """Retrieval from images (B, D) that records the relative distance |x_n - r| / |r| to reference images r (B, D).

    Returns the final images (B, D) and the distances (num_steps + 1, B), from n = 0 to n = num_steps.
    """
    references = jnp.asarray(references)
    norms = jnp.linalg.norm(references, axis=1)

    def distance(x):
        return jnp.linalg.norm(x - references, axis=1) / norms

    def step(x, _):
        x = x - step_size * (x - ground_state_map(X, x))
        return x, distance(x)

    start = _as_real_images(X, images)
    final, distances = jax.lax.scan(step, start, None, length=num_steps)
    return np.asarray(final), np.concatenate([np.asarray(distance(start))[None], np.asarray(distances)])
