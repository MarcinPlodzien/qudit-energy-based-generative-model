"""Training of the pixel operators with the QCML loss.

The loss of quantum cognition machine learning (Abanov et al., "Quantum Geometry of Data", PRX Intelligence 1,
023023 (2026), doi:10.1103/ygc6-k78s) is the average over training images of

    L = |xbar(x) - x|^2 + w sigma^2(psi0(x)),

with the ground-state map xbar and the pixel fluctuation sigma^2 of ground_state.py. The images of the paper use
w = 0; the capacity runs compare w = 0 with w = 1.

The loss is minimised with Adam (Kingma and Ba, arXiv:1412.6980) as implemented in Optax
(https://github.com/google-deepmind/optax), on random mini-batches drawn without replacement, with a cosine decay of
the learning rate to FINAL_LEARNING_RATE_FRACTION of its initial value, and optionally with gradient clipping.
The settings of the paper are IMAGE_SETTINGS and CAPACITY_SETTINGS.
"""
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .ground_state import encode
from .operators import hermitian_from_real, init_real_parameters

FINAL_LEARNING_RATE_FRACTION = 0.05

IMAGE_SETTINGS = dict(steps=4000, batch_size=250, learning_rate=3e-3, seed=0)
"""Training of the image models (MNIST, Fashion-MNIST) at w = 0: eigh gradients, no clipping."""

CAPACITY_SETTINGS = dict(steps=2000, learning_rate=1e-2, max_grad_norm=10.0, broadening=1e-3)
"""Training on K random patterns: full batches (batch_size = K), clipped gradients, broadened derivative."""


def qcml_loss(params, images, w, broadening=None):
    """QCML loss averaged over a batch of images (B, D), for the real parameters params = (p, q)."""
    _, xbar, sigma2 = encode(hermitian_from_real(*params), images, broadening)
    return (((xbar - images) ** 2).sum(1) + w * sigma2).mean()


def train_operators(train_images, d, w, steps, batch_size, learning_rate, seed, log_every=100, max_grad_norm=None,
                    broadening=None):
    """Fit the pixel operators of a qudit of dimension d to training images (n, D).

    The initial scale is the pixel standard deviation of the training images, and `seed` sets both the initial
    operators (JAX key) and the mini-batches (NumPy generator). log_every=None records only the final loss and prints
    nothing. Raises FloatingPointError if the loss becomes non-finite.

    Returns the operators X (D, d, d), the loss history [(step, loss)] and the wall time in seconds.
    """
    params = init_real_parameters(jax.random.PRNGKey(seed), train_images.shape[1], d, train_images.std())
    optimizer = optax.adam(optax.cosine_decay_schedule(learning_rate, steps, alpha=FINAL_LEARNING_RATE_FRACTION))
    if max_grad_norm is not None:
        optimizer = optax.chain(optax.clip_by_global_norm(max_grad_norm), optimizer)
    opt_state = optimizer.init(params)

    @jax.jit
    def update(params, opt_state, images):
        loss, grads = jax.value_and_grad(qcml_loss)(params, images, w, broadening)
        updates, opt_state = optimizer.update(grads, opt_state)
        return optax.apply_updates(params, updates), opt_state, loss

    rng = np.random.default_rng(seed)
    history, start = [], time.time()
    for step in range(steps):
        batch = train_images[rng.choice(len(train_images), batch_size, replace=False)]
        params, opt_state, loss = update(params, opt_state, jnp.asarray(batch))
        loss = float(loss)
        if not np.isfinite(loss):
            raise FloatingPointError(f"the loss became {loss} at step {step}")
        logged = log_every is not None and step % log_every == 0
        if logged or step == steps - 1:
            history.append((step, loss))
            if log_every is not None:
                print(f"d={d} w={w:g} step {step:5d} loss {loss:.4f} ({time.time() - start:.0f} s)", flush=True)
    return hermitian_from_real(*params), np.array(history), time.time() - start


def relative_error(reconstructed, original):
    """Relative reconstruction error sum |xbar - x|^2 / sum |x|^2 over a set of centred images."""
    return float(((reconstructed - original) ** 2).sum() / (original**2).sum())
