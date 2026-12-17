"""Test configuration: CPU and double precision, chosen before qudit_ebm (and with it JAX and Quimera.jax) is imported,
so that the identities below can be checked against finite differences."""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["QUIMERAJAX_PRECISION"] = "double"
os.environ["QUIMERAJAX_DEVICE"] = "cpu"

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import qudit_ebm  # noqa: E402,F401


@pytest.fixture
def random_operators():
    """Random Hermitian pixel operators X (D = 10, d = 4) and a random image x, in double precision."""
    rng = np.random.default_rng(7)
    D, d = 10, 4
    A = rng.normal(size=(D, d, d)) + 1j * rng.normal(size=(D, d, d))
    return 0.5 * (A + A.conj().swapaxes(1, 2)), rng.normal(size=D)
