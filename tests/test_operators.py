"""Tests of qudit_ebm.operators: Hermitian parametrisation, Gell-Mann matrices and the Bloch-vector readout."""
import jax.numpy as jnp
import numpy as np

from qudit_ebm import operators
from qudit_ebm.ground_state import encode


def test_parametrisation_is_hermitian():
    rng = np.random.default_rng(0)
    X = np.asarray(operators.hermitian_from_real(rng.normal(size=(3, 4, 4)), rng.normal(size=(3, 4, 4))))
    np.testing.assert_allclose(X, X.conj().swapaxes(1, 2), atol=0)


def test_gell_mann_matrices_are_traceless_and_orthonormal():
    for d in (2, 3, 5):
        L = operators.gell_mann_matrices(d)
        assert L.shape == (d * d - 1, d, d)
        np.testing.assert_allclose(np.trace(L, axis1=1, axis2=2), 0, atol=1e-14)
        np.testing.assert_allclose(np.einsum("mij,nji->mn", L, L), 2 * np.eye(d * d - 1), atol=1e-14)


def test_gell_mann_expansion_reconstructs_the_operators(random_operators):
    X, _ = random_operators
    offsets, C = operators.gell_mann_coefficients(X)
    d = X.shape[-1]
    rebuilt = offsets[:, None, None] * np.eye(d) + np.einsum("am,mij->aij", C, operators.gell_mann_matrices(d))
    np.testing.assert_allclose(rebuilt, X, atol=1e-13)


def test_bloch_vector_readout(random_operators):
    """xbar(psi) = c_0 + C n(psi), with |n|^2 = 2 (d - 1) / d for the pure ground states."""
    X, x = random_operators
    d = X.shape[-1]
    images = np.stack([x, -x, 2 * x])
    psi, xbar, _ = encode(jnp.asarray(X), jnp.asarray(images))
    n = operators.bloch_vector(np.asarray(psi))
    offsets, C = operators.gell_mann_coefficients(X)
    np.testing.assert_allclose(offsets + n @ C.T, np.asarray(xbar), atol=1e-12)
    np.testing.assert_allclose((n**2).sum(1), 2 * (d - 1) / d, atol=1e-12)
