"""Pixel operators X_a: Hermitian d x d matrices, one per pixel, and their expansion in Gell-Mann matrices.

Parametrisation (paper, Appendix "Numerical methods"). Each operator is built from two real d x d matrices,

    X_a = (P_a + P_a^T) / 2 + i (Q_a - Q_a^T) / 2,

so the D operators carry D d^2 real parameters, and the initial entries of P_a and Q_a are independent Gaussians of
standard deviation s / sqrt(d), with s the pixel standard deviation of the training images.

Gell-Mann expansion (paper, Sec. "Hilbert space and pixel operators"). With the d^2 - 1 generalised Gell-Mann matrices
Lambda_mu, normalised as Tr Lambda_mu Lambda_nu = 2 delta_mu,nu,

    X_a = c_a0 1 + sum_mu C_a,mu Lambda_mu,      xbar(psi) = c_0 + C n(psi),      n_mu = <psi|Lambda_mu|psi>,

so a state enters the image only through its Bloch vector n, whose length is fixed to |n|^2 = 2 (d - 1) / d for pure
states.
"""
import jax
import jax.numpy as jnp
import numpy as np
from quimerajax import configuration


def as_operators(X):
    """Stored pixel operators (D, d, d) as a JAX array of the configured complex dtype (complex128 in double)."""
    return jnp.asarray(X, dtype=configuration.get_complex_dtype())


def hermitian_from_real(p, q):
    """Hermitian matrices (p + p^T)/2 + i (q - q^T)/2 from real arrays p, q of shape (D, d, d)."""
    return 0.5 * (p + p.swapaxes(-1, -2)) + 0.5j * (q - q.swapaxes(-1, -2))


def init_real_parameters(key, num_pixels, d, scale):
    """Initial real arrays (p, q) of shape (num_pixels, d, d) with Gaussian entries of standard deviation scale/sqrt(d).

    The Gaussian numbers are drawn in float32, as in the runs of the paper, and converted to the configured real dtype,
    so that a given key gives the same initial operators in single and in double precision.
    """
    key_p, key_q = jax.random.split(key)
    std = scale / np.sqrt(d)
    real_dtype = configuration.get_real_dtype()
    return tuple(std * jax.random.normal(k, (num_pixels, d, d), dtype=jnp.float32).astype(real_dtype)
                 for k in (key_p, key_q))


def gell_mann_matrices(d):
    """The d^2 - 1 generalised Gell-Mann matrices of dimension d, shape (d^2 - 1, d, d), complex128.

    Order: the symmetric matrices |j><k| + |k><j| and the antisymmetric matrices -i|j><k| + i|k><j| for every j < k,
    then the diagonal matrices sqrt(2 / (l (l + 1))) (sum_{j<l} |j><j| - l |l><l|) for l = 1, ..., d - 1.
    Kimura, Phys. Lett. A 314, 339 (2003), doi:10.1016/S0375-9601(03)00941-1;
    Bertlmann and Krammer, J. Phys. A 41, 235303 (2008), doi:10.1088/1751-8113/41/23/235303.
    """
    matrices = []
    for j in range(d):
        for k in range(j + 1, d):
            symmetric = np.zeros((d, d), complex)
            symmetric[j, k] = symmetric[k, j] = 1
            antisymmetric = np.zeros((d, d), complex)
            antisymmetric[j, k], antisymmetric[k, j] = -1j, 1j
            matrices += [symmetric, antisymmetric]
    for level in range(1, d):
        diagonal = np.zeros(d)
        diagonal[:level], diagonal[level] = 1, -level
        matrices.append(np.sqrt(2 / (level * (level + 1))) * np.diag(diagonal).astype(complex))
    return np.array(matrices)


def gell_mann_coefficients(X):
    """Offsets c_0 (D,) and coefficients C (D, d^2 - 1) of operators X (D, d, d) in the Gell-Mann expansion."""
    X = np.asarray(X)
    d = X.shape[-1]
    offsets = np.trace(X, axis1=1, axis2=2).real / d
    coefficients = 0.5 * np.einsum("aij,mji->am", X, gell_mann_matrices(d)).real
    return offsets, coefficients


def bloch_vector(psi):
    """Generalised Bloch vectors n_mu = <psi|Lambda_mu|psi> of normalised states psi (B, d); returns (B, d^2 - 1)."""
    psi = np.asarray(psi)
    return np.einsum("bi,mij,bj->bm", psi.conj(), gell_mann_matrices(psi.shape[-1]), psi).real
