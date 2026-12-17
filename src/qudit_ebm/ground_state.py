"""Ground state of the image Hamiltonian, the ground-state map and its response.

Objects (paper, Sec. "Qudit energy-based model")
------------------------------------------------
X         array (D, d, d), the Hermitian pixel operators X_a
H(x)      1/2 sum_a (X_a - x_a)^2 = 1/2 |x|^2 1 - sum_a x_a X_a + 1/2 sum_a X_a^2
psi0(x)   ground state of H(x), with energy E0(x), the energy of the image
xbar      readout xbar_a(psi) = <psi|X_a|psi>; x -> xbar(psi0(x)) is the ground-state map
sigma^2   pixel fluctuation sum_a (<psi|X_a^2|psi> - xbar_a^2)
chi       response matrix chi_ab = d xbar_a / d x_b
          = 2 Re sum_{j>=1} <psi0|X_a|psi_j><psi_j|X_b|psi0> / (E_j - E0)

Identities checked in tests/test_ground_state.py: <psi|H(x)|psi> = 1/2 |xbar(psi) - x|^2 + 1/2 sigma^2(psi), the
Hellmann-Feynman force grad_x E0 = x - xbar(x), and chi against finite differences of the ground-state map.

The qudit and its Hamiltonian are Quimera.jax objects: the qudit is the single site of the register
qudit_register(d) = registers.make_register([registers.qudit(d, "qudit")]), H(x) is a list of Quimera terms with
matrix factors on that site (hamiltonian_terms), and hybrid_register.get_full_matrix turns the terms into the d x d
matrix that is diagonalised. The constant 1/2 |x|^2 is kept out of the terms that are diagonalised, because it changes
no state, and it is added to the energies only.

The ground state is computed by dense diagonalisation (jnp.linalg.eigh) of the Quimera matrix. Gradients pass through the
eigendecomposition by automatic differentiation, or, with a positive `broadening` epsilon, through first-order
perturbation theory with the energy denominators (E0 - E_k) / ((E0 - E_k)^2 + epsilon^2), which stays finite at
level crossings (paper, Eq. (app_broadening); used for the capacity runs).
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from quimerajax import hybrid_register, registers

SITE = "qudit"


def qudit_register(d):
    """The Quimera register of the model: one qudit of dimension d, the hidden unit."""
    return registers.make_register([registers.qudit(int(d), SITE)])


def hamiltonian_terms(X, x):
    """H(x) - 1/2 |x|^2 1 = 1/2 sum_a X_a^2 - sum_a x_a X_a for one image x (D,), as Quimera terms on the qudit.

    Two terms with matrix factors on the qudit site: the image-independent 1/2 S with S = sum_a X_a^2, and the field
    operator sum_a x_a X_a with coefficient -1. The constant 1/2 |x|^2 is added to energies only.
    """
    S = jnp.einsum("aij,ajk->ik", X, X)
    field = jnp.einsum("a,aij->ij", x.astype(X.dtype), X)
    return [(((SITE, 0.5 * S),), 1.0), (((SITE, field),), -1.0)]


def hamiltonian_matrix(X, x):
    """The d x d matrix of hamiltonian_terms(X, x) on qudit_register(d), built by Quimera."""
    return hybrid_register.get_full_matrix(hamiltonian_terms(X, x), qudit_register(X.shape[-1]))


def _shifted_hamiltonians(X, images):
    """Quimera matrices H(x) - 1/2 |x|^2 1 for a batch of images (B, D), shape (B, d, d), and S = sum_a X_a^2."""
    S = jnp.einsum("aij,ajk->ik", X, X)
    return jax.vmap(lambda x: hamiltonian_matrix(X, x))(images), S


@partial(jax.custom_jvp, nondiff_argnums=(1,))
def _broadened_ground_state(H, broadening):
    """Ground states of Hermitian matrices H (B, d, d) with the broadened first-order derivative (module header)."""
    return jnp.linalg.eigh(H)[1][..., 0]


@_broadened_ground_state.defjvp
def _broadened_ground_state_jvp(broadening, primals, tangents):
    (H,), (dH,) = primals, tangents
    energies, vectors = jnp.linalg.eigh(H)
    psi = vectors[..., 0]
    gaps = energies[..., :1] - energies                                     # E_0 - E_k
    weights = gaps / (gaps**2 + broadening**2)                              # zero for k = 0
    couplings = jnp.einsum("...ik,...ij,...j->...k", vectors.conj(), dH, psi)
    return psi, jnp.einsum("...ik,...k->...i", vectors, weights * couplings)


def readout(X, psi):
    """Images xbar_a = <psi|X_a|psi> carried by states psi (B, d); returns (B, D)."""
    return jnp.einsum("bi,aij,bj->ba", psi.conj(), X, psi).real


def encode(X, images, broadening=None):
    """Ground states of H(x) for a batch of images (B, D), their readouts and pixel fluctuations.

    broadening=None differentiates through jnp.linalg.eigh; a positive value uses the broadened derivative.
    Returns psi0 (B, d), xbar (B, D) and sigma^2 (B,).
    """
    H, S = _shifted_hamiltonians(X, images)
    psi = jnp.linalg.eigh(H)[1][:, :, 0] if broadening is None else _broadened_ground_state(H, broadening)
    xbar = readout(X, psi)
    second_moment = jnp.einsum("bi,ij,bj->b", psi.conj(), S, psi).real
    return psi, xbar, second_moment - (xbar**2).sum(1)


def ground_state_map(X, images):
    """The ground-state map xbar(x) for a batch of images (B, D); returns (B, D)."""
    return encode(X, images)[1]


def ground_state_map_in_chunks(X, images, chunk_size=500):
    """`encode` over a whole data set in chunks; returns NumPy arrays psi0, xbar and sigma^2."""
    parts = [encode(X, jnp.asarray(images[i:i + chunk_size])) for i in range(0, len(images), chunk_size)]
    return tuple(np.concatenate([np.asarray(part[k]) for part in parts]) for k in range(3))


def thermal_map(X, images, beta):
    """Thermal map xbar_beta(x)_a = Tr[rho_beta(x) X_a] for a batch of images (B, D); beta = inf gives xbar(x).

    rho_beta = V diag(w) V^dagger with the eigenvectors V of the Quimera matrix in the basis of the qudit and the
    Gibbs weights w_j = exp(-beta (E_j - E_0)) / sum_l exp(-beta (E_l - E_0)), so the trace is taken in the same
    basis as the pixel operators. Returns (B, D).
    """
    H, _ = _shifted_hamiltonians(X, images)
    energies, vectors = jnp.linalg.eigh(H)
    weights = jax.nn.softmax(-beta * (energies - energies[:, :1]), axis=1)
    weights = jnp.where(jnp.isinf(beta), jax.nn.one_hot(0, energies.shape[1], dtype=weights.dtype)[None], weights)
    rho = jnp.einsum("bij,bj,bkj->bik", vectors, weights.astype(vectors.dtype), vectors.conj())
    return jnp.real(jnp.einsum("bik,aki->ba", rho, X))


def spectra(X, images):
    """Eigenvalues of H(x) - 1/2 |x|^2 1 for a batch of images (B, D), ascending; returns (B, d)."""
    return jnp.linalg.eigvalsh(_shifted_hamiltonians(X, images)[0])


def ground_energy(X, images):
    """Energy of the images E0(x), the lowest eigenvalue of H(x), for a batch (B, D); returns (B,)."""
    H, _ = _shifted_hamiltonians(X, images)
    return jnp.linalg.eigvalsh(H)[:, 0] + 0.5 * (images**2).sum(1)


def state_energy(X, images, psi):
    """Joint energy E(x, psi) = <psi|H(x)|psi> of images (B, D) and states psi (B, d); returns (B,)."""
    H, _ = _shifted_hamiltonians(X, images)
    return jnp.einsum("bi,bij,bj->b", psi.conj(), H, psi).real + 0.5 * (images**2).sum(1)


def fluctuation(X, psi):
    """Pixel fluctuation sigma^2(psi) = sum_a (<X_a^2> - <X_a>^2) of states psi (B, d); returns (B,)."""
    S = jnp.einsum("aij,ajk->ik", X, X)
    return jnp.einsum("bi,ij,bj->b", psi.conj(), S, psi).real - (readout(X, psi) ** 2).sum(1)


def _excitation_amplitudes(X, x):
    """Matrix elements <psi_j|X_a|psi0> / sqrt(E_j - E0) for j >= 1 at one image x (D,); returns (d - 1, D)."""
    energies, vectors = jnp.linalg.eigh(_shifted_hamiltonians(X, x[None])[0][0])
    amplitudes = jnp.einsum("ij,aik,k->ja", vectors[:, 1:].conj(), X, vectors[:, 0])
    return amplitudes / jnp.sqrt(energies[1:] - energies[0])[:, None]


def response_matrix(X, x):
    """Response matrix chi_ab = d xbar_a / d x_b of the ground-state map at one image x (D,); returns (D, D).

    chi = 2 sum_j (Re v_j Re v_j^T + Im v_j Im v_j^T) with v_j,a = <psi_j|X_a|psi0> / sqrt(E_j - E0), so chi is real,
    symmetric, positive semidefinite and of rank at most 2d - 2. The Hessian of the energy is 1 - chi.
    """
    v = _excitation_amplitudes(X, x)
    return 2 * (v.real.T @ v.real + v.imag.T @ v.imag)


def response_eigenvalues(X, x):
    """The 2d - 2 eigenvalues of chi at one image x (D,) that can be nonzero, in ascending order.

    chi = 2 R^T R with R = [Re v; Im v] of shape (2d - 2, D), so its nonzero spectrum is that of the small matrix
    2 R R^T, which avoids forming the D x D matrix.
    """
    v = _excitation_amplitudes(X, x)
    R = jnp.concatenate([v.real, v.imag])
    return jnp.linalg.eigvalsh(2 * R @ R.T)


@jax.jit
def largest_response_eigenvalues(X, images):
    """Largest eigenvalue of chi at each image of a batch (B, D); returns (B,)."""
    return jax.vmap(lambda x: response_eigenvalues(X, x)[-1])(images)
