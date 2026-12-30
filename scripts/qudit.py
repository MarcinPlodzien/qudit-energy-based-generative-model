"""The qudit of the paper: Hamiltonian, ground state, Gibbs state and measured values.

The pixel operators X_i, the class operators Y_k and the noise operator S act on a single site of a Quimera.jax
register. They are collected in one stack Z = (X_1, ..., X_n, Y_1, ..., Y_K, S) with the values
z = (x_1, ..., x_n, y_1, ..., y_K, s), so that the Hamiltonian reads

    H(z) = 1/2 sum_a (Z_a - z_a)^2 .

The functions act on a batch of values z with the shape (N, A), and they can be differentiated with respect to
Z, z and beta. A copy of Quimera.jax (https://github.com/MarcinPlodzien/Quimera.jax) is included in vendor/.
"""
import os
import sys
from functools import lru_cache

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("QUIMERAJAX_PRECISION", "double")
os.environ.setdefault("QUIMERAJAX_DEVICE", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vendor"))

import jax
import jax.numpy as jnp
import numpy as np
from quimerajax import ground_states, hybrid_register, model_builders, registers, thermal_states

SITE = "qudit"


def operator_basis(d):
    """Normalised identity and the d^2 - 1 generalised Gell-Mann matrices, with Tr[B_a B_b] = 2 delta_ab."""
    basis = [np.eye(d, dtype=complex) * np.sqrt(2.0 / d)]
    for j in range(d):
        for k in range(j + 1, d):
            symmetric = np.zeros((d, d), complex)
            symmetric[j, k] = symmetric[k, j] = 1
            antisymmetric = np.zeros((d, d), complex)
            antisymmetric[j, k], antisymmetric[k, j] = -1j, 1j
            basis += [symmetric, antisymmetric]
    for l in range(1, d):
        diagonal = np.r_[np.ones(l), -l, np.zeros(d - l - 1)]
        basis.append(np.diag(diagonal).astype(complex) * np.sqrt(2.0 / (l * (l + 1))))
    return np.array(basis)


@lru_cache(maxsize=None)
def register(d):
    """Quimera register with one site of d levels."""
    return registers.make_register([registers.qudit(int(d), SITE)])


def terms(Z, z):
    """Quimera terms of H(z) for one set of values z."""
    return model_builders.get_stacked_displacement_terms(register(Z.shape[-1]), SITE, Z, z)


def hamiltonians(Z, z):
    """Matrices of H(z), shape (N, d, d)."""
    reg = register(Z.shape[-1])
    return jax.vmap(lambda v: hybrid_register.get_full_matrix(terms(Z, v), reg))(z)


def _energy(hamiltonian_terms, reg, beta):
    """Ground-state energy (beta = None) or free energy -ln Tr[exp(-beta H)] / beta."""
    if beta is None:
        return ground_states.find_ground_state_with_full_matrix(hamiltonian_terms, reg)["energy"]
    levels = ground_states.get_eigensystem_with_full_matrix(hamiltonian_terms, reg)["energies"]
    return -jax.scipy.special.logsumexp(-beta * levels) / beta


def energies(Z, z, beta=None):
    """Ground-state energies E(z), or free energies F(z) at the inverse temperature beta, shape (N,)."""
    reg = register(Z.shape[-1])
    return jax.vmap(lambda v: _energy(terms(Z, v), reg, beta))(z)


def class_energies(X, x, W, w, beta=None):
    """Energies (or free energies) for all pairs of an image x (N, n) and a row of w (K, B), shape (N, K).

    The rows of w are the values of the operators W, i.e., the candidate labels and the noise strength.
    """
    reg = register(X.shape[-1])

    def for_image(image):
        image_terms = terms(X, image)
        return jax.vmap(lambda v: _energy(image_terms + terms(W, v), reg, beta))(w)

    return jax.vmap(for_image)(x)


def expectation_values(Z, z, observables, beta=None):
    """Expectation values of the observables (B, d, d) in the ground state or in the Gibbs state, shape (N, B)."""
    reg = register(Z.shape[-1])

    def for_values(v):
        if beta is None:
            state = ground_states.find_ground_state_with_full_matrix(terms(Z, v), reg)["state"]
        else:
            state = thermal_states.prepare_thermal_state_with_full_matrix(terms(Z, v), reg, beta)["state"]
        is_density_matrix = beta is not None
        return ground_states.get_stacked_local_expectation_values(state, reg, SITE, observables, is_density_matrix).real

    return jax.vmap(for_values)(z)


@jax.jit
def _eigensystems(Z, z):
    reg = register(Z.shape[-1])

    def for_values(v):
        system = ground_states.get_eigensystem_with_full_matrix(terms(Z, v), reg)
        return system["energies"], system["states"].T

    return jax.vmap(for_values)(z)


def eigensystems(Z, z):
    """Energies (N, d) and eigenstates as columns (N, d, d), as NumPy arrays."""
    levels, states = _eigensystems(jnp.asarray(Z, complex), jnp.asarray(z, float))
    return np.asarray(levels), np.asarray(states)


_ground_state_values = jax.jit(lambda Z, z, O: expectation_values(Z, z, O))
_gibbs_state_values = jax.jit(lambda Z, z, O, beta: expectation_values(Z, z, O, beta))


class TrainedQudit:
    """Operators and inverse temperature of a stored training (file written by train_qudit.py)."""

    def __init__(self, file):
        stored = np.load(file)
        self.d = int(round(stored["X"].shape[1] ** 0.5))
        basis = operator_basis(self.d)
        self.X = np.tensordot(stored["X"], basis, 1)
        self.Y = np.tensordot(stored["Y"], basis, 1)
        self.S = np.tensordot(stored["S"][0], basis, 1)
        self.Z = np.concatenate([self.X, self.Y, self.S[None]])
        self.beta = float(np.exp(stored["log_beta"]))

    @staticmethod
    def values(x, y, s):
        """Values z = (x, y, s) for the images x, the class vectors y and one noise strength s."""
        return np.concatenate([x, y, np.full((len(x), 1), float(s))], 1)

    def measured_images(self, x, y, s, beta=None):
        """Images measured in the ground state (beta = None) or in the Gibbs state, shape (N, n)."""
        n_images = len(x)
        z = jnp.asarray(self.values(x, y, s))
        # The batch is filled up to a power of two, so that only a few sizes are compiled.
        padded_size = 1 << (n_images - 1).bit_length()
        z = z[jnp.minimum(jnp.arange(padded_size), n_images - 1)]
        Z, X = jnp.asarray(self.Z, complex), jnp.asarray(self.X, complex)
        if beta is None:
            images = _ground_state_values(Z, z, X)
        else:
            images = _gibbs_state_values(Z, z, X, float(beta))
        return np.asarray(images)[:n_images]
