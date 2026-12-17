"""Tests of qudit_ebm.ground_state: the energy identity, the Hellmann-Feynman force and the response matrix chi
against finite differences, and the broadened ground-state derivative."""
import jax
import jax.numpy as jnp
import numpy as np

from qudit_ebm import ground_state
from qudit_ebm.training import qcml_loss


def full_hamiltonian(X, x):
    """H(x) = 1/2 sum_a (X_a - x_a)^2, written out directly."""
    identity = np.eye(X.shape[-1])
    return 0.5 * sum((Xa - xa * identity) @ (Xa - xa * identity) for Xa, xa in zip(X, x))


def test_ground_energy_is_lowest_eigenvalue(random_operators):
    X, x = random_operators
    E0 = float(ground_state.ground_energy(jnp.asarray(X), jnp.asarray(x[None]))[0])
    assert abs(E0 - np.linalg.eigvalsh(full_hamiltonian(X, x))[0]) < 1e-12


def test_energy_identity(random_operators):
    """<psi|H(x)|psi> = 1/2 |xbar(psi) - x|^2 + 1/2 sigma^2(psi) for arbitrary states psi."""
    X, x = random_operators
    rng = np.random.default_rng(1)
    psi = rng.normal(size=(4, X.shape[-1])) + 1j * rng.normal(size=(4, X.shape[-1]))
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)
    images = np.repeat(x[None], 4, axis=0)
    X, psi, images = jnp.asarray(X), jnp.asarray(psi), jnp.asarray(images)
    left = ground_state.state_energy(X, images, psi)
    xbar = ground_state.readout(X, psi)
    right = 0.5 * ((xbar - images) ** 2).sum(1) + 0.5 * ground_state.fluctuation(X, psi)
    np.testing.assert_allclose(left, right, atol=1e-12)


def test_hellmann_feynman_force(random_operators):
    """grad_x E0(x) = x - xbar(x), checked by central finite differences."""
    X, x = random_operators
    X = jnp.asarray(X)
    h = 1e-6
    shifts = h * np.eye(len(x))
    numeric = (np.asarray(ground_state.ground_energy(X, jnp.asarray(x + shifts)))
               - np.asarray(ground_state.ground_energy(X, jnp.asarray(x - shifts)))) / (2 * h)
    force = x - np.asarray(ground_state.ground_state_map(X, jnp.asarray(x[None])))[0]
    np.testing.assert_allclose(numeric, force, atol=1e-8)


def test_response_matrix_against_finite_differences(random_operators):
    """chi_ab = d xbar_a / d x_b, symmetric, positive semidefinite, rank <= 2d - 2, and its nonzero spectrum."""
    X, x = random_operators
    X = jnp.asarray(X)
    d = X.shape[-1]
    h = 1e-6
    shifts = h * np.eye(len(x))
    numeric = ((np.asarray(ground_state.ground_state_map(X, jnp.asarray(x + shifts)))
                - np.asarray(ground_state.ground_state_map(X, jnp.asarray(x - shifts)))) / (2 * h)).T
    chi = np.asarray(ground_state.response_matrix(X, jnp.asarray(x)))
    np.testing.assert_allclose(chi, numeric, atol=1e-7)
    np.testing.assert_allclose(chi, chi.T, atol=1e-13)
    spectrum = np.linalg.eigvalsh(chi)
    assert spectrum.min() > -1e-12 and np.sum(spectrum > 1e-10) <= 2 * d - 2
    small = np.asarray(ground_state.response_eigenvalues(X, jnp.asarray(x)))
    np.testing.assert_allclose(np.sort(spectrum)[-len(small):], small, atol=1e-12)
    largest = ground_state.largest_response_eigenvalues(X, jnp.asarray(x[None]))
    np.testing.assert_allclose(largest, spectrum.max(), atol=1e-12)


def test_broadened_derivative_matches_exact_gradient_for_large_gaps():
    """With a broadening far below the gaps, the gradient of the QCML loss equals the gradient through eigh."""
    rng = np.random.default_rng(3)
    params = (jnp.asarray(rng.normal(size=(6, 4, 4))), jnp.asarray(rng.normal(size=(6, 4, 4))))
    images = jnp.asarray(rng.normal(size=(3, 6)))
    for w in (0.0, 1.0):
        exact = jax.grad(qcml_loss)(params, images, w, None)
        broadened = jax.grad(qcml_loss)(params, images, w, 1e-9)
        for e, b in zip(exact, broadened):
            np.testing.assert_allclose(b, e, atol=1e-9)


def test_quimera_hamiltonian_equals_the_displacement_formula():
    """The Quimera matrix of hamiltonian_terms is 1/2 sum_a (X_a - x_a)^2 minus the constant 1/2 |x|^2."""
    import numpy as np
    from qudit_ebm import ground_state
    rng = np.random.default_rng(3)
    d, D = 5, 7
    A = rng.normal(size=(D, d, d)) + 1j * rng.normal(size=(D, d, d))
    X = ground_state.jnp.asarray((A + A.conj().transpose(0, 2, 1)) / 2)
    x = rng.normal(size=D)
    direct = 0.5 * sum((np.asarray(X[a]) - x[a] * np.eye(d)) @ (np.asarray(X[a]) - x[a] * np.eye(d)) for a in range(D))
    quimera = np.asarray(ground_state.hamiltonian_matrix(X, ground_state.jnp.asarray(x)))
    assert np.allclose(quimera + 0.5 * (x ** 2).sum() * np.eye(d), direct, atol=1e-12)


def test_thermal_map_tends_to_the_ground_state_map_and_to_the_trace():
    import numpy as np
    from qudit_ebm import ground_state
    rng = np.random.default_rng(4)
    d, D = 4, 6
    A = rng.normal(size=(D, d, d)) + 1j * rng.normal(size=(D, d, d))
    X = ground_state.jnp.asarray((A + A.conj().transpose(0, 2, 1)) / 2)
    images = ground_state.jnp.asarray(rng.normal(size=(3, D)))
    cold = ground_state.thermal_map(X, images, ground_state.jnp.inf)
    assert np.allclose(cold, ground_state.ground_state_map(X, images), atol=1e-10)
    hot = ground_state.thermal_map(X, images, 0.0)
    assert np.allclose(hot, np.trace(np.asarray(X), axis1=1, axis2=2).real[None] / d, atol=1e-12)
