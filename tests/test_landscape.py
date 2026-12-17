"""Tests of qudit_ebm.landscape: the spin operators from Quimera.jax and the two-pixel landscape of Fig. 2."""
import numpy as np

from qudit_ebm import landscape


def test_spin_operators_from_quimera():
    """X_a = R F_a / F with [F_x, F_y] = i F_z and F_x^2 + F_y^2 + F_z^2 = F (F + 1)."""
    d, R = 6, 2.0
    F = (d - 1) / 2
    Fx, Fy = landscape.spin_operators(d, R) * F / R
    Fz = (Fx @ Fy - Fy @ Fx) / 1j
    np.testing.assert_allclose(np.diag(Fz).real, F - np.arange(d), atol=1e-13)
    np.testing.assert_allclose(Fx @ Fx + Fy @ Fy + Fz @ Fz, F * (F + 1) * np.eye(d), atol=1e-12)


def test_landscape_energy_and_flow():
    """Commuting operators: E0 = 1/2 min_k |x - q_k|^2 and the flow points to the nearest prototype. Spin operators:
    the energy and the flow follow the ground-state identities of ground_state.py."""
    points = np.array([[0.3, -0.2], [2.1, 0.4], [-1.0, 1.5]])
    energy, flow, weight = landscape.landscape(landscape.commuting_operators(), points)
    q = landscape.prototypes()
    distances = ((points[:, None] - q[None]) ** 2).sum(-1)
    np.testing.assert_allclose(energy, 0.5 * distances.min(1), atol=1e-12)
    np.testing.assert_allclose(flow, q[distances.argmin(1)] - points, atol=1e-12)
    np.testing.assert_allclose(weight, np.exp(-landscape.BETA * 0.5 * distances).sum(1), rtol=1e-12)

    energy, flow, _ = landscape.landscape(landscape.spin_operators(), points)
    assert np.all(energy > 0.5 * (flow**2).sum(1) - 1e-12)       # E0 = |xbar - x|^2 / 2 + sigma^2 / 2
