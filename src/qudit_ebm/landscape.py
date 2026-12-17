"""Energy landscape of a qudit model with D = 2 pixels (paper, Fig. 2).

Two sets of operators on a qudit of dimension d:
- commuting:  X_a = sum_k q_k,a |k><k|, with d prototypes q_k = R (cos 2 pi k/d, sin 2 pi k/d) on a circle of radius R;
- spin:       X_1 = R F_x / F, X_2 = R F_y / F, with the spin operators of spin F = (d - 1)/2.

The spin operators are built with Quimera.jax (https://github.com/MarcinPlodzien/Quimera.jax): the qudit is declared
as a site of a Quimera register, and its F_x and F_y factors come from quimerajax.hybrid_register (precision and
device are set on import of qudit_ebm).

On every grid point x the module returns the ground-state energy E0(x), the retrieval flow xbar(x) - x (the negative
energy gradient) and the thermal weight Z_beta(x) = Tr exp(-beta H(x)), from the full spectrum of
H(x) = 1/2 sum_a (X_a - x_a)^2 computed with SciPy.
"""
import numpy as np
from quimerajax import hybrid_register, registers
from scipy.linalg import eigh

DIMENSION, RADIUS, BETA = 6, 2.0, 3.0


def commuting_operators(d=DIMENSION, radius=RADIUS):
    """Diagonal operators X_1, X_2 whose joint eigenvalues are d prototypes on a circle; shape (2, d, d)."""
    angles = 2 * np.pi * np.arange(d) / d
    return np.array([np.diag(radius * np.cos(angles)), np.diag(radius * np.sin(angles))]).astype(complex)


def spin_operators(d=DIMENSION, radius=RADIUS):
    """Operators X_1 = R F_x / F and X_2 = R F_y / F of spin F = (d - 1)/2, from Quimera.jax; shape (2, d, d).

    Basis |m = +F>, ..., |m = -F>, the convention of quimerajax.
    """
    register = registers.make_register([registers.qudit(d, "qudit")])
    spin = (d - 1) / 2
    return np.array([radius / spin * np.asarray(hybrid_register.get_local_factor_matrix(register, "qudit", label))
                     for label in ("Fx", "Fy")])


def prototypes(d=DIMENSION, radius=RADIUS):
    """The d prototype images of the commuting operators, shape (d, 2)."""
    angles = 2 * np.pi * np.arange(d) / d
    return radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)


def landscape(X, points, beta=BETA):
    """E0(x), the flow xbar(x) - x and Tr exp(-beta H(x)) for operators X (2, d, d) at points (n, 2).

    Returns arrays of shape (n,), (n, 2) and (n,).
    """
    identity = np.eye(X.shape[-1])
    energies, flows, weights = [], [], []
    for x in points:
        H = 0.5 * sum((Xa - xa * identity) @ (Xa - xa * identity) for Xa, xa in zip(X, x))
        spectrum, vectors = eigh(H)
        ground = vectors[:, 0]
        energies.append(spectrum[0])
        flows.append([np.vdot(ground, Xa @ ground).real - xa for Xa, xa in zip(X, x)])
        weights.append(np.exp(-beta * (spectrum - spectrum[0])).sum() * np.exp(-beta * spectrum[0]))
    return np.array(energies), np.array(flows), np.array(weights)
