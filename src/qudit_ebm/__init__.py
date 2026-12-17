"""qudit_ebm: an energy-based generative model whose hidden unit is a single qudit.

Every pixel a of an image x in R^D carries a learned Hermitian d x d matrix X_a. The image sets the Hamiltonian

    H(x) = 1/2 sum_a (X_a - x_a)^2,

and the expectation values xbar_a = <psi0(x)|X_a|psi0(x)> in its ground state form the ground-state map x -> xbar(x),
on which training, retrieval and conditional generation rest.

Modules
-------
operators       Hermitian parametrisation of the pixel operators, Gell-Mann expansion, Bloch vector
ground_state    Quimera register and Hamiltonian terms of the model, ground state, readout, energy, thermal map,
                fluctuation, broadened derivative, response matrix chi
training        QCML loss and its minimisation with Adam (Optax)
datasets        MNIST and Fashion-MNIST, scaled to [0, 1] and centred by the mean training image
generation      class-wise Gaussian samples passed once through the ground-state map
retrieval       iterated retrieval x <- (1 - eta) x + eta xbar(x)
scores          k-nearest-neighbour precision and recall, conditional accuracy
capacity        random binary patterns, retrieval success and the capacity K_c
landscape       two-pixel energy landscape with commuting and spin operators (spin operators from Quimera.jax)
figure_style    the matplotlib style of the paper figures

Precision and device
--------------------
Importing the package configures JAX and Quimera.jax in this one place: JAX runs on the CPU and in double precision
(complex128/float64) unless the environment variables JAX_PLATFORMS, QUIMERAJAX_PRECISION or QUIMERAJAX_DEVICE were
set before the import. The runs of the paper used single precision; QUIMERAJAX_PRECISION=single reproduces the
stored results to the last bit (README.md).
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("QUIMERAJAX_PRECISION", "double")
os.environ.setdefault("QUIMERAJAX_DEVICE", "cpu")

from quimerajax import configuration  # noqa: E402  (reads the two QUIMERAJAX variables on its first import)

if configuration.get_precision() is None:
    configuration.set_precision(os.environ["QUIMERAJAX_PRECISION"])
if configuration.get_device() is None:
    configuration.set_device(os.environ["QUIMERAJAX_DEVICE"])

__version__ = "1.0.0"
