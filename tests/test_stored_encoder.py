"""The ground-state map of the stored d = 8 MNIST operators reproduces the code that produced the paper.

tests/data/old_code_readout_mnist_d8.npz holds the readout of the first five stored test images computed in double
precision by the original research code; results/encoder_mnist_d8_w0.npz holds the single-precision reconstructions
written by that code during training."""
from pathlib import Path

import numpy as np

from qudit_ebm.ground_state import ground_state_map_in_chunks
from qudit_ebm.operators import as_operators

REPOSITORY = Path(__file__).resolve().parents[1]


def test_readout_matches_original_code():
    stored = np.load(REPOSITORY / "results" / "encoder_mnist_d8_w0.npz")
    reference = np.load(REPOSITORY / "tests" / "data" / "old_code_readout_mnist_d8.npz")
    images = stored["test_examples"][reference["test_indices"]].astype(float)
    _, xbar, sigma2 = ground_state_map_in_chunks(as_operators(stored["X"]), images)
    np.testing.assert_allclose(xbar, reference["readout"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(sigma2, reference["fluctuation"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(xbar, stored["recon_examples"][reference["test_indices"]], rtol=0, atol=1e-4)
