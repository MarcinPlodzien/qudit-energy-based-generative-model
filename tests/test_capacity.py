"""Tests of qudit_ebm.capacity: the pattern cells, the success criterion and the capacity crossing, and the
capacities of the stored scans."""
from pathlib import Path

import numpy as np

from qudit_ebm import capacity

REPOSITORY = Path(__file__).resolve().parents[1]


def test_pattern_cells_are_reproducible():
    first = list(capacity.pattern_cells(0, dims=(2, 3)))
    again = list(capacity.pattern_cells(0, dims=(2, 3)))
    assert [(c.d, c.K) for c in first] == [(2, 1), (2, 2), (2, 3), (2, 4), (2, 6), (2, 8)] + \
        [(3, k) for k in (1, 2, 3, 4, 6, 8, 12, 16)]
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a.corrupted, b.corrupted)
    cell = first[3]
    assert cell.corrupted.shape == (cell.K * capacity.COPIES, capacity.PATTERN_LENGTH)
    flipped = np.mean(cell.corrupted != cell.patterns[cell.targets])
    assert abs(flipped - capacity.FLIP_PROBABILITY) < 0.03


def test_success_criterion():
    patterns = np.array([[1.0, 1, 1, 1], [1, -1, 1, -1]])
    final = np.array([[1.0, 1, 1, 0.9], [1, 1, 1, -1], [1, -1, 1, -1]])
    np.testing.assert_array_equal(capacity.retrieved(final, patterns, np.array([0, 1, 1])), [True, False, True])


def test_capacity_crossing():
    counts = np.array([1, 2, 4, 8])
    assert np.isclose(capacity.capacity_crossing(counts, np.array([1.0, 1.0, 0.75, 0.25])), np.sqrt(4 * 8))
    assert np.isnan(capacity.capacity_crossing(counts, np.ones(4)))


def test_stored_capacities_grow_with_dimension():
    """K_c of the stored scans: close to d^2 / 2 at w = 0 for d >= 4, and below 2d at w = 1."""
    for w in (0, 1):
        run = np.load(REPOSITORY / "results" / f"capacity_D300_w{w}.npz")
        dims = np.unique(run["d"])
        k_c = np.array([capacity.capacity_crossing(*capacity.seed_averaged(run, d)[::2]) for d in dims])
        if w == 0:
            assert np.all((k_c[dims >= 4] > 0.3 * dims[dims >= 4] ** 2) & (k_c[dims >= 4] < dims[dims >= 4] ** 2))
        else:
            assert np.all(k_c < 2 * dims)
