"""Storage capacity of the qudit for random binary patterns.

Protocol (paper, Sec. "Storage capacity" and Appendix "Numerical methods")
-------------------------------------------------------------------------
For a qudit dimension d and a load K, the pixel operators are trained on K random patterns xi_k in {-1, 1}^D. Retrieval
starts from COPIES corrupted copies of every pattern, each entry reversed with probability FLIP_PROBABILITY, and a
retrieval from a copy of xi_k that ends at x succeeds when the normalised overlap

    m_k(x) = xi_k . x / (|xi_k| |x|)

is at least OVERLAP_THRESHOLD and the largest among all stored patterns. The storage error is
(sum_k |xbar(xi_k) - xi_k|^2 / sum_k |xi_k|^2)^(1/2). The capacity K_c is the first load at which the success, averaged
over seeds and copies, falls below one half, interpolated linearly in ln K between the two neighbouring loads.

The K <= d^2 generic patterns that a qudit can carry bound the capacity; the commuting model stores d patterns.
"""
from dataclasses import dataclass

import numpy as np

PATTERN_COUNTS = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256)
DIMENSIONS = (2, 3, 4, 6, 8, 10)
SEEDS = (0, 1, 2)
PATTERN_LENGTH = 300
MAX_LOAD_RATIO = 2.0                  # largest K / d^2
FLIP_PROBABILITY = 0.1
COPIES = 10
OVERLAP_THRESHOLD = 0.9
RETRIEVAL_STEPS = 30
STEP_SIZES = (1.0, 0.5)               # the paper reports eta = 1/2, the second column of `success`


@dataclass(frozen=True)
class PatternCell:
    """One (d, K) cell of the scan: patterns (K, D), corrupted copies (K * COPIES, D) and their target patterns."""
    d: int
    K: int
    patterns: np.ndarray
    corrupted: np.ndarray
    targets: np.ndarray


def pattern_cells(seed, dims=DIMENSIONS, length=PATTERN_LENGTH, max_ratio=MAX_LOAD_RATIO, flip=FLIP_PROBABILITY,
                  copies=COPIES):
    """The cells of the scan for one seed, in the order d, then K, all drawn from one NumPy generator.

    For every cell the generator draws the K patterns and then the reversed entries of their copies, so a given seed
    and list of dimensions fix every cell.
    """
    rng = np.random.default_rng(seed)
    for d in dims:
        for K in [k for k in PATTERN_COUNTS if k <= max_ratio * d * d]:
            patterns = rng.choice([-1.0, 1.0], size=(K, length)).astype(np.float32)
            targets = np.repeat(np.arange(K), copies)
            flips = rng.random((len(targets), length)) < flip
            corrupted = np.where(flips, -patterns[targets], patterns[targets]).astype(np.float32)
            yield PatternCell(d, K, patterns, corrupted, targets)


def overlaps(states, patterns):
    """Normalised overlaps m = x . xi / (|x| |xi|) of states (n, D) with patterns (K, D); returns (n, K)."""
    a = states / np.linalg.norm(states, axis=1, keepdims=True)
    b = patterns / np.linalg.norm(patterns, axis=1, keepdims=True)
    return a @ b.T


def retrieved(final, patterns, targets, threshold=OVERLAP_THRESHOLD):
    """Whether each final state (n, D) is retrieved as its target pattern (n,): a boolean array (n,)."""
    m = overlaps(final, patterns)
    return (m[np.arange(len(targets)), targets] >= threshold) & (m.argmax(1) == targets)


def storage_error(stored, patterns):
    """Storage error (sum_k |xbar(xi_k) - xi_k|^2 / sum_k |xi_k|^2)^(1/2)."""
    return float(np.linalg.norm(stored - patterns) / np.linalg.norm(patterns))


def seed_averaged(run, d, step_index=1):
    """Loads K and the seed-averaged storage error and retrieval success at dimension d of a stored scan."""
    mask = run["d"] == d
    counts = np.unique(run["K"][mask])
    error = np.array([np.nanmean(run["storage_error"][mask & (run["K"] == k)]) for k in counts])
    success = np.array([np.nanmean(run["success"][mask & (run["K"] == k), step_index]) for k in counts])
    return counts, error, success


def capacity_crossing(counts, success, level=0.5):
    """First load at which the success falls below `level`, interpolated linearly in ln K; NaN if there is none."""
    below = np.nonzero(success < level)[0]
    if len(below) == 0 or below[0] == 0:
        return np.nan
    i = below[0]
    t = (success[i - 1] - level) / (success[i - 1] - success[i])
    return float(np.exp(np.log(counts[i - 1]) + t * (np.log(counts[i]) - np.log(counts[i - 1]))))
