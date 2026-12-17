"""Storage and retrieval of random binary patterns versus qudit dimension and load (input of Fig. 6).

For every seed, qudit dimension d and load K <= 2 d^2 the pixel operators are trained on K random patterns of length
D = 300 (qudit_ebm.training.CAPACITY_SETTINGS: 2000 full-batch Adam updates, learning rate 1e-2, gradients clipped to
norm 10, broadened ground-state derivative), and 30 retrieval steps at eta = 1 and eta = 1/2 start from ten corrupted
copies of every pattern (qudit_ebm.capacity).

Output: results/capacity_D300_w<w>.npz with one row per (seed, d, K): the storage error, the retrieval success at
each step size (columns of `success`) and the mean overlap reached from the clean patterns.

Run (several hours for all cells):
    nice -n 10 python scripts/run_capacity.py --w 0 1
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from qudit_ebm import capacity  # noqa: E402
from qudit_ebm.ground_state import ground_state_map_in_chunks  # noqa: E402
from qudit_ebm.retrieval import retrieve  # noqa: E402
from qudit_ebm.training import CAPACITY_SETTINGS, train_operators  # noqa: E402
from repository_paths import RESULTS, capacity_file  # noqa: E402


def run_cell(cell, w, seed):
    """Train on the patterns of one cell and return (storage error, success per step size, clean overlap)."""
    X, _, _ = train_operators(cell.patterns, cell.d, w, batch_size=cell.K, seed=seed, log_every=None,
                              **CAPACITY_SETTINGS)
    _, stored, _ = ground_state_map_in_chunks(X, cell.patterns)
    success = [float(capacity.retrieved(retrieve(X, cell.corrupted, capacity.RETRIEVAL_STEPS, eta),
                                        cell.patterns, cell.targets).mean()) for eta in capacity.STEP_SIZES]
    clean = retrieve(X, cell.patterns, capacity.RETRIEVAL_STEPS, capacity.STEP_SIZES[0])
    clean_overlap = float(np.mean(np.diag(capacity.overlaps(clean, cell.patterns))))
    return capacity.storage_error(stored, cell.patterns), success, clean_overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--w", type=float, nargs="+", default=[0.0, 1.0], help="weights of the pixel fluctuation")
    parser.add_argument("--d", type=int, nargs="+", default=list(capacity.DIMENSIONS), help="qudit dimensions")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(capacity.SEEDS))
    parser.add_argument("--output-dir", default=RESULTS)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    num_step_sizes = len(capacity.STEP_SIZES)
    for w in args.w:
        rows = []
        for seed in args.seeds:
            for cell in capacity.pattern_cells(seed, args.d):
                start = time.time()
                try:
                    error, success, clean_overlap = run_cell(cell, w, seed)
                except FloatingPointError as failure:
                    print(f"w={w:g} seed={seed} d={cell.d} K={cell.K:3d} failed: {failure}", flush=True)
                    rows.append((seed, cell.d, cell.K, np.nan, *[np.nan] * num_step_sizes, np.nan))
                    continue
                rows.append((seed, cell.d, cell.K, error, *success, clean_overlap))
                print(f"w={w:g} seed={seed} d={cell.d} K={cell.K:3d} storage error {error:.3f} success "
                      + " ".join(f"eta={eta:g}:{s:.2f}" for eta, s in zip(capacity.STEP_SIZES, success))
                      + f" ({time.time() - start:.0f} s)", flush=True)
        rows = np.array(rows)
        np.savez_compressed(
            capacity_file(w, args.output_dir), seed=rows[:, 0].astype(int), d=rows[:, 1].astype(int),
            K=rows[:, 2].astype(int), storage_error=rows[:, 3], success=rows[:, 4:4 + num_step_sizes],
            step_sizes=np.array(capacity.STEP_SIZES), clean_overlap=rows[:, -1], flip=capacity.FLIP_PROBABILITY,
            overlap=capacity.OVERLAP_THRESHOLD, retrieval_steps=capacity.RETRIEVAL_STEPS,
            steps=CAPACITY_SETTINGS["steps"], max_grad_norm=CAPACITY_SETTINGS["max_grad_norm"],
            broadening=CAPACITY_SETTINGS["broadening"])


if __name__ == "__main__":
    main()
