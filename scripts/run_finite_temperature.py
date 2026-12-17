"""Generation at finite temperature (input of the finite-temperature section and its figure).

Two uses of the temperature 1/beta of the qudit, both started from the class-wise Gaussian samples z of
scripts/generate_conditional.py (same seed, same samples):

1. Thermal map. The generated image is the thermal expectation value of the pixel operators in the Gibbs state of
   H(z),
       xbar_beta(z)_a = Tr[rho_beta(z) X_a],     rho_beta(z) = exp(-beta H(z)) / Tr exp(-beta H(z)),
   which tends to the ground-state map xbar(z) for beta -> infinity (paper, Eq. (force_thermal)).

2. Langevin sampling of the Boltzmann distribution p_beta(x) = Tr exp(-beta H(x)) / Z_beta (paper,
   Eq. (qudit_boltzmann)). With the force -grad F_beta = xbar_beta(x) - x the discretised Langevin dynamics is
       x <- x + eta [xbar_beta(x) - x] + sqrt(2 eta / beta) xi,     xi ~ N(0, 1) on every pixel,
   whose stationary distribution approaches p_beta for small eta. Snapshots of the chains are scored as they are
   ("walk") and after one application of the zero-temperature ground-state map ("walk-jump").

The temperature scale of the qudit is set by its spectral gap E_1 - E_0 at the images, while p_beta gives every pixel
direction outside the span of the operators thermal fluctuations of variance 1/beta. Both are printed.

Output: results/finite_temperature_<dataset>.npz
Needs data/ and results/encoder_<dataset>_d<d>_w0.npz.
Run (CPU, about an hour for both dimensions):
    QUIMERAJAX_PRECISION=single nice -n 10 python scripts/run_finite_temperature.py --dataset mnist
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402
import time  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from qudit_ebm.datasets import load_images  # noqa: E402
from qudit_ebm.generation import class_gaussian_samples  # noqa: E402
from qudit_ebm.ground_state import ground_state_map_in_chunks, spectra, thermal_map  # noqa: E402
from qudit_ebm.operators import as_operators  # noqa: E402
from qudit_ebm.scores import conditional_accuracy, fit_classifier, precision_recall, variety_and_mmd  # noqa: E402
from repository_paths import DATA, RESULTS, encoder_file  # noqa: E402

SAMPLES_PER_CLASS = 200
THERMAL_BETAS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, np.inf)
LANGEVIN_BETAS = (30.0, 100.0, 300.0, 1000.0)
LANGEVIN_STEP = 0.2
SNAPSHOTS = (0, 1, 5, 20, 100, 500)
EXAMPLE_CLASS, EXAMPLES = 2, 10
SCORE_COLUMNS = ("precision", "recall", "variety", "delta_MMD", "conditional_accuracy")


jitted_thermal_map = jax.jit(thermal_map)


def in_chunks(fn, X, images, *args, chunk=500):
    return np.concatenate([np.asarray(fn(X, jnp.asarray(images[i:i + chunk]), *args))
                           for i in range(0, len(images), chunk)])


@jax.jit
def langevin_step(X, x, beta, key):
    drift = jitted_thermal_map(X, x, beta) - x
    return x + LANGEVIN_STEP * drift + jnp.sqrt(2 * LANGEVIN_STEP / beta) * jax.random.normal(key, x.shape, x.dtype)


def spectral_gaps(X, images):
    E = np.concatenate([np.asarray(spectra(X, jnp.asarray(images[i:i + 500])))
                        for i in range(0, len(images), 500)])
    return E[:, 1] - E[:, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="mnist")
    parser.add_argument("--d", type=int, nargs="+", default=[8, 32])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    data = load_images(args.dataset, DATA)
    rng = np.random.default_rng(args.seed)
    rng.choice(len(data.test), 500, replace=False)          # same draw as scripts/generate_conditional.py
    samples, requested = class_gaussian_samples(data.train, data.train_labels, len(data.classes), SAMPLES_PER_CLASS,
                                                rng)
    classifier = fit_classifier(data.uncentred_train, data.train_labels)
    shown = EXAMPLE_CLASS * SAMPLES_PER_CLASS + np.arange(EXAMPLES)

    def score(images):
        """Columns of SCORE_COLUMNS: precision, recall, variety V, delta_MMD, conditional accuracy."""
        p, r = precision_recall(data.test, images)
        v, m = variety_and_mmd(images, requested, data.train, data.train_labels, data.test, data.test_labels,
                               len(data.classes))
        return p, r, v, m, conditional_accuracy(classifier, images, data.mean, requested)

    out = dict(dataset=args.dataset, dims=np.array(args.d), thermal_betas=np.array(THERMAL_BETAS),
               langevin_betas=np.array(LANGEVIN_BETAS), langevin_step=LANGEVIN_STEP, snapshots=np.array(SNAPSHOTS),
               mean=data.mean, example_class=EXAMPLE_CLASS, gaussian_examples=samples[shown],
               score_columns=np.array(SCORE_COLUMNS))
    for d in args.d:
        X = as_operators(np.load(encoder_file(args.dataset, d))["X"])
        dtype = jnp.real(X[0, 0, 0]).dtype
        gaps = spectral_gaps(X, samples)
        out[f"d{d}_gap_quantiles"] = np.percentile(gaps, [10, 50, 90])
        print(f"d={d}: spectral gap at the Gaussian samples, 10/50/90 percentiles {out[f'd{d}_gap_quantiles']}",
              flush=True)

        thermal_scores, thermal_examples = [], []
        for beta in THERMAL_BETAS:
            t = time.time()
            images = in_chunks(thermal_map, X, samples, jnp.asarray(beta, dtype))
            thermal_scores.append(score(images)); thermal_examples.append(images[shown])
            print(f"  thermal map beta={beta:g}: P R V MMD acc = {np.round(thermal_scores[-1], 3)}  ({time.time() - t:.0f}s)",
                  flush=True)
        out[f"d{d}_thermal_scores"] = np.array(thermal_scores)
        out[f"d{d}_thermal_examples"] = np.array(thermal_examples)

        walk_scores = np.zeros((len(LANGEVIN_BETAS), len(SNAPSHOTS), len(SCORE_COLUMNS)))
        jump_scores = np.zeros_like(walk_scores)
        walk_examples = np.zeros((len(LANGEVIN_BETAS), len(SNAPSHOTS), EXAMPLES, samples.shape[1]), np.float32)
        jump_examples = np.zeros_like(walk_examples)
        for i, beta in enumerate(LANGEVIN_BETAS):
            t = time.time()
            key = jax.random.PRNGKey(args.seed + i)
            x = jnp.asarray(samples, dtype)
            b = jnp.asarray(beta, dtype)
            for step in range(SNAPSHOTS[-1] + 1):
                if step in SNAPSHOTS:
                    k = SNAPSHOTS.index(step)
                    walk = np.asarray(x)
                    jump = ground_state_map_in_chunks(X, walk)[1]
                    walk_scores[i, k], jump_scores[i, k] = score(walk), score(jump)
                    walk_examples[i, k], jump_examples[i, k] = walk[shown], jump[shown]
                    print(f"  Langevin beta={beta:g} step {step}: walk P R V MMD acc = {np.round(walk_scores[i, k], 3)}"
                          f"  jump = {np.round(jump_scores[i, k], 3)}  ({time.time() - t:.0f}s)", flush=True)
                if step < SNAPSHOTS[-1]:
                    key, sub = jax.random.split(key)
                    x = jnp.concatenate([langevin_step(X, x[j:j + 500], b, jax.random.fold_in(sub, j))
                                         for j in range(0, len(samples), 500)])
        out[f"d{d}_walk_scores"], out[f"d{d}_jump_scores"] = walk_scores, jump_scores
        out[f"d{d}_walk_examples"], out[f"d{d}_jump_examples"] = walk_examples, jump_examples
        np.savez_compressed(RESULTS / f"finite_temperature_{args.dataset}.npz", **out)
    print("saved", RESULTS / f"finite_temperature_{args.dataset}.npz")


if __name__ == "__main__":
    main()
