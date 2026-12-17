# qudit_ebm

Code and stored results of the paper *Energy-based generative modelling with a qudit* (M. Płodzień, 2026).

Each pixel `a` of an image `x` in R^D has a learned Hermitian d×d matrix `X_a` acting on one qudit. The image sets
the Hamiltonian `H(x) = ½ Σ_a (X_a − x_a)²`, and the expectation values `x̄_a = ⟨ψ0|X_a|ψ0⟩` in its ground state
define the ground-state map `x ↦ x̄(x)`. Training, retrieval and conditional generation all use this map:

- **training** minimises the QCML loss `Σ |x̄(x) − x|² + w σ²` (images at `w = 0`) with Adam from Optax;
- **retrieval** iterates `x ← (1 − η) x + η x̄(x)`, gradient descent on the ground-state energy;
- **conditional generation** draws `z ~ N(m_c, Σ_c + 10⁻⁴ I)` for class `c` and returns `x̄(z)`;
- **stability** of a stored image is read off the response matrix
  `χ_ab = ∂x̄_a/∂x_b = 2 Re Σ_j ⟨0|X_a|j⟩⟨j|X_b|0⟩ / (E_j − E_0)`.

The model is built on [Quimera.jax](https://github.com/MarcinPlodzien/Quimera.jax): the hidden unit is a qudit of a
Quimera register, the Hamiltonian of every image is a list of Quimera terms with matrix factors on that qudit, and
`hybrid_register.get_full_matrix` assembles the matrix that training, retrieval, generation and the finite-temperature
runs diagonalise (`qudit_ebm.ground_state`). The spin operators of the two-pixel landscape (Fig. 2) come from Quimera
as well, and Quimera sets the floating-point precision and the device of every run. The earlier version, which
assembled the same matrices with `jnp.einsum`, gives bit-identical results and is kept in `../archive/`.

## Installation

```bash
pip install "git+https://github.com/MarcinPlodzien/Quimera.jax.git"
pip install ".[test]"
```

Runtime dependencies are Quimera.jax, JAX, NumPy, SciPy, Optax, scikit-learn and matplotlib. The results were
produced with Python 3.13, JAX 0.11.0, Optax 0.2.6, scikit-learn 1.6.1 and NumPy 2.1.3. Everything runs on the CPU.

## Precision

Importing `qudit_ebm` configures JAX and Quimera.jax in one place: CPU and double precision, unless the environment
variables `QUIMERAJAX_PRECISION` (`double` or `single`), `QUIMERAJAX_DEVICE` or `JAX_PLATFORMS` are set. The
training, generation and capacity runs of the paper used single precision; prefix those scripts with
`QUIMERAJAX_PRECISION=single` to reproduce the stored files to the last bit. In double precision the generated images
differ from the stored ones by rounding and their scores are identical, and training starts from the same initial
operators.

## Data

MNIST and Fashion-MNIST are not part of the repository. Download them and write `data/mnist.npz` and
`data/fashion_mnist.npz` with

```bash
python scripts/prepare_datasets.py
```

Every data set contributes the first 20 000 training and 2 000 test images, divided by 255 and centred by the mean
training image.

## Layout

```
src/qudit_ebm/
    operators.py      Hermitian parametrisation, Gell-Mann expansion, Bloch vector
    ground_state.py   ground state, ground-state map, energy, fluctuation, broadened derivative, response matrix χ
    training.py       QCML loss, Adam training loop, settings of the paper
    datasets.py       loading and centring of MNIST and Fashion-MNIST
    generation.py     class-wise Gaussian samples and the ground-state map
    retrieval.py      iterated retrieval, with distances to reference images
    scores.py         participation ratio, variety, kernel distance (MMD), conditional accuracy
    capacity.py       random binary patterns, success criterion, capacity K_c
    landscape.py      two-pixel landscape with commuting and spin operators (Quimera.jax)
    figure_style.py   fonts, colours and widths of the paper figures
scripts/              one script per run and per figure; each header states what it produces and how to run it
tests/                pytest suite
results/              stored outputs from which all figures are redrawn
figures/              figures written by the plot scripts
data/                 downloaded data sets (not committed)
```

## Reproducing the paper

The stored results in `results/` redraw every figure in a few seconds:

| Figure | Script | Reads |
|---|---|---|
| Fig. 1 thumbnails | `scripts/plot_fig1_thumbnails.py` | `gaussian_samples_mnist.npz`, `conditional_mnist_d32.npz`, `encoder_mnist_d32_w0.npz` |
| Fig. 2 | `scripts/plot_fig2_landscape.py` | nothing (computed on the fly) |
| Fig. 3 | `scripts/plot_fig3_scores.py` | `encoder_*_w0.npz`, `variety_mmd_*.npz` |
| Figs. 4, 5 | `scripts/plot_fig45_galleries.py` | `gaussian_samples_*.npz`, `conditional_*.npz` |
| Fig. 6 | `scripts/plot_fig6_capacity.py` | `capacity_D300_w0.npz`, `capacity_D300_w1.npz` |
| Fig. 7 | `scripts/plot_fig7_finite_temperature.py` | `finite_temperature_mnist.npz`, `variety_mmd_mnist.npz` |

The runs that write `results/`:

| Output | Script | Cost on a 16-core CPU |
|---|---|---|
| `encoder_<dataset>_d<d>_w0.npz` | `scripts/train_encoder.py --dataset mnist` (and `fashion`) | 15 s at d = 2 to 18 min at d = 32 |
| `gaussian_samples_<dataset>.npz`, `conditional_<dataset>_d<d>.npz` | `scripts/generate_conditional.py --dataset mnist` | a few minutes |
| `variety_mmd_<dataset>.npz` | `scripts/score_variety_mmd.py --dataset mnist` (and `fashion`) | a few minutes |
| `finite_temperature_mnist.npz` | `scripts/run_finite_temperature.py` | about an hour |
| `capacity_D300_w{0,1}.npz` | `scripts/run_capacity.py --w 0 1` | several hours |

Use `nice -n 10` for the longer runs.

## Tests

```bash
python -m pytest -q
```

The tests check the energy identity, the Hellmann–Feynman force and the response matrix against finite differences,
the Bloch-vector readout, the broadened derivative, the readout of the stored d = 8 MNIST operators against the
original research code, the scores against their definition and, when `data/` is prepared, against the
stored scores, and a short end-to-end run at d = 2.

## Citation

See `CITATION.cff`. The QCML loss is that of Abanov et al., *Quantum Geometry of Data*, PRX Intelligence 1, 023023
(2026), [doi:10.1103/ygc6-k78s](https://doi.org/10.1103/ygc6-k78s).

## License

MIT, see `LICENSE`.
