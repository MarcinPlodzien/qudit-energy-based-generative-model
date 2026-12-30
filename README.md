# Energy-based quantum diffusion model and associative memory with a single qudit

Code and results of the paper by M. Płodzień (2026).

Each pixel and each class is represented by a trained Hermitian operator which acts on a single qudit with `d` levels. An image, a label and a noise strength define a Hamiltonian, and the pixel operators measured in its ground state (or in its Gibbs state) give the denoised image, which lies one step downhill in the energy of the qudit. The same trained operators complete partial images, as in an associative memory, and generate new images from noise, as in a diffusion model.

## Contents

| Path | Content |
|---|---|
| `notebook/00_analytics_and_numerics.ipynb` | derivations of the paper, verified with SymPy and numerically, and a small qudit trained from expectation values |
| `scripts/` | training, generation, recall and tests |
| `figure_scripts/`, `figures/` | figures of the paper |
| `results/` | values of the single trainings and tests (JSON) |
| `NUMERICAL_DETAILS.md` | parameters, values and checks |
| `vendor/` | copy of [Quimera.jax](https://github.com/MarcinPlodzien/Quimera.jax), with which the qudit is simulated |

## Installation and data

The code was tested with Python 3.13 on a CPU. All commands are started from the main folder.

```bash
pip install -r requirements.txt
python scripts/download_data.py
```

The second command writes `data/mnist.npz` and `data/fashion_mnist.npz`, each with the arrays `x_train`, `y_train`, `x_test` and `y_test`. The notebook does not need the data and runs in about one minute.

The trained operators are not included in the repository. They are written to `models/` by the training, and they are needed for the tests and for the figures which show images. Each script explains its options with `--help`.

## Training

```bash
python scripts/train_qudit.py --name mnist --d 8 --seed 0                                    # ground state
python scripts/train_qudit.py --name mnist --d 8 --seed 0 --state gibbs                      # Gibbs state, trained temperature
python scripts/train_qudit.py --name fashion --d 8 --seed 0 --state gibbs --beta0 0.03       # start from a high temperature
python scripts/train_qudit.py --name mnist --d 8 --seed 0 --state gibbs --beta 0.1           # fixed temperature T = 1/beta
python scripts/train_classical_memory.py --name mnist --d 64 --state gibbs --lr 0.01 --steps 20000 --seed 0
python scripts/train_from_tomography.py --measurements 1000 --shift 0.4 --out results/tomography    # gradients from sampled measurements
```

A training of the qudit with `d = 8` and 6000 steps, including the generation, took between 10 and 40 minutes. A short test is obtained with `--d 3 --steps 40 --per-class 10`.

## From the paper to the code

| Paper | Script | Results |
|---|---|---|
| Hamiltonian, ground state, Gibbs state, measured image | `scripts/qudit.py` | |
| Training and generation | `scripts/train_qudit.py` | `results/training/` |
| Gradients from a tomography of the qudit | `scripts/train_from_tomography.py` | `results/tomography/` |
| Generation with a finite number of measurements | `scripts/finite_measurements.py` | `results/finite_measurements/` |
| Recall of incomplete images | `scripts/recall.py` | `results/recall/` |
| Limit on the number of classes, `g = 0` | `scripts/evaluate_generation.py` | `results/without_label_amplification/` |
| Second classifier | `scripts/second_classifier.py` | `results/second_classifier/` |
| Two copies of a trajectory | `scripts/two_copies.py` | `results/two_copies/` |
| Response of the measured image | `scripts/susceptibility.py` | `results/susceptibility/` |
| Distances between generated images and test images | `scripts/distances_to_test_images.py` | `results/distances_to_test_images/` |
| Modern Hopfield networks | `scripts/train_classical_memory.py`, `scripts/constructed_memory.py` | `results/classical_memory/` |
| Comparison with a direct diagonalisation | `scripts/check_with_quimera.py` | `results/checks/` |

In the result files `R` is the right-class share, `V` the variety and `g` the label amplification, as in the paper. In `results/recall/` the ending `lower` means that the lower half of the image is hidden.

## Figures

Figures 5 to 8 are drawn from the stored results,

```bash
python figure_scripts/fig_levels.py
python figure_scripts/fig_temperature.py
python figure_scripts/fig_tomography.py
python figure_scripts/fig_memory.py
```

whereas the figures with images need trained qudits with `d = 8` and `--seed 0`,

```bash
# Figs. 1 and 2, ground state, MNIST
python figure_scripts/fig_scheme.py models/mnist_d8_ground_seed0.npz
python figure_scripts/fig_generation.py models/mnist_d8_ground_seed0.npz

# Fig. 3, for both data sets (mnist, fashion) and both states (ground, gibbs)
python scripts/second_classifier.py train mnist
python scripts/recall.py mnist models/mnist_d8_gibbs_seed0.npz --state gibbs --out results/recall/mnist_gibbs_seed0_lower
python figure_scripts/fig_recall.py

# Fig. 4, for both data sets and both states
python figure_scripts/fig_gallery.py
```

## License

MIT. The copy of Quimera.jax retains its own [license](vendor/Quimera.LICENSE).
