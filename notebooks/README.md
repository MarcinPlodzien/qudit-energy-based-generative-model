# Notebooks

These notebooks are the computational pipeline of the paper *Energy-based generative modelling with a qudit*
(M. Płodzień, 2026). They train the models, run every computation of the paper with the package `qudit_ebm`, whose
qudit, Hamiltonian and numerical configuration are built on [Quimera.jax](https://github.com/MarcinPlodzien/Quimera.jax),
and draw every figure. Each notebook explains the physics of its step in markdown before the code. The notebooks run
on Google Colab or locally, and only on the CPU.

## Order, results and cost

The notebooks are numbered in the order of their dependencies: each one needs only the result files of the notebooks
before it. Costs are those of the runs of the paper on a 16-core CPU; a Colab CPU runtime has two cores and needs
several times longer.

| Notebook | Content | Writes with `RECOMPUTE = True` | Needs | Cost of the full run |
|---|---|---|---|---|
| `00_model_and_setup.ipynb` | installation, the model, a worked example with the Quimera.jax objects | nothing | nothing | under a minute |
| `01_train_encoders.ipynb` | training of the pixel operators, `d = 2, 3, 4, 8, 16, 32`, MNIST and Fashion-MNIST | `encoder_<dataset>_d<d>_w0.npz` | data (downloaded) | about 40 min (15 s at `d = 2` to 18 min at `d = 32` per run) |
| `02_generate_images.ipynb` | conditional generation from Gaussian samples | `gaussian_samples_<dataset>.npz`, `conditional_<dataset>_d<d>.npz` | 01 | a few minutes per data set |
| `03_fig1_protocol.ipynb` | Fig. 1, image thumbnails of the schematic | nothing | 01, 02 | seconds |
| `04_fig2_landscape.ipynb` | Fig. 2, two-pixel energy landscape | nothing | nothing | about ten seconds |
| `05_fig3_scores.ipynb` | Fig. 3, reconstruction error and the scores of the generated images (variety, kernel-distance ratio, conditional accuracy) versus `d` | `variety_mmd_<dataset>.npz` | 01 | a few minutes per data set |
| `06_fig4_fig5_galleries.ipynb` | Figs. 4 and 5, generated images | nothing | 02 | seconds |
| `07_fig6_capacity.ipynb` | Fig. 6, storage capacity of random patterns | `capacity_D300_w0.npz`, `capacity_D300_w1.npz` | nothing | several hours |
| `08_fig7_finite_temperature.ipynb` | Fig. 7, thermal map and Langevin sampling | `finite_temperature_mnist.npz` | 01, 02 | about an hour |

The result files have the names and the format of the files written by the scripts of `scripts/`, so every plotting
cell reads stored and new results alike. Training, generation, the capacity runs and the finite-temperature runs use
single precision, as for the paper. The figures are drawn in double precision.

## Stored results or a new run

Each notebook has a flag `RECOMPUTE` in its settings cell. It is `False` unless the environment variable
`QUDIT_EBM_RECOMPUTE=1` is set, and a reader can also overwrite it in the cell.

- `RECOMPUTE = False` reads the stored results of the paper in `results/` and draws the figures in seconds.
- `RECOMPUTE = True` runs the computation of the notebook with the settings of the paper and writes its result files to
  `notebooks/output/results/`, from which the later notebooks then read. The environment variable
  `QUDIT_EBM_RESULTS` names another folder (relative to the repository root), for instance `results` to replace the
  stored results.

The other values of the settings cell (dimensions, seeds, number of updates) are those of the paper; smaller values
give a short run and reduced figures. MNIST and Fashion-MNIST are downloaded into `data/` when a computation needs them.

## Running the whole pipeline

```bash
bash notebooks/run_all_notebooks.sh                        # RECOMPUTE on, all notebooks in order
QUDIT_EBM_RECOMPUTE=0 bash notebooks/run_all_notebooks.sh  # redraw all figures from results/
bash notebooks/run_all_notebooks.sh 07_fig6_capacity.ipynb # selected notebooks only
```

The script executes the notebooks in place with `jupyter nbconvert --execute --inplace` under `nice -n 10`, without
an execution timeout, so the stored notebooks contain the computation and its outputs. The log of each notebook goes
to `notebooks/output/logs/`.

## Google Colab

A notebook opens on Colab at

```
https://colab.research.google.com/github/<owner>/<repository>/blob/main/notebooks/<file>
```

with `<owner>` = `MarcinPlodzien` and `<repository>` = `qudit-energy-based-generative-model`. Links and a badge:

| Notebook | Colab |
|---|---|
| `00_model_and_setup.ipynb` | https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/00_model_and_setup.ipynb |
| `01_train_encoders.ipynb` | https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/01_train_encoders.ipynb |
| `02_generate_images.ipynb` | https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/02_generate_images.ipynb |
| `03_fig1_protocol.ipynb` | https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/03_fig1_protocol.ipynb |
| `04_fig2_landscape.ipynb` | https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/04_fig2_landscape.ipynb |
| `05_fig3_scores.ipynb` | https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/05_fig3_scores.ipynb |
| `06_fig4_fig5_galleries.ipynb` | https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/06_fig4_fig5_galleries.ipynb |
| `07_fig6_capacity.ipynb` | https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/07_fig6_capacity.ipynb |
| `08_fig7_finite_temperature.ipynb` | https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/08_fig7_finite_temperature.ipynb |

```markdown
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MarcinPlodzien/qudit-energy-based-generative-model/blob/main/notebooks/00_model_and_setup.ipynb)
```

The setup cell of every notebook holds the address of the repository,
`REPO_URL = "https://github.com/MarcinPlodzien/qudit-energy-based-generative-model"`. On Colab that cell installs
Quimera.jax from PyPI (`quimerajax==0.1.0`) together with Optax, clones the repository, installs `qudit_ebm` from it
and changes into the repository folder. If the installation upgrades NumPy, SciPy or JAX after the session has already imported them, the
cell stops and asks for a restart of the session (Runtime > Restart session); the notebook then runs from the top.
Result files written on Colab stay in the session and are lost when it ends unless they are downloaded.

## Running locally

Install the package as described in the main `README.md` and start Jupyter in this folder; the setup cell finds the
repository root above the folder of the notebook.

## Output

Figures go to `notebooks/output/` as PDF and PNG; `figures/` of the repository is never overwritten. The last cell of
each figure notebook displays the figure stored in `figures/` for comparison. From the stored results the notebooks
reproduce the PNG files of `figures/` pixel by pixel.

The capacity scan of `07_fig6_capacity.ipynb` (450 trainings, several hours) has its own switch: it is recomputed
only with `QUDIT_EBM_RECOMPUTE_CAPACITY=1`, and otherwise reads the stored results in `results/`.
