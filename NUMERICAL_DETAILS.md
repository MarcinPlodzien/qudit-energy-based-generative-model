# Numerical details

This document contains the parameters of the numerical calculations, the values of the single trainings and the checks for the paper "Energy-based quantum diffusion model and associative memory with a single qudit". R is the right-class share, V the variety, d the number of levels and g the label amplification, as defined in the paper. Values with ± are the mean and the standard deviation over trainings with different seeds.

## Parameters

The operators of the qudit are trained on the 60 000 training images of each data set. The coefficients are initialised with independent Gaussian values, and the model is trained for 6000 steps of the Adam algorithm with the learning rate 3 × 10⁻³ and minibatches of 256 images. The ground states and the Gibbs states are obtained by an exact diagonalisation, and the gradients by automatic differentiation with JAX. The logistic regression, which is the independent classifier, is trained on 20 000 training images, and R and V are obtained from 100 generated and 100 test images of each class unless stated otherwise.

The modern Hopfield networks have (L² + K + 1) d diagonal elements and, for the weighted mean, β as trained parameters. For 64 patterns the learning rate, the number of steps and the start of the training were selected by the loss on 5000 training images, and these networks are therefore trained on the remaining 55 000 images. All of them start from training images. If the nearest pattern is returned, the measured image does not change under a small change of the label and of the noise strength of a pattern, so that these are trained only by the cross-entropy.

The network which is constructed without training has six patterns for each class, namely the class mean plus a = 160 times the corners of a regular simplex of unit radius in the space of the five leading principal components of the class. The label of a pattern is the class vector multiplied by 50/β with β = 5/a², and g = 0. These parameters were selected among several tens of settings by the values of R and V for MNIST. The network gives R = 99.7%, V = 0.30 and an accuracy of 92.8% (`results/classical_memory/constructed_memory.json`).

## Qudit in the ground state

At d = 8 and g = 3 the accuracy of the classification is 95.2 ± 0.2% for MNIST and 83.9 ± 0.3% for Fashion-MNIST, the right-class share is 94.8 ± 1.8% and 93.9 ± 2.2%, and the variety is 0.27 ± 0.02 and 0.34 ± 0.01 (five trainings). The logistic regression itself has the accuracy of 91.7% and 83.1%. For MNIST with d = 16 one finds R = 92.7 ± 2.0% and V = 0.38 (three trainings).

Without the label amplification the right-class share for MNIST is 26–30% at d = 2, 42–52% at d = 3, 52–59% at d = 4, 54–56% at d = 6, 48–55% at d = 8 and 36–46% at d = 16 (two trainings with 50 images per class for the last value). For Fashion-MNIST it is 18–19% at d = 2, 21–24% at d = 3, 20–27% at d = 4, 28–35% at d = 6, 37–38% at d = 8 and 40% at d = 16 (one training with 50 images per class for the last value).

## Qudit in the Gibbs state

The trained β lies between 0.014 and 0.031 for MNIST with d ≤ 8 and between 0.005 and 0.021 for Fashion-MNIST. The training starts from β = e for MNIST and from β = 0.03 for Fashion-MNIST. If it starts from β = e also for Fashion-MNIST, β remains above 1.9 and the images are as in the ground state (`results/training/gibbs_state_low_temperature_start/`).

At d = 8 and g = 3 the accuracy is 95.5 ± 0.2% for MNIST, with R = 86 ± 3% and V = 0.50 ± 0.01, and 83.9 ± 0.6% for Fashion-MNIST, with R = 87 ± 2% and V = 0.47 ± 0.02 (three trainings). In the ground state a similar share is obtained for MNIST at g = 1, with R = 86 ± 2% and V = 0.39 ± 0.02, and for Fashion-MNIST at g = 2, with R = 87 ± 3% and V = 0.38 ± 0.01 (five trainings). For MNIST with d = 16 the Gibbs state gives R = 89% and V = 0.50 (one training).

If operators trained in the Gibbs state are used in the ground state, g = 3 gives R = 62% and V = 0.47 for MNIST, and R = 46% and V = 0.41 for Fashion-MNIST. For operators trained in the ground state similar shares are obtained at g = 0.25, with R = 64% and V = 0.45, and R = 45% and V = 0.44. Operators trained in the ground state and used at β = 0.03 for MNIST and β = 0.021 for Fashion-MNIST give R = 36% and V = 0.12, and R = 44% and V = 0.16 (three trainings in each case). These values are obtained with `scripts/evaluate_generation.py`.

**Fixed temperatures** (d = 8, g = 3, one training for each temperature, used at the same temperature).

| T | 1 | 3.33 | 10 | 20 | 33.3 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|
| MNIST, R / V | 97% / 0.26 | 93% / 0.28 | 85% / 0.38 | 86% / 0.45 | 87% / 0.49 | 91% / 0.49 | 93% / 0.49 | 92% / 0.47 |
| Fashion-MNIST, R / V | 90% / 0.32 | 92% / 0.31 | 94% / 0.34 | 92% / 0.39 | 90% / 0.45 | 86% / 0.43 | 86% / 0.45 | 74% / 0.46 |

If the temperature is trained, it converges to T = 32 to 36 for MNIST and to T = 48 for Fashion-MNIST.

## Second classifier

The convolutional network has three convolutional and two dense layers. It is trained on the 60 000 training images, and its accuracy is 99.1% for MNIST and 92.1% for Fashion-MNIST. It is applied to newly generated images (100 for each class) of three trainings. For MNIST without the label amplification the right-class share is 18%, 27% and 19% at d = 2, 36%, 47% and 38% at d = 3, and 49%, 48% and 45% at d = 4, and for g = 3 it is 43%, 44% and 51% at d = 2. For Fashion-MNIST at d = 2 it is 19%, 21% and 19% without the amplification, and between 29% and 30% for g = 3.

At d = 8 and g = 3 the share in the ground state is 96% for MNIST and 88% for Fashion-MNIST, and in the Gibbs state it is 78% for both. The files with `commuting` in their names contain the same test for qudits with commuting operators, which are trained for 6000 steps with the learning rates 10⁻² and 3 × 10⁻³.

## Distances between generated images and test images

For each class 100 generated images are compared with 100 test images. The first value is the mean distance of a test image to the nearest generated image, and the second one the mean distance of a generated image to the nearest test image. Both are divided by the same distance between two disjoint sets of 100 test images, so that one means as close as test images are to each other (three trainings, d = 8). The features are the 128 outputs of the first dense layer of the network. The values of g are chosen for a similar right-class share.

| Data set | State | R | V | features, test to generated | features, generated to test | pixels, test to generated | pixels, generated to test |
|---|---|---|---|---|---|---|---|
| MNIST | ground, g = 1 | 0.85 ± 0.02 | 0.39 ± 0.01 | 1.33 ± 0.03 | 1.17 ± 0.03 | 0.96 ± 0.01 | 0.90 ± 0.00 |
| MNIST | Gibbs, g = 3 | 0.86 ± 0.03 | 0.51 ± 0.01 | 1.28 ± 0.03 | 1.20 ± 0.04 | 0.97 ± 0.01 | 0.96 ± 0.02 |
| MNIST | class mean with noise | 1.00 | 0.51 | 1.98 | 1.13 | 1.16 | 0.97 |
| Fashion-MNIST | ground, g = 2 | 0.85 ± 0.01 | 0.38 ± 0.02 | 1.52 ± 0.02 | 1.28 ± 0.04 | 1.00 ± 0.01 | 0.95 ± 0.04 |
| Fashion-MNIST | Gibbs, g = 3 | 0.87 ± 0.02 | 0.46 ± 0.02 | 1.45 ± 0.03 | 1.27 ± 0.02 | 0.99 ± 0.01 | 0.98 ± 0.01 |
| Fashion-MNIST | class mean with noise | 0.99 | 0.46 | 2.24 | 1.28 | 1.28 | 0.82 |

For the class mean with noise the strength of the noise is chosen such that V is equal to the one of the Gibbs state. In the features the test images are slightly closer to the images of the Gibbs state than to those of the ground state, and in the pixels there is no clear difference.

## Recall of incomplete images

The test is performed with the first 300 test images, the noise strength 0.05 and 200 steps, for three trainings with d = 8. The class is assigned by the convolutional network, which recognises 99% of these images for MNIST and 94% for Fashion-MNIST. If only the upper half of the images is shown, the share of the correct class is 61% and 57% with empty hidden pixels. After the recall it is 84 ± 3% and 82 ± 3% in the ground state, and 87 ± 1% and 82 ± 2% in the Gibbs state. The mean squared distance to the original image in the hidden pixels is 24 ± 2 and 21 ± 2 in the ground state, and 20 ± 1 and 17 ± 1 in the Gibbs state, compared with 26 and 37 if the hidden pixels are taken from the mean image of the data.

If only the lower half is shown, the share increases from 69% to 74 ± 1% (ground state) and 79 ± 2% (Gibbs state) for MNIST, and from 50% to 78 ± 3% and 77 ± 2% for Fashion-MNIST. If one half of the pixels is hidden at random, it increases from 81% to 97 ± 1% and 98.1 ± 0.2% for MNIST, and from 68% to 88.1 ± 0.3% and 89 ± 1% for Fashion-MNIST. The restored values are not restricted to [0, 1].

With the hidden pixels of the mean image the share for the upper half as the input is 70% and 71%. A ridge regression of the hidden pixels on the visible ones, fitted to the 60 000 training images, gives 92% and 86%, and it has a smaller distance to the original image for all the masks, with 17 and 14 for the upper half (`results/recall/references_*.json`).

## Modern Hopfield networks

With 64 patterns and the weighted mean the accuracy is 96.1 ± 0.2% for MNIST and 86.1 ± 0.5% for Fashion-MNIST at the lowest loss (five trainings). The values of R and V are those of the figure of the paper.

## Training with a finite number of measurements

The gradients are calculated from estimates of the values n_μ, for which each of the d² − 1 matrices is measured M times in each of the 3 + K states of a training image (`scripts/train_from_tomography.py`; MNIST, d = 8, ground state, 6000 steps, three trainings for each M). The noisy image is shifted by δ|r| = 0.4. The images are generated with g = 3 and with exact expectation values.

| M | accuracy | R | V |
|---|---|---|---|
| 100 | 93.0 ± 0.4% | 99.6 ± 0.7% | 0.11 ± 0.01 |
| 1000 | 94.85 ± 0.02% | 98.5 ± 1.3% | 0.15 ± 0.01 |
| 10 000 | 95.3 ± 0.1% | 96.9 ± 2.1% | 0.19 ± 0.01 |
| exact values | 95.0 ± 0.1% | 95.3 ± 2.8% | 0.26 ± 0.01 |

The training with automatic differentiation gives R = 94.8 ± 1.8% and V = 0.27 ± 0.02 (five trainings). The shift was selected by the error of the gradient for one minibatch of 256 images. In units of the norm of the exact gradient this error is 0.27, 0.31, 0.56 and 1.6 for exact values and for M = 10 000, 1000 and 100 at the start of the training, and 0.03, 1.4, 6.5 and 20 for the operators at the end of the training (without a script in this repository).

## Generation with a finite number of measurements

Each of the d² − 1 matrices is measured M times in each ground state during the whole generation (MNIST, d = 8, g = 3, three trainings). One finds R = 95% and V = 0.26 for exact expectation values, R = 95% and V = 0.31 for M = 10 000, R = 93% and V = 0.53 for M = 1000, and R = 60% and V = 1.16 for M = 100.

## Two copies of a trajectory

A trajectory is copied at a given noise strength, and both copies are continued with independent kicks (MNIST, g = 3, 500 trajectories, one training for each d). The mean distance of the final images, in units of the mean nearest-neighbour distance of the test images within a class, is 0.35 (d = 4), 0.67 (d = 8) and 0.91 (d = 16) for a separation at the noise strength 1.5, and 0.33, 0.50 and 0.65 at 0.56. The copies become equal only if they are separated at the last steps.

## Response of the measured image

At g = 0 the linear response underestimates the variance of the generated images by a factor between 1.4 and 2.7 for d ≤ 4 and between 2.8 and 4.0 for d ≥ 6 (`results/susceptibility/`).

## Checks

**Hamiltonian and states.** For twelve trained qudits (d = 8, both data sets, three trainings for each state) the pixels measured with Quimera.jax agree with a direct diagonalisation in NumPy to 3 × 10⁻¹³ (`results/checks/`).

**Gradient.** The gradient of the reconstruction loss from two shifted images agrees with automatic differentiation, and the relative deviation is quadratic in the shift (`notebook/`).

The following checks are quoted without a script in this repository.

- *Restriction to [0, 1].* It removes a small fraction of images which otherwise end in a stable state with a large part of the pixel values outside this interval. For Fashion-MNIST at d = 8 the fraction of generated images whose distance to the nearest of 5000 training images exceeds 8 is between 1% and 18% in five trainings without the restriction, and at most 0.3% with it.
- *Generation continued without the kicks.* The noise strength is kept at 0.4, and the update is continued with g = 3 until the image changes by less than 10⁻⁵ in a step. Two end points are regarded as the same if their distance is smaller than one tenth of the mean nearest-neighbour distance of the test images within a class. Then 30 images of a class reach between one and four end points, and at least 77% of the variance is around them (MNIST, four trainings with d = 4, 8 and 16).
- *Copies of training images* (MNIST, d = 8, one training). The generated images are compared with the images measured for 5000 training images. The mean distance to the nearest of them is 2.39 for the generated images and 1.90 for the measured test images.
- *Start image* (MNIST, d = 8, 20 images per class). A start from the zero image gives the same quality and variety as a start from a Haar-random state.
- *Variety among the images of the requested class.* If V is computed from the features of the network and only from the images which it assigns to the requested class, it is 0.48 in the ground state (g = 0.75) and 0.58 in the Gibbs state (g = 3) for MNIST, and 0.52 (g = 2) and 0.60 (g = 3) for Fashion-MNIST.
