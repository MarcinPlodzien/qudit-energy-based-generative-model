"""Scores of generated images: k-nearest-neighbour precision and recall, and conditional accuracy.

Precision and recall (Kynkaanniemi et al., NeurIPS 2019, arXiv:1904.06991). Let r_k(y) be the distance from y to its
k-th nearest neighbour within its own set. For generated images x_i (i = 1..n) and test images y_j (j = 1..m),

    P = 1/n sum_i Theta[-min_j (|x_i - y_j| - r_k(y_j))],      R = 1/m sum_j Theta[-min_i (|y_j - x_i| - r_k(x_i))],

with Theta(0) = 1 and k = 5 (paper, Eq. (app_precision_recall)). Precision is the share of generated images inside the
neighbourhood of some test image, recall the share of test images inside the neighbourhood of some generated image.

Conditional accuracy is the share of generated images that a logistic-regression classifier (scikit-learn), fitted to
the uncentred training images, assigns to the requested class. Images are passed to the classifier as displayed: the
mean image added and clipped to [0, 1].
"""
import numpy as np

NEIGHBOURHOOD_SIZE = 5
CLASSIFIER_ITERATIONS = 300


def pairwise_distances(a, b):
    """Euclidean distances between the rows of a (n, D) and b (m, D); returns (n, m)."""
    squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(squared, 0.0))


def knn_radii(images, k):
    """Distance from every image of a set (n, D) to its k-th nearest other image of the same set; returns (n,)."""
    return np.sort(pairwise_distances(images, images), axis=1)[:, k]        # column 0 is the image itself


def precision_recall(real, generated, k=NEIGHBOURHOOD_SIZE):
    """k-NN precision and recall of generated images (n, D) with respect to real images (m, D)."""
    real_radii, generated_radii = knn_radii(real, k), knn_radii(generated, k)
    cross = pairwise_distances(generated, real)
    precision = float((cross <= real_radii[None]).any(1).mean())
    recall = float((cross.T <= generated_radii[None]).any(1).mean())
    return precision, recall


def fit_classifier(uncentred_images, labels):
    """Logistic-regression classifier (scikit-learn, lbfgs) on uncentred training images in [0, 1]."""
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=CLASSIFIER_ITERATIONS).fit(uncentred_images, labels)


def conditional_accuracy(classifier, images, mean, requested):
    """Share of centred images (n, D) that the classifier assigns to the requested classes (n,)."""
    predicted = classifier.predict(np.clip(images + mean, 0, 1))
    return float(np.mean(predicted == requested))


# ---------------------------------------------------------------------------------- variety and kernel distance
#
# Variety (as in the qudit QELM generator of the same author). For a set of images with covariance eigenvalues eta_j
# the participation ratio N_eff = (sum_j eta_j)^2 / sum_j eta_j^2 counts the directions that carry the variance. The
# variety compares the generated images of each class with the training images of that class, in sets of equal size,
#
#     V = 1/C sum_c N_eff^gen(c) / N_eff^data(c),
#
# so V = 0 for a generator that repeats one image and V close to one for a generator that varies as the data do.
#
# Kernel distance. The squared maximum mean discrepancy (Gretton et al., JMLR 13, 723 (2012)) with a sum of Gaussian
# kernels of widths sigma in {1, 2, 4, 8} x sqrt(D / 64),
#
#     MMD^2(Y, X) = <k(y, y')>_Y + <k(x, x')>_X - 2 <k(y, x)>_{Y,X},
#
# is divided by its value for training images of the same class, delta_MMD = MMD^2(generated, test) /
# MMD^2(training, test), so that real images give delta_MMD close to one and larger values mean a larger distance
# from the distribution of the test images. Both scores are computed per class and averaged over the classes.

KERNEL_WIDTH_FACTORS = (1.0, 2.0, 4.0, 8.0)


def participation_ratio(images):
    """N_eff = (Tr Sigma)^2 / Tr Sigma^2 of the covariance Sigma of a set of images (n, D)."""
    centred = images - images.mean(0)
    gram = centred @ centred.T                       # same nonzero spectrum as n Sigma, cheaper for n < D
    return float(np.trace(gram) ** 2 / max(np.sum(gram * gram), 1e-300))


def kernel_widths(num_pixels):
    return tuple(f * np.sqrt(num_pixels / 64) for f in KERNEL_WIDTH_FACTORS)


def squared_mmd(a, b, widths):
    """Biased estimate of MMD^2 between the sets a (n, D) and b (m, D) with a sum of Gaussian kernels."""
    def kernel(u, v):
        d2 = np.maximum((u**2).sum(1)[:, None] + (v**2).sum(1)[None] - 2 * u @ v.T, 0.0)
        return sum(np.exp(-d2 / (2 * w**2)) for w in widths)
    return float(kernel(a, a).mean() + kernel(b, b).mean() - 2 * kernel(a, b).mean())


def variety_and_mmd(generated, requested, train, train_labels, test, test_labels, num_classes):
    """Variety V and kernel-distance ratio delta_MMD of centred generated images (n, D) with requested classes (n,).

    Per class c the generated images of class c are compared with as many training images of class c (first ones) for
    the variety and the reference distance, and with all test images of class c. Returns (V, delta_MMD) averaged over
    the classes.
    """
    widths = kernel_widths(generated.shape[1])
    varieties, ratios = [], []
    for c in range(num_classes):
        gen = np.asarray(generated[requested == c], float)
        ref = np.asarray(train[train_labels == c][:len(gen)], float)
        tst = np.asarray(test[test_labels == c], float)
        varieties.append(participation_ratio(gen) / participation_ratio(ref))
        ratios.append(squared_mmd(gen, tst, widths) / squared_mmd(ref, tst, widths))
    return float(np.mean(varieties)), float(np.mean(ratios))
