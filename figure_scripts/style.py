"""Paths, colours and stored results which are shared by the figure scripts."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
RESULTS, MODELS = os.path.join(ROOT, "results"), os.path.join(ROOT, "models")

COLUMN_WIDTH = 3.375            # inches
BLUE, ORANGE, GREEN, GREY = "#1F4E79", "#C8691C", "#4B8B3B", "#6B6B6B"
DATA_SETS = (("mnist", "MNIST", BLUE, "o"), ("fashion", "Fashion-MNIST", ORANGE, "s"))
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def results(pattern):
    """Stored results of all the files results/<pattern>, for example of the trainings with different seeds."""
    files = sorted(glob.glob(os.path.join(RESULTS, pattern)))
    if not files:
        raise SystemExit(f"no results for {pattern}")
    return [json.load(open(file)) for file in files]


def share_and_variety(trainings, run):
    """Array with a row (R in percent, V) for each training."""
    return np.array([[100 * training["runs"][run]["R"], training["runs"][run]["V"]] for training in trainings])


def save(figure, name, **options):
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    figure.savefig(os.path.join(ROOT, "figures", name), **options)
