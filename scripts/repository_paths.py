"""Folders of the repository and file names of the stored results, shared by the scripts."""
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
DATA = REPOSITORY / "data"
RESULTS = REPOSITORY / "results"
FIGURES = REPOSITORY / "figures"

DATASETS = ("mnist", "fashion")
IMAGE_DIMENSIONS = (2, 3, 4, 8, 16, 32)


def encoder_file(dataset, d, w=0.0, folder=RESULTS):
    """Trained pixel operators of one data set and qudit dimension (scripts/train_encoder.py)."""
    return Path(folder) / f"encoder_{dataset}_d{d}_w{w:g}.npz"


def gaussian_samples_file(dataset, folder=RESULTS):
    """Class-wise Gaussian samples, their scores and reference images (scripts/generate_conditional.py)."""
    return Path(folder) / f"gaussian_samples_{dataset}.npz"


def conditional_file(dataset, d, folder=RESULTS):
    """Generated images and their scores at one qudit dimension (scripts/generate_conditional.py)."""
    return Path(folder) / f"conditional_{dataset}_d{d}.npz"


def capacity_file(w, folder=RESULTS):
    """Storage and retrieval of random binary patterns at fluctuation weight w (scripts/run_capacity.py)."""
    return Path(folder) / f"capacity_D300_w{w:g}.npz"
