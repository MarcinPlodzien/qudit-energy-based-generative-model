"""Train the pixel operators of a qudit on MNIST or Fashion-MNIST (input of Figs. 1, 3, 4 and 5).

For every qudit dimension d the script minimises the QCML loss at weight w (the paper uses w = 0) with the settings
of qudit_ebm.training.IMAGE_SETTINGS: 4000 Adam updates on mini-batches of 250 images, learning rate 3e-3 with
cosine decay, seed 0. It then evaluates the relative reconstruction error on the training and test images, the error
plotted in Fig. 3(a).

Output: results/encoder_<dataset>_d<d>_w<w>.npz with the operators X (D, d, d), the loss history, the errors, the mean
image and the first 16 test images with their reconstructions.

Run (the stored single-precision runs took between 15 s at d = 2 and 18 min at d = 32 on a 16-core CPU):
    nice -n 10 python scripts/train_encoder.py --dataset mnist --d 2 3 4 8 16 32
    nice -n 10 python scripts/train_encoder.py --dataset fashion --d 2 3 4 8 16 32
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"

import argparse  # noqa: E402

import numpy as np  # noqa: E402

from qudit_ebm.datasets import load_images  # noqa: E402
from qudit_ebm.ground_state import ground_state_map_in_chunks  # noqa: E402
from qudit_ebm.training import IMAGE_SETTINGS, relative_error, train_operators  # noqa: E402
from repository_paths import DATA, DATASETS, IMAGE_DIMENSIONS, RESULTS, encoder_file  # noqa: E402

NUM_EXAMPLES = 16


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--d", type=int, nargs="+", default=list(IMAGE_DIMENSIONS), help="qudit dimensions")
    parser.add_argument("--w", type=float, default=0.0, help="weight of the pixel fluctuation in the loss")
    parser.add_argument("--steps", type=int, default=IMAGE_SETTINGS["steps"])
    parser.add_argument("--batch-size", type=int, default=IMAGE_SETTINGS["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=IMAGE_SETTINGS["learning_rate"])
    parser.add_argument("--seed", type=int, default=IMAGE_SETTINGS["seed"])
    parser.add_argument("--data-dir", default=DATA)
    parser.add_argument("--output-dir", default=RESULTS)
    args = parser.parse_args()

    data = load_images(args.dataset, args.data_dir)
    print(f"{args.dataset}: train {data.train.shape}, test {data.test.shape}", flush=True)
    os.makedirs(args.output_dir, exist_ok=True)
    for d in args.d:
        X, history, seconds = train_operators(data.train, d, args.w, args.steps, args.batch_size,
                                              args.learning_rate, args.seed)
        _, reconstructed_train, _ = ground_state_map_in_chunks(X, data.train)
        _, reconstructed_test, sigma2_test = ground_state_map_in_chunks(X, data.test)
        result = dict(dataset=args.dataset, d=d, w=args.w, steps=args.steps, batch_size=args.batch_size,
                      learning_rate=args.learning_rate, seed=args.seed, n_train=len(data.train),
                      n_test=len(data.test), seconds=seconds, history=history,
                      train_error=relative_error(reconstructed_train, data.train),
                      test_error=relative_error(reconstructed_test, data.test),
                      test_sigma2=float(sigma2_test.mean()), mean=data.mean,
                      test_examples=data.test[:NUM_EXAMPLES], recon_examples=reconstructed_test[:NUM_EXAMPLES],
                      X=np.asarray(X))
        path = encoder_file(args.dataset, d, args.w, args.output_dir)
        np.savez_compressed(path, **result)
        print(f"d={d}: test error {result['test_error']:.4f} ({seconds:.0f} s), saved {path}", flush=True)


if __name__ == "__main__":
    main()
