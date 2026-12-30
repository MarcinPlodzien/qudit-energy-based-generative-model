"""Training of the qudit and generation of images.

The loss is the reconstruction loss of the noisy images plus --ce times the cross-entropy of the class energies.
The gradients are calculated by automatic differentiation. The trained qudit then generates --per-class images of
each class with the label amplification g = 1, 2 and 3, and without the random kicks for g = 1 and 3.

    python scripts/train_qudit.py --name mnist --d 8 --seed 0                         ground state
    python scripts/train_qudit.py --name mnist --d 8 --seed 0 --state gibbs           Gibbs state, trained temperature
    python scripts/train_qudit.py --name mnist --d 8 --seed 0 --state gibbs --beta 1  Gibbs state, fixed temperature

Files, for example for the first command:
    models/mnist_d8_ground_seed0.json   accuracy of the classifier, right-class share R and variety V
    models/mnist_d8_ground_seed0.npz    coefficients of the operators and generated images
"""
import argparse
import os
import time

import qudit                       # sets the environment of JAX, therefore imported first
import jax
import jax.numpy as jnp
import numpy as np
import optax

from common import (N_CLASSES, N_PIXELS, ROOT, S_MAX, S_MIN, class_labels, distance_within_classes,
                    fit_logistic_regression, guided_target, haar_random_images, load_data, noisy_descent,
                    random_test_images, write_json)

RUNS = {"g=1": (1, True), "g=2": (2, True), "g=3": (3, True), "g=1, no kicks": (1, False), "g=3, no kicks": (3, False)}


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", choices=("mnist", "fashion"), default="mnist", help="data set")
    parser.add_argument("--d", type=int, default=8, help="number of levels")
    parser.add_argument("--state", choices=("ground", "gibbs"), default="ground")
    parser.add_argument("--beta0", type=float, default=float(np.e), help="starting value of the trained inverse temperature")
    parser.add_argument("--beta", type=float, help="fixed inverse temperature, which is not trained")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=6000, help="training steps")
    parser.add_argument("--batch", type=int, default=256, help="images in a minibatch")
    parser.add_argument("--lr", type=float, default=0.003, help="learning rate of the Adam algorithm")
    parser.add_argument("--ce", type=float, default=10.0, help="weight of the cross-entropy")
    parser.add_argument("--drop", type=float, default=0.15, help="probability with which the label is removed")
    parser.add_argument("--per-class", type=int, default=100, help="generated images of each class")
    parser.add_argument("--unrestricted", action="store_true", help="target of the generation not restricted to [0, 1]")
    parser.add_argument("--out", default=os.path.join(ROOT, "models"), help="output folder")
    args = parser.parse_args()
    if args.beta is not None and args.state == "ground":
        parser.error("--beta requires --state gibbs")
    return args


def initial_parameters(args, rng):
    """Coefficients of the operators in the basis of qudit.operator_basis, ln(gamma) and ln(beta)."""
    d = args.d
    coefficients = lambda n: jnp.asarray(0.3 * rng.normal(size=(n, d * d)) / np.sqrt(d))
    return {"X": coefficients(N_PIXELS), "Y": coefficients(N_CLASSES), "S": coefficients(1),
            "log_gamma": jnp.asarray(0.0), "log_beta": jnp.log(args.beta0 if args.beta is None else args.beta)}


def make_model(args):
    """Functions of the parameters: measured images, class energies and loss."""
    basis = jnp.asarray(qudit.operator_basis(args.d))
    operators = lambda p: [jnp.einsum("ma,abc->mbc", p[key], basis) for key in ("X", "Y", "S")]

    def inverse_temperature(p):
        if args.state == "ground":
            return None
        return jnp.exp(p["log_beta"]) if args.beta is None else jnp.asarray(args.beta)

    def measured_images(p, x, y, s):
        X, Y, S = operators(p)
        z = jnp.concatenate([x, y, s[:, None]], 1)
        return qudit.expectation_values(jnp.concatenate([X, Y, S]), z, X, inverse_temperature(p))

    def class_energies(p, x):
        X, Y, S = operators(p)
        candidates = jnp.concatenate([jnp.eye(N_CLASSES), jnp.full((N_CLASSES, 1), S_MIN)], 1)
        return qudit.class_energies(X, x, jnp.concatenate([Y, S]), candidates, inverse_temperature(p))

    def loss(p, x, y, noise, s, labels):
        reconstruction = jnp.mean(jnp.sum((measured_images(p, x + s[:, None] * noise, y, s) - x) ** 2, axis=1))
        logits = -jnp.exp(p["log_gamma"]) * class_energies(p, x)
        return reconstruction + args.ce * jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, labels))

    return measured_images, class_energies, loss


def train(args, data, loss):
    rng = np.random.default_rng(args.seed)
    params = initial_parameters(args, rng)
    # One further operator was initialised in the stored trainings, and one number for each image was drawn in each
    # step (see below). They are not used, but they are drawn here, so that the stored results are reproduced.
    rng.normal(size=(1, args.d ** 2))
    optimiser = optax.adam(args.lr)

    @jax.jit
    def update(params, state, *batch):
        value, gradient = jax.value_and_grad(loss)(params, *batch)
        updates, state = optimiser.update(gradient, state)
        return optax.apply_updates(params, updates), state, value

    state, start, value = optimiser.init(params), time.time(), np.nan
    for step in range(1, args.steps + 1):
        batch = rng.integers(0, len(data.x_train), args.batch)
        keep_label = rng.uniform(size=(args.batch, 1)) > args.drop
        y = np.eye(N_CLASSES)[data.y_train[batch]] * keep_label
        s = np.exp(rng.uniform(np.log(S_MIN), np.log(S_MAX), size=args.batch))
        noise = rng.normal(size=(args.batch, N_PIXELS))
        rng.normal(size=(args.batch, 1))
        params, state, value = update(params, state, data.x_train[batch], y, noise, s, data.y_train[batch])
        if step in (1, 10) or step % 500 == 0:
            print(f"step {step}: loss {float(value):.3f}, {time.time() - start:.0f} s", flush=True)
    return params, float(value)


def main():
    args = parse_arguments()
    data = load_data(args.name)
    measured_images, class_energies, loss = make_model(args)
    params, final_loss = train(args, data, loss)

    measured_images, class_energies = jax.jit(measured_images), jax.jit(class_energies)
    measure = lambda x, y, s: np.asarray(measured_images(params, x, y, np.full(len(x), s)))
    predicted_class = lambda x: np.concatenate([np.asarray(class_energies(params, x[i:i + 500])).argmin(1)
                                                for i in range(0, len(x), 500)])

    classifier = fit_logistic_regression(data, np.random.default_rng(1))
    labels = class_labels(args.per_class)
    y = np.eye(N_CLASSES)[labels]
    reference = distance_within_classes(random_test_images(data, args.per_class, np.random.default_rng(4)), labels)
    X = np.tensordot(np.asarray(params["X"]), qudit.operator_basis(args.d), 1)
    start_images = haar_random_images(X, len(labels), np.random.default_rng(10 + args.seed))

    result = {"name": args.name, "d": args.d, "state": args.state, "seed": args.seed,
              "beta": float(np.exp(params["log_beta"])) if args.state == "gibbs" else None,
              "final_loss": final_loss,
              "accuracy": float((predicted_class(data.x_test) == data.y_test).mean()),
              "accuracy_independent_classifier": float(classifier.score(data.x_test, data.y_test)),
              "test_images_nearest_neighbour": reference, "runs": {}}
    generated = {}
    for run, (g, kicks) in RUNS.items():
        target = lambda x, s: guided_target(measure, x, y, s, g, restrict=not args.unrestricted)
        images = noisy_descent(start_images, target, np.random.default_rng(5) if kicks else None)
        generated[run] = images.astype(np.float32)
        result["runs"][run] = {"R": float(classifier.score(images, labels)),
                               "V": distance_within_classes(images, labels) / reference}
        print(run, result["runs"][run], flush=True)

    beta = "" if args.beta is None else f"_beta{args.beta:g}"
    file = os.path.join(args.out, f"{args.name}_d{args.d}_{args.state}{beta}_seed{args.seed}")
    write_json(result, file + ".json")
    np.savez_compressed(file + ".npz", **{key: np.asarray(value) for key, value in params.items()},
                        **{f"generated, {run}": images for run, images in generated.items()})
    print("written:", file + ".json", file + ".npz")


if __name__ == "__main__":
    main()
