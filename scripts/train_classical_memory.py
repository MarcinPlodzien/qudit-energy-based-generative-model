"""Training of the classical associative memory, i.e., of the model with commuting operators.

All the operators are diagonal in the same basis, X_i = diag(m_1i, ..., m_di), Y_k = diag(c_1k, ..., c_dk) and
S = diag(t_1, ..., t_d), so that the Hamiltonian is diagonal with the energies

    e_l = 1/2 |x - m_l|^2 + 1/2 |y - c_l|^2 + 1/2 (s - t_l)^2 .

Each level l stores one pattern, namely an image m_l with a label c_l and a noise strength t_l. In the ground state
the measured image is the pattern of the lowest level, and in the Gibbs state it is the average of the patterns with
the Boltzmann weights. The loss and the generation are those of train_qudit.py.

    python scripts/train_classical_memory.py --name mnist --d 64 --state gibbs --lr 0.01 --steps 20000 --seed 0
    python scripts/train_classical_memory.py --name mnist --d 64 --state ground --lr 0.01 --steps 20000 --seed 0
"""
import argparse
import os
import time

os.environ["JAX_PLATFORMS"] = "cpu"
import jax
import jax.numpy as jnp
import numpy as np
import optax

from common import (N_CLASSES, N_PIXELS, ROOT, S_MAX, S_MIN, class_labels, distance_within_classes,
                    fit_logistic_regression, guided_target, haar_random_images, load_data, noisy_descent,
                    random_test_images, write_json)

jax.config.update("jax_enable_x64", True)
N_TRAIN = 55000        # the last 5000 training images are held out and give the validation loss


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", choices=("mnist", "fashion"), default="mnist", help="data set")
    parser.add_argument("--d", type=int, default=64, help="number of levels, i.e., of stored patterns")
    parser.add_argument("--state", choices=("ground", "gibbs"), default="gibbs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=20000, help="training steps")
    parser.add_argument("--batch", type=int, default=256, help="images in a minibatch")
    parser.add_argument("--lr", type=float, default=0.01, help="learning rate of the Adam algorithm")
    parser.add_argument("--ce", type=float, default=10.0, help="weight of the cross-entropy")
    parser.add_argument("--drop", type=float, default=0.15, help="probability with which the label is removed")
    parser.add_argument("--g", type=float, nargs="+", default=[3, 10, 40], help="label amplifications of the generation")
    parser.add_argument("--per-class", type=int, default=100, help="generated images of each class")
    parser.add_argument("--out", default=os.path.join(ROOT, "models"), help="output folder")
    return parser.parse_args()


def initial_parameters(d, data):
    """Each level starts from a training image with its label, with the classes represented equally."""
    first_images = [np.where(data.y_train[:N_TRAIN] == k)[0][:(d + N_CLASSES - 1 - k) // N_CLASSES]
                    for k in range(N_CLASSES)]
    chosen = np.concatenate(first_images)[:d]
    return {"X": jnp.asarray(data.x_train[chosen].T), "Y": jnp.asarray(np.eye(N_CLASSES)[data.y_train[chosen]].T),
            "S": jnp.zeros(d), "log_gamma": jnp.asarray(0.0), "log_beta": jnp.asarray(1.0)}


def make_model(args):
    """Functions of the parameters: measured images, class energies and loss."""

    def energies(p, x, y, s):
        """Energies of the levels without the terms which do not depend on the level."""
        constant = 0.5 * ((p["X"] ** 2).sum(0) + (p["Y"] ** 2).sum(0) + p["S"] ** 2)
        return constant - x @ p["X"] - y @ p["Y"] - s[:, None] * p["S"]

    def measured_images(p, x, y, s):
        e = energies(p, x, y, s)
        if args.state == "gibbs":
            populations = jax.nn.softmax(-jnp.exp(p["log_beta"]) * e, axis=-1)
        else:
            populations = jax.nn.one_hot(jnp.argmin(e, axis=-1), args.d)
        return populations @ p["X"].T

    def class_energies(p, x):
        without_label = energies(p, x, jnp.zeros((len(x), N_CLASSES)), jnp.full(len(x), S_MIN))
        e = without_label[:, None, :] - p["Y"]
        if args.state == "gibbs":
            beta = jnp.exp(p["log_beta"])
            return -jax.scipy.special.logsumexp(-beta * e, axis=-1) / beta
        return e.min(-1)

    def loss(p, x, y, noise, s, labels):
        reconstruction = jnp.mean(jnp.sum((measured_images(p, x + s[:, None] * noise, y, s) - x) ** 2, axis=1))
        logits = -jnp.exp(p["log_gamma"]) * class_energies(p, x)
        return reconstruction + args.ce * jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, labels))

    return measured_images, class_energies, loss


def train(args, data, loss):
    rng = np.random.default_rng(args.seed)
    params = initial_parameters(args.d, data)
    # These numbers are not used. They are drawn, so that the minibatches are those of the stored trainings.
    for shape in ((N_PIXELS, args.d), (N_CLASSES, args.d), (args.d,)):
        rng.normal(size=shape)
    optimiser = optax.adam(args.lr)

    @jax.jit
    def update(params, state, *batch):
        value, gradient = jax.value_and_grad(loss)(params, *batch)
        updates, state = optimiser.update(gradient, state)
        return optax.apply_updates(params, updates), state, value

    state, start, value = optimiser.init(params), time.time(), np.nan
    for step in range(1, args.steps + 1):
        batch = rng.integers(0, N_TRAIN, args.batch)
        keep_label = rng.uniform(size=(args.batch, 1)) > args.drop
        y = np.eye(N_CLASSES)[data.y_train[batch]] * keep_label
        s = np.exp(rng.uniform(np.log(S_MIN), np.log(S_MAX), size=args.batch))
        noise = rng.normal(size=(args.batch, N_PIXELS))
        params, state, value = update(params, state, data.x_train[batch], y, noise, s, data.y_train[batch])
        if step in (1, 10) or step % 500 == 0:
            print(f"step {step}: loss {float(value):.3f}, {time.time() - start:.0f} s", flush=True)
    return params, float(value)


def validation_loss(args, data, params, loss):
    rng = np.random.default_rng(77)
    x, labels = data.x_train[N_TRAIN:], data.y_train[N_TRAIN:]
    s = np.exp(rng.uniform(np.log(S_MIN), np.log(S_MAX), size=len(x)))
    noise = rng.normal(size=x.shape)
    y = np.eye(N_CLASSES)[labels] * (rng.uniform(size=(len(x), 1)) > args.drop)
    return float(jax.jit(loss)(params, x, y, noise, s, labels))


def main():
    args = parse_arguments()
    data = load_data(args.name)
    measured_images, class_energies, loss = make_model(args)
    params, final_loss = train(args, data, loss)

    measured_images, class_energies = jax.jit(measured_images), jax.jit(class_energies)
    measure = lambda x, y, s: np.asarray(measured_images(params, x, y, np.full(len(x), s)))
    predicted_class = np.concatenate([np.asarray(class_energies(params, data.x_test[i:i + 500])).argmin(1)
                                      for i in range(0, len(data.x_test), 500)])

    classifier = fit_logistic_regression(data, np.random.default_rng(1))
    labels = class_labels(args.per_class)
    y = np.eye(N_CLASSES)[labels]
    reference = distance_within_classes(random_test_images(data, args.per_class, np.random.default_rng(4)), labels)
    diagonal_operators = np.einsum("il,la,lb->iab", np.asarray(params["X"]), np.eye(args.d), np.eye(args.d))
    start_images = haar_random_images(diagonal_operators, len(labels), np.random.default_rng(10 + args.seed))

    result = {"name": args.name, "d": args.d, "state": args.state, "seed": args.seed, "learning_rate": args.lr,
              "steps": args.steps, "beta": float(np.exp(params["log_beta"])) if args.state == "gibbs" else None,
              "trained_parameters": (N_PIXELS + N_CLASSES + 1) * args.d, "final_loss": final_loss,
              "validation_loss": validation_loss(args, data, params, loss),
              "accuracy": float((predicted_class == data.y_test).mean()),
              "accuracy_independent_classifier": float(classifier.score(data.x_test, data.y_test)),
              "test_images_nearest_neighbour": reference, "runs": {}}
    generated = {}
    for g in args.g:
        run = f"g={g:g}"
        target = lambda x, s: guided_target(measure, x, y, s, g)
        images = noisy_descent(start_images, target, np.random.default_rng(5))
        generated[run] = images.astype(np.float32)
        result["runs"][run] = {"R": float(classifier.score(images, labels)),
                               "V": distance_within_classes(images, labels) / reference,
                               "distinct_images": len(np.unique(np.round(images, 3), axis=0))}
        print(run, result["runs"][run], flush=True)

    file = os.path.join(args.out, f"{args.name}_memory_d{args.d}_{args.state}_lr{args.lr:g}_steps{args.steps}_seed{args.seed}")
    write_json(result, file + ".json")
    np.savez_compressed(file + ".npz", **{key: np.asarray(value) for key, value in params.items()},
                        **{f"generated, {run}": images for run, images in generated.items()})
    print("written:", file + ".json", file + ".npz")


if __name__ == "__main__":
    main()
