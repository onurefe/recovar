"""
Refits RECOVAR's alignment on the frozen encoders of a trained Rutford model, with the time
aggregation of the alignment loss as the variable.

The current alignment loss compares two members by their correlation over the whole window, an
average over the 94 latent steps, so an impulsive event that fills one or two steps barely
counts. Here the loss is built from the per-step agreement instead,

    a_t = mean over channels of x_ct * y_ct,

with x, y the two members' aligned representations, each channel demeaned and scaled to unit RMS
over the window (as now; the mean of a_t over t is the current correlation). The k best-agreeing
steps are averaged: k = 94 is the current mean, k = 1 the maximum, values in between are a
duration (k steps of 32 ms). Loss = 1 - that average, over the batch and the 10 member pairs.
k = "all" instead reproduces the current loss exactly, as the control.

Why refitting is enough: the encoder outputs enter the alignment through tf.stop_gradient, and
Adam updates each weight from its own gradient (no clipping), so the encoders' training does not
depend on the alignment loss at all. Only the five alignment heads (pointwise convolutions and the
batch-norm statistics after them) do; those are fitted here from scratch, on encoder outputs of training
windows, and written into a copy of the model.

    python -m experiment_scripts.rutford.rutford_refit_alignment --weights <ep19.h5> --k all 16 4 1
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import tensorflow as tf

from recovar_detector.utils import demean, l2_normalize
from train_test_environment.detector.config import DataConfig
from train_test_environment.detector.data import assign_folds
from .scan_rutford import load_model
from recovar_detector import AlignmentHead

RUN = Path(__file__).resolve().parents[2] / "data" / "recovar_runs" / "models" / "RUTFORD_CONTINUOUS_standard_ep20_44590974"
CACHE = Path(__file__).resolve().parents[2] / "data" / "recovar_runs" / "preprocessed" / "RUTFORD_CONTINUOUS" / "RUTFORD_CONTINUOUS_79cd9f38.hdf5"
N_MEMBERS = 5
PAIRS = list(combinations(range(N_MEMBERS), 2))


def encoder_outputs(model, x):
    """(batch, members, 94, 64) encoder outputs, as the model computes them before the alignment."""
    x = model.normalize2(model.normalize1(tf.cast(x, tf.float32)))
    return np.stack([member.encode(x).numpy() for member in model.autoencoders], axis=1)


def load_features(model, chunks, n_batches):
    out = []
    with h5py.File(CACHE, "r") as f:
        for c in chunks:
            nb = int(f[f"metadata/chunk{c}/num_batches"][()])
            for b in range(min(nb, n_batches - len(out))):
                out.append(encoder_outputs(model, f[f"data/x/chunk{c}/{b}"][:]))
            if len(out) >= n_batches:
                break
    return np.concatenate(out).astype(np.float32)


def per_step_agreement(x, y):
    """(batch, steps): mean over channels of the product, channels demeaned and unit RMS over time."""
    x = l2_normalize(demean(x, axis=1), axis=1)
    y = l2_normalize(demean(y, axis=1), axis=1)
    return tf.reduce_mean(x * y, axis=-1)


def alignment_loss(z, k):
    """z: list of the members' aligned representations (batch, steps, channels)."""
    losses = []
    for i, j in PAIRS:
        if k == "all":      # the current loss: sqrt(mean over time and channels of (x - y)^2)
            x = l2_normalize(demean(z[i], axis=1), axis=1)
            y = l2_normalize(demean(z[j], axis=1), axis=1)
            losses.append(tf.reduce_mean(tf.sqrt(tf.reduce_mean(tf.square(x - y), axis=[1, 2]))))
        else:
            a = per_step_agreement(z[i], z[j])
            top = tf.math.top_k(a, k=k).values
            losses.append(tf.reduce_mean(1.0 - tf.reduce_mean(top, axis=1)))
    return tf.add_n(losses) / len(PAIRS)


class Alignment(tf.Module):
    """The detector's alignment heads (pointwise), fresh."""

    def __init__(self, seed):
        tf.keras.utils.set_random_seed(seed)
        self.heads = [AlignmentHead() for _ in range(N_MEMBERS)]

    def __call__(self, f, training):
        return [head(f[:, m], training=training) for m, head in enumerate(self.heads)]


def fit(train, val, k, steps, lr, seed, batch=256):
    tf.random.set_seed(seed)
    rng = np.random.default_rng(seed)
    align = Alignment(seed)
    align(tf.constant(train[:2]), training=False)
    kernels = [head.conv.kernel for head in align.heads]
    opt = tf.keras.optimizers.Adam(learning_rate=lr)

    @tf.function
    def step(f):
        with tf.GradientTape() as tape:
            loss = alignment_loss(align(f, training=True), k)
        g = tape.gradient(loss, kernels)
        opt.apply_gradients(zip(g, kernels))
        return loss

    def val_loss():
        return np.mean([float(alignment_loss(align(tf.constant(val[b:b + batch]), training=False), k))
                        for b in range(0, len(val), batch)])

    for s in range(steps):
        idx = rng.integers(0, len(train), batch)
        loss = step(tf.constant(train[idx]))
        if (s + 1) % 1000 == 0:
            print(f"  k={k} step {s + 1}: train {float(loss):.4f}, val {val_loss():.4f}", flush=True)
    return align


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(RUN / "fold0" / "ep19.h5"))
    parser.add_argument("--k", nargs="+", default=["all", "16", "4", "1"])
    parser.add_argument("--train-batches", type=int, default=128, help="cached batches of 256 windows")
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    fold = assign_folds(DataConfig(**json.load(open(RUN / "config.json"))["data"]))[0]
    model = load_model(args.weights)
    train = load_features(model, fold.train, args.train_batches)
    val = load_features(model, fold.val, args.val_batches)
    print(f"encoder outputs: train {train.shape}, val {val.shape}", flush=True)

    out_dir = Path(args.weights).parent / "refit_alignment"
    out_dir.mkdir(exist_ok=True)
    for k in args.k:
        k = k if k == "all" else int(k)
        align = fit(train, val, k, args.steps, args.lr, args.seed)
        # Where the best-agreeing step falls on validation windows (edge artefacts would show here).
        z = align(tf.constant(val[:2048]), training=False)
        a = np.mean([per_step_agreement(z[i], z[j]).numpy() for i, j in PAIRS], axis=0)
        am = np.bincount(a.argmax(1), minlength=a.shape[1]) / len(a)
        print(f"k={k}: mean per-step agreement {a.mean():.3f}, max {a.max(1).mean():.3f}; "
              f"argmax in first/last 6 steps {am[:6].sum():.3f}/{am[-6:].sum():.3f} (uniform 0.064)", flush=True)
        for m in range(N_MEMBERS):
            model.heads[m].set_weights(align.heads[m].get_weights())
        path = out_dir / f"{Path(args.weights).stem}_k{k}.h5"
        model.save_weights(str(path))
        print(f"saved {path}", flush=True)


if __name__ == "__main__":
    main()
