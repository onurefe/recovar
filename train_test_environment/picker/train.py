"""
Trains the causal student (recovar_picker.model) on unlabeled data.

    python -m train_test_environment.picker.train --head klf_gauss --arch shared         # needs targets kl first
    python -m train_test_environment.picker.train --head spectrum_gauss --arch shared10  # needs targets spectrum first
    python -m train_test_environment.picker.train --head spectrum_gauss --arch shared10 --span obs_alaska --input highpass5_floor
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recovar_picker.inputs import INPUTS
from recovar_picker.model import (ARCHS, HEAD_DIMS, HEADS, LEADS, SIG_MIN, W60, beta_nll, block_ends, build_model,
                                  gauss_nll, scales_of, t_in, train_weights, w_in)
from .data import data_paths
from .targets import target_dir

MODELS = Path(__file__).resolve().parents[2] / "models"
BATCH, EPOCHS, LR = 64, 15, 1e-3


def run_name(mode, head, span, arch):
    return f"{mode}_{head}_{span}_{arch}"


def model_path(mode, head, span, arch):
    return MODELS / f"multiscale_student_{run_name(mode, head, span, arch)}.h5"


def train(mode, head, span, arch, epochs=EPOCHS, max_batches=None):
    import tensorflow as tf
    lead, T, W, scales, n = LEADS[arch], t_in(arch), w_in(arch), scales_of(arch), HEAD_DIMS[head]
    d, table = data_paths(mode, span)
    df = pd.read_csv(table)
    if head == "spectrum_gauss":
        first, dtype = 1, tf.float16         # the spectrum of the 10 s from the sample after each block
    else:
        first, dtype = 0, tf.float32         # the KL targets at t already look ahead from t + 1
    streams = {sta: np.load(d / f"{sta}.npy", mmap_mode="r") for sta in df["station"].unique()}
    targets = {sta: np.load(target_dir(head, mode, span) / f"{sta}.npy", mmap_mode="r") for sta in df["station"].unique()}
    outputs = [(s, 0) for s in scales] + [(s, 1) for s in scales]          # (scale, blocks ahead): heads A, then B
    weights = [np.repeat(train_weights(s, arch, a)[None], BATCH, axis=0) for s, a in outputs]

    def batches(part, shuffle):
        sub = df[df["part"] == part].reset_index(drop=True)
        order = np.random.default_rng().permutation(len(sub)) if shuffle else np.arange(len(sub))
        nb = (len(sub) // BATCH) if max_batches is None else min(max_batches, len(sub) // BATCH)
        for k in range(0, nb * BATCH, BATCH):
            rows = sub.iloc[order[k:k + BATCH]]
            x = np.stack([streams[r.station][r.start - lead:r.start + W] for r in rows.itertuples()])
            y = np.stack([targets[r.station][r.start - lead + first:r.start + W + first] for r in rows.itertuples()])
            yield x, y.reshape(BATCH, T, n)

    def per_output(x, y):
        """The targets y (batch, T, n) at every sample -> each output's targets at its blocks' ends (head B: the next
        block's) and weights (0 where undefined)."""
        ys, ws = [], []
        for (s, ahead), w in zip(outputs, weights):
            idx = block_ends(s, T) + ahead * s
            v = tf.gather(y, np.minimum(idx, T - 1), axis=1)
            ok = tf.reduce_all(tf.math.is_finite(v), axis=-1) & (idx < T)[None]
            ys.append(tf.where(ok[..., None], v, tf.zeros_like(v)))
            ws.append(w * tf.cast(ok, tf.float32))
        return x, tuple(ys), tuple(ws)

    def dataset(part, shuffle):
        sig = tf.TensorSpec((BATCH, T, 3), tf.float32), tf.TensorSpec((BATCH, T, n), dtype)
        return (tf.data.Dataset.from_generator(lambda: batches(part, shuffle), output_signature=sig)
                .map(per_output, num_parallel_calls=tf.data.AUTOTUNE).prefetch(2))

    model = build_model(arch, head, klf_stats(mode, span) if head == "klf_gauss" else None)
    loss = beta_nll if head == "spectrum_gauss" else gauss_nll
    model.compile(optimizer=tf.keras.optimizers.Adam(LR), loss=[loss for _ in outputs])
    path, name = model_path(mode, head, span, arch), run_name(mode, head, span, arch)
    epochs_dir = MODELS / f"multiscale_student_{name}_epochs"
    epochs_dir.mkdir(exist_ok=True)
    model.fit(dataset("train", True), validation_data=dataset("val", False), epochs=epochs, verbose=2,
              callbacks=[tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True,
                                                            save_weights_only=True),
                         tf.keras.callbacks.ModelCheckpoint(str(epochs_dir / "epoch{epoch:03d}.h5"), save_weights_only=True),
                         tf.keras.callbacks.CSVLogger(str(MODELS / f"multiscale_student_{name}_history.csv"))])
    model.load_weights(str(path))
    return model


def klf_stats(mode, span):
    """--head klf_gauss start values: (mean, rho) of the ungated KL forecast over the training windows (a sample of
    3000), SIG_MIN + softplus(rho) = its standard deviation; cached in the targets' folder."""
    out = target_dir("klf_gauss", mode, span) / "start_values.json"
    if not out.exists():
        df = pd.read_csv(data_paths(mode, span)[1]).query("part == 'train'")
        rows = df.sample(min(3000, len(df)), random_state=0)
        ys = {sta: np.load(target_dir("klf_gauss", mode, span) / f"{sta}.npy", mmap_mode="r") for sta in rows["station"].unique()}
        v = np.concatenate([np.asarray(ys[r.station][r.start:r.start + W60]) for r in rows.itertuples()])
        v = v[np.isfinite(v)]
        out.write_text(json.dumps({"mean": float(v.mean()), "std": float(v.std()), "n": int(len(v))}))
    st = json.loads(out.read_text())
    return st["mean"], float(np.log(np.expm1(st["std"] - SIG_MIN)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--head", choices=HEADS, required=True)
    parser.add_argument("--arch", choices=ARCHS, required=True)
    parser.add_argument("--span", choices=("ingv2024", "obs_alaska"), default="ingv2024")
    parser.add_argument("--input", choices=INPUTS, default="highpass_floor")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if not data_paths(args.input, args.span)[1].exists():
        raise FileNotFoundError("build the training data first: python -m train_test_environment.picker."
                                + ("obs_data" if args.span == "obs_alaska" else "data"))
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(4)
    train(args.input, args.head, args.span, args.arch, args.epochs)


if __name__ == "__main__":
    main()
