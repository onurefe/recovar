"""
Trains RECOVAR on 60 s windows from scratch, and, as a control, the 30 s model from scratch on
the same data, so that the effect of the window length can be told apart from that of the
training data. Models (--train):

  30s             RepresentationLearningMultipleAutoencoder, 94 latent steps of ~0.32 s
  60s             RepresentationLearningMultipleAutoencoder60s, six encoding stages,
                  94 latent steps of ~0.64 s
  60s_five_stage  RepresentationLearningMultipleAutoencoder60sFiveStage, the 30 s block's five
                  encoding stages, 188 latent steps of ~0.32 s

  Data:        Balıkesir continuous records, hours TRAIN_HOURS after START (disjoint from the
               12 h used for testing), the same 8 KOERI stations. WINDOWS_PER_STATION random
               gap-free 60 s windows per station, preprocessed as in training (FFT bandpass
               1-20 Hz with context around the window, demean, normalize per channel). Windows
               from the last VAL_HOURS hours are the validation set. The 30 s control sees the
               first 30 s of each window.
  Training:    from random weights; Adam (learning rate LR, as the repository's quick-start
               notebook for small datasets; beta_1 0.99), batch BATCH, EPOCHS epochs. The epoch
               with the lowest validation loss is kept, as the repository's evaluation does.
  Evaluation:  ROC AUC (earthquake vs noise traces) on the Balıkesir labelled set (first 12 h)
               and the INGV set, for the original pretrained 30 s model and every model trained
               here whose weights exist: 30 s models on the best sliding 30 s window (every
               5 s), 60 s models on the whole 60 s trace.

    python -m aic_coupling.train_60s                          # train all three, then evaluate
    python -m aic_coupling.train_60s --train 60s_five_stage   # train one, then evaluate all
    python -m aic_coupling.train_60s --train                  # evaluate only
    python -m aic_coupling.train_60s --train 60s_five_stage --resume --epochs 30   # 30 more epochs
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .build_balikesir_dataset import START, STATIONS, fetch_waveforms
from .pickers import recovar_preprocess
from .scan_continuous import continuous_array

SR = 100.0
TRAIN_HOURS = (12, 24)
VAL_HOURS = 2
WINDOWS_PER_STATION = 1000
W60, W30 = 6000, 3000
CONTEXT = 1500
BATCH = 128
EPOCHS = 30
LR = 1e-3
SEED = 0
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
WEIGHTS_30S = ROOT.parent / "models" / "representation_cross_covariances.h5"


def build_windows():
    """(windows, 6000, 3) float32 memmaps for training and validation, built once."""
    paths = {part: DATA / f"balikesir_train60s_{part}.npy" for part in ("train", "val")}
    if all(p.exists() for p in paths.values()):
        return {part: np.load(p, mmap_mode="r") for part, p in paths.items()}
    print(f"Downloading hours {TRAIN_HOURS[0]}-{TRAIN_HOURS[1]} of the KOERI records ...", flush=True)
    fetch_waveforms(TRAIN_HOURS[1])
    rng = np.random.default_rng(SEED)
    split = int((TRAIN_HOURS[1] - VAL_HOURS) * 3600 * SR)
    lo, hi = int(TRAIN_HOURS[0] * 3600 * SR), int(TRAIN_HOURS[1] * 3600 * SR)
    out = {"train": [], "val": []}
    for sta in STATIONS:
        x = continuous_array(sta, TRAIN_HOURS[1])
        gap = np.isnan(x).any(axis=1)
        cg = np.concatenate([[0], np.cumsum(gap)])
        xf = np.nan_to_num(x)
        made = 0
        for s in rng.integers(lo + CONTEXT, hi - W60 - CONTEXT, size=WINDOWS_PER_STATION * 3):
            if made >= WINDOWS_PER_STATION:
                break
            a, b = s - CONTEXT, s + W60 + CONTEXT
            if cg[b] - cg[a]:
                continue
            part = "val" if s + W60 > split else "train"
            if part == "train" and s + W60 + CONTEXT > split:
                continue                                  # keep training windows clear of the validation hours
            out[part].append(recovar_preprocess(xf[a:b], [CONTEXT], SR, window=W60)[0])
            made += 1
        print(f"  {sta}: {made} windows", flush=True)
        del x, xf
    for part in out:
        arr = np.stack(out[part]).astype(np.float32)
        np.save(paths[part], arr)
        print(f"{part}: {arr.shape[0]} windows", flush=True)
    return {part: np.load(p, mmap_mode="r") for part, p in paths.items()}


def train(model, windows, name, length, epochs=EPOCHS, resume=False):
    """
    Trains for `epochs` epochs, keeping the best epoch (lowest validation loss) in <name>.h5 and
    every epoch in <name>_epochs/. With resume, starts from <name>.h5 and continues its epoch
    count and history; the optimizer starts afresh (its state is not saved).
    """
    import tensorflow as tf
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / f"{name}.h5"
    log = MODELS / f"{name}_history.csv"
    every_epoch = MODELS / f"{name}_epochs"
    every_epoch.mkdir(exist_ok=True)
    start, best_so_far = 0, None
    if resume:
        model.load_weights(str(path))
        past = pd.read_csv(log)
        start, best_so_far = len(past), float(past["val_loss"].min())
        print(f"{name}: resuming after epoch {start} (best val loss so far {best_so_far:.4f})", flush=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(LR, beta_1=0.99))

    def batches(arr, shuffle):
        n = (len(arr) // BATCH) * BATCH                      # whole batches: the ensemble uses batch statistics
        idx = np.arange(len(arr))

        def gen():
            order = np.random.default_rng().permutation(idx) if shuffle else idx
            for k in range(0, n, BATCH):
                yield np.ascontiguousarray(arr[np.sort(order[k:k + BATCH])][:, :length])
        return tf.data.Dataset.from_generator(gen, output_signature=tf.TensorSpec((BATCH, length, 3), tf.float32))

    model.fit(
        batches(windows["train"], True), validation_data=batches(windows["val"], False),
        initial_epoch=start, epochs=start + epochs, verbose=2,
        callbacks=[tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True,
                                                      save_weights_only=True, initial_value_threshold=best_so_far),
                   tf.keras.callbacks.ModelCheckpoint(str(every_epoch / "epoch{epoch:03d}.h5"),
                                                      save_weights_only=True),
                   tf.keras.callbacks.CSVLogger(str(log), append=resume)])
    model.load_weights(str(path))                            # the best epoch
    history = pd.read_csv(log)
    best = int(history["val_loss"].idxmin())
    print(f"{name}: best epoch {int(history['epoch'][best]) + 1}, val loss {history['val_loss'][best]:.4f}; "
          f"saved {path}", flush=True)
    return model


def labelled_auc(model, prefix, length):
    from recovar import earthquake_score
    from sklearn.metrics import roc_auc_score
    meta = pd.read_csv(str(prefix) + ".csv")
    with h5py.File(str(prefix) + ".hdf5", "r") as f:
        x = f["waveforms"][()]
        pad, n = int(f.attrs["pad_samples"]), int(f.attrs["trace_samples"])
    starts = [pad] if length == W60 else [pad + k for k in range(0, n - W30 + 1, 500)]
    scores = []
    for b in range(0, len(x), 64):
        w = np.concatenate([recovar_preprocess(xi, starts, SR, window=length) for xi in x[b:b + 64]])
        s = np.concatenate([earthquake_score(model.aligned_representations(w[k:k + 256]))
                            for k in range(0, len(w), 256)])
        scores.append(s.reshape(-1, len(starts)).max(axis=1))
    return roc_auc_score(meta["label"] == "eq", np.concatenate(scores))


SPECS = {  # name: (ensemble class in recovar, window, weights file stem, table column)
    "30s": ("RepresentationLearningMultipleAutoencoder", W30, "recovar30s_balikesir_scratch",
            "30 s trained on Balıkesir"),
    "60s": ("RepresentationLearningMultipleAutoencoder60s", W60, "recovar60s_balikesir_scratch",
            "60 s, six encoding stages"),
    "60s_five_stage": ("RepresentationLearningMultipleAutoencoder60sFiveStage", W60,
                       "recovar60s_five_stage_balikesir_scratch", "60 s, five encoding stages"),
}


def build_model(name):
    import recovar
    cls, length, _, _ = SPECS[name]
    model = getattr(recovar, cls)()
    model(np.zeros((2, length, 3), np.float32))
    return model


def run(to_train, epochs=EPOCHS, resume=False):
    from recovar import RepresentationLearningMultipleAutoencoder
    if to_train:
        windows = build_windows()
        print(f"Training windows: {len(windows['train'])}, validation: {len(windows['val'])}", flush=True)
        for name in to_train:
            train(build_model(name), windows, SPECS[name][2], SPECS[name][1], epochs, resume)

    def original_30s():
        m = RepresentationLearningMultipleAutoencoder()
        m(np.zeros((1, W30, 3), np.float32))
        m.load_weights(str(WEIGHTS_30S))
        return m

    models = {"30 s original": (original_30s, W30)}
    for name, (_, length, stem, column) in SPECS.items():
        if (MODELS / f"{stem}.h5").exists():
            def trained(name=name, stem=stem):
                m = build_model(name)
                m.load_weights(str(MODELS / f"{stem}.h5"))
                return m
            models[column] = (trained, length)

    rows = []
    for setname, prefix in (("Balıkesir labelled (first 12 h)", DATA / "balikesir2025_12h"),
                            ("INGV 2023", DATA / "ingv2023_150ev")):
        row = {"test set": setname}
        for column, (make, length) in models.items():
            row[column] = labelled_auc(make(), prefix, length)
            print(f"{setname}: {column} AUC {row[column]:.4f}", flush=True)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(MODELS / "auc_60s_vs_30s.csv", index=False)
    print("\nROC AUC, earthquake vs noise traces:")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", nargs="*", choices=list(SPECS), default=list(SPECS),
                        help="models to train from scratch before the evaluation (default: all)")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help=f"epochs to train (default {EPOCHS})")
    parser.add_argument("--resume", action="store_true",
                        help="continue from each model's saved best epoch instead of from scratch")
    args = parser.parse_args()
    run(args.train, args.epochs, args.resume)
