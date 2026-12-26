"""
RECOVAR inputs made of the OBS covariance-spectrum student's CMI instead of the waveform (user's idea, 2026-12-23:
"running the autoencoders over the CMI itself"; the mean CMI over a window alone gives test AUC 0.955,
obs_cmi_scores).

Every 30 s model window (each training piece of the cache, each label-check window) gets 10 channels, one per student
scale s (0.01 ... 5.12 s):

    channel_s(t) = log(1 + CMI_s(block of t) / m_s),   CMI_s(i) = KL(A_s(i) || B_s(i - 1))  (past-only, nats)

with m_s the scale's mean CMI over training traces (stored with the CMI reconstruction weights, obs_cmi_weights).
The student (the checkpoint obs_cmi_weights uses) runs causally over the 10 s before the window and the window, the
same past the label-check windows have (training pieces at the start of a trace have only their crop offset, < 5 s).
Each channel is then demeaned and scaled to unit energy over the window, as RECOVAR does with waveforms.

Outputs:
- <cache>_cmiinputs.hdf5 beside the RECOVAR cache: data/x/chunk{c}/{b} (256, 3000, 10) float16 and data/y as in the
  cache, for RunConfig(inputs="cmi", channels=10);
- data/obs_alaska/label_cmi_inputs_{dev,test}.npy (n, 3000, 10) float16, in the label windows' order, for
  obs_label_check.

    python -m experiment_scripts.obs.obs_cmi_inputs --freqmin 5
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("RECOVAR_SETTINGS", str(Path(__file__).resolve().parents[2] / "data" / "recovar_runs" / "settings_workstation.json"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402

from recovar_picker import model as ms  # noqa: E402
from train_test_environment.picker.train import model_path  # noqa: E402
from data_preparation.obs.obs_traces import CHUNK_N, CHUNKS, OBS, read_trace  # noqa: E402
from recovar_picker.inputs import causal_preprocess  # noqa: E402
from .obs_cmi_weights import ARCH, HEAD  # noqa: E402
from train_test_environment.picker.obs_data import MODE, SPAN  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
LABELS = HERE / "data" / "obs_alaska"
SR = 100
HISTORY = 10 * SR
WINDOW = 3000
SEG = 4096                      # history + window (4000), padded at the end to a multiple of 512
BATCH = 128


def cmi_channels(model, m_s):
    """tf function: student input (n, SEG, 3) -> (n, SEG, n_scales) log(1 + CMI_s / m_s), block CMI on its samples."""
    scales = ms.scales_of(ARCH)
    n = len(scales)

    @tf.function(reduce_retracing=True)
    def f(x):
        outs = model(x, training=False)
        chans = []
        for k, s in enumerate(scales):
            a, b = outs[k][:, 1:], outs[n + k][:, :-1]
            sa = ms.SIG_MIN + tf.nn.softplus(a[..., 1::2])
            sb = ms.SIG_MIN + tf.nn.softplus(b[..., 1::2])
            kl = tf.reduce_sum(tf.math.log(sb / sa) + (sa ** 2 + (a[..., 0::2] - b[..., 0::2]) ** 2) / (2 * sb ** 2)
                               - 0.5, axis=-1)
            c = tf.concat([tf.zeros_like(kl[:, :1]), tf.maximum(kl, 0.0)], axis=1)
            chans.append(tf.math.log1p(tf.repeat(c, s, axis=1) / float(m_s[k])))
        return tf.stack(chans, axis=-1)
    return f


def windows_from_segments(f, segs, offsets):
    """Preprocessed student inputs (n, <= SEG, 3) as a list and each window's start in its segment -> (n, WINDOW, 10)
    float16, demeaned and unit-energy per channel."""
    x = np.zeros((len(segs), SEG, 3), np.float32)
    for i, s in enumerate(segs):
        x[i, :len(s)] = s
    c = f(tf.constant(x)).numpy()
    w = np.stack([c[i, o:o + WINDOW] for i, o in enumerate(offsets)]).astype(np.float64)
    w -= w.mean(axis=1, keepdims=True)
    w /= 1e-37 + np.sqrt((w ** 2).sum(axis=1, keepdims=True))
    return w.astype(np.float16)


def load_student(weights_file):
    model = ms.build_model(ARCH, HEAD)
    model.load_weights(str(model_path(MODE, HEAD, SPAN, ARCH)))
    with h5py.File(weights_file) as f:
        m_s = np.array(list(json.loads(f.attrs["scale_means"]).values()), np.float64)
    return model, m_s


def label_inputs(f):
    for split in ("dev", "test"):
        with h5py.File(LABELS / f"label_windows_{split}.hdf5") as h:
            assert h.attrs["components"] == "Z12H" and h.attrs["history_s"] * SR == HISTORY
            x = h["x"][:, :HISTORY + WINDOW, :3]
        out = np.zeros((len(x), WINDOW, 10), np.float16)
        for a in range(0, len(x), BATCH):
            segs = [causal_preprocess(s.astype(np.float64), MODE) for s in x[a:a + BATCH]]
            out[a:a + BATCH] = windows_from_segments(f, segs, [HISTORY] * len(segs))
        np.save(LABELS / f"label_cmi_inputs_{split}.npy", out)
        print(f"{split}: {len(out)} label windows", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="OBS_ALASKA")
    ap.add_argument("--freqmin", type=float, default=5.0)
    ap.add_argument("--freqmax", type=float, default=20.0)
    ap.add_argument("--labels-only", action="store_true")
    args = ap.parse_args()
    from train_test_environment.detector import DataConfig
    from train_test_environment.detector.data import Dataset, inputs_path, weights_path

    t0 = time.time()
    ds = Dataset(args.dataset, DataConfig(freqmin=args.freqmin, freqmax=args.freqmax))
    model, m_s = load_student(weights_path(ds.cache_path, "cmi"))
    f = cmi_channels(model, m_s)
    label_inputs(f)
    print(f"label windows done ({time.time() - t0:.0f} s)", flush=True)
    if args.labels_only:
        return

    rows = pd.read_csv(ds.cache_path.with_suffix(".csv"))
    rows["global"] = rows.trace_name.str.slice(2, 8).astype(int)
    rows["w0"] = np.round(rows.piece_start_s * SR).astype(int) + rows.crop_offset.astype(int)

    # Raw Z12 of every trace used, read once in file order.
    allm = pd.concat([pd.read_csv(OBS / f"metadata{c}.csv", usecols=["trace_name", "trace_component_order"],
                                  low_memory=False).assign(chunk=c) for c in CHUNKS], ignore_index=True)
    traces = np.array(sorted(set(rows["global"])))
    slot = {int(i): k for k, i in enumerate(traces)}
    raw = np.zeros((len(traces), CHUNK_N, 3), np.float32)
    files = {}
    for k, i in enumerate(traces):
        r = allm.iloc[i]
        if r.chunk not in files:
            files[r.chunk] = h5py.File(OBS / f"waveforms{r.chunk}.hdf5", "r")
        t = read_trace(files, r.chunk, r.trace_name, r.trace_component_order)
        raw[k, :len(t)] = t
        if k % 5000 == 0:
            print(f"  read {k}/{len(traces)} traces ({time.time() - t0:.0f} s)", flush=True)
    print(f"read {len(traces)} traces ({time.time() - t0:.0f} s)", flush=True)

    out = inputs_path(ds.cache_path, "cmi")
    tmp = out.with_name(out.name + ".tmp")
    bs = ds.config.batch_size
    with h5py.File(tmp, "w") as h:
        h.attrs["cache"] = ds.cache_path.name
        h.attrs["channels"] = 10
        for c, chunk in enumerate(ds.chunks):
            g = rows[rows.chunk_idx == c].reset_index(drop=True)
            assert (g.trace_name.to_numpy()[:len(chunk)] == chunk.trace_name.to_numpy()).all()
            for b in range(len(chunk) // bs):
                r = g.iloc[b * bs:(b + 1) * bs]
                lo = np.maximum(r.w0.to_numpy() - HISTORY, 0)
                segs = [causal_preprocess(raw[slot[i], a:w + WINDOW].astype(np.float64), MODE)
                        for i, a, w in zip(r["global"], lo, r.w0)]
                h.create_dataset(f"data/x/chunk{c}/{b}", data=windows_from_segments(f, segs, r.w0.to_numpy() - lo))
                h.create_dataset(f"data/y/chunk{c}/{b}", data=ds.cache[f"data/y/chunk{c}/{b}"][()])
            print(f"  chunk {c}: {len(chunk) // bs} batches ({time.time() - t0:.0f} s)", flush=True)
    os.replace(tmp, out)
    print(f"-> {out} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
