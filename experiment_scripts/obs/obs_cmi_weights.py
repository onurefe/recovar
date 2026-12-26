"""
Per-sample reconstruction weights for RECOVAR training from the OBS covariance-spectrum student's CMI (user's choice,
2026-12-22: the CMI, not the belief level, which says no more than the covariance matrices themselves).

Student: train_test_environment.picker.train --head spectrum_gauss --arch shared10 --span obs_alaska --input highpass5_floor (best-val
checkpoint), run once over every 150 s training trace from its start (causal; the student stream of train_test_environment.picker.obs_data,
zero-padded to a multiple of 512 at the end, which no earlier output sees; traces train_test_environment.picker.obs_data skipped for
having 14998-15001 samples are preprocessed here the same way).

    CMI_s(i) = KL(A_s(i) || B_s(i - 1))   past-only, in nats, at scale s (0.01 ... 5.12 s): the information block i
                                         carries about the next 10 s spectrum; assigned to the samples of block i
                                         (0 for each scale's first block).
    c(t)     = mean over the 10 scales of CMI_s(block of t) / m_s,  m_s = the mean of CMI_s over a sample of training
               traces (each scale counts alike; in raw nats the 5.12 s blocks would dominate).

c is then cut at each training piece's position in its trace (piece start + crop offset of the preprocessed cache)
and written to <cache>_cmiweights.hdf5 in the cache's batch layout (data.weights_path), as obs_kl_weights does;
RunConfig.recon_weights "cmi_local" divides it by its mean over each window.

    python -m experiment_scripts.obs.obs_cmi_weights --freqmin 5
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

from recovar_picker import model as ms  # noqa: E402
from train_test_environment.picker.train import model_path  # noqa: E402
from data_preparation.obs.obs_traces import CHUNK_N, CHUNKS, OBS, read_trace, trace_table  # noqa: E402
from train_test_environment.picker.obs_data import MODE, SPAN  # noqa: E402
from recovar_picker.inputs import causal_preprocess  # noqa: E402
from train_test_environment.picker.data import data_paths  # noqa: E402

ARCH, HEAD = "shared10", "spectrum_gauss"
PAD = -(-CHUNK_N // 512) * 512                 # 15360
SR = 100
BATCH = 32
N_SCALE_SAMPLE = 1500


def trace_positions():
    """Global SeisBench trace index (as in build_obs_alaska's piece names tr{i}) -> (station key, trace number in the
    station's student stream), the order train_test_environment.picker.obs_data used."""
    allm = pd.concat([pd.read_csv(OBS / f"metadata{c}.csv", usecols=["trace_name"], low_memory=False).assign(chunk=c)
                      for c in CHUNKS], ignore_index=True)
    m = trace_table()
    key = allm.chunk + "|" + allm.trace_name                  # bucket references repeat across chunk files
    assert key.is_unique
    glob = pd.Series(np.arange(len(allm)), index=key)
    m["global"] = glob.loc[m.chunk + "|" + m.trace_name].to_numpy()
    pos = {}
    for sta, g in m.groupby("station_code"):
        for k, i in enumerate(g["global"]):
            pos[int(i)] = (f"XO.{sta}", k)
    return pos


def block_cmi_fast(model, x, arch=ARCH):
    """block_cmi with the KL on the GPU (float32; within ~2e-4 of block_cmi). x (n, T, 3), T a multiple of the
    largest scale."""
    import tensorflow as tf
    scales = ms.scales_of(arch)
    outs = model(tf.constant(x, tf.float32), training=False)
    res = []
    for k, s in enumerate(scales):
        a, b = outs[k][:, 1:], outs[len(scales) + k][:, :-1]
        sa = ms.SIG_MIN + tf.nn.softplus(a[..., 1::2])
        sb = ms.SIG_MIN + tf.nn.softplus(b[..., 1::2])
        kl = tf.reduce_sum(tf.math.log(sb / sa) + (sa ** 2 + (a[..., 0::2] - b[..., 0::2]) ** 2) / (2 * sb ** 2) - 0.5,
                           axis=-1)
        res.append(np.concatenate([np.zeros((len(x), 1)), kl.numpy().astype(np.float64)], axis=1))
    return scales, res


def block_cmi(model, x, arch=ARCH):
    """x (n, PAD, 3) -> per scale (n, PAD // s) CMI of each block (0 for the first)."""
    outs = [np.asarray(o) for o in model.predict(x, batch_size=len(x), verbose=0)]
    scales = ms.scales_of(arch)
    A, B = outs[:len(scales)], outs[len(scales):2 * len(scales)]
    res = []
    for k, s in enumerate(scales):
        c = np.zeros(A[k].shape[:2], np.float64)
        c[:, 1:] = ms.diag_kl(A[k][:, 1:].astype(np.float64), B[k][:, :-1].astype(np.float64))
        res.append(c)
    return scales, res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="OBS_ALASKA")
    ap.add_argument("--freqmin", type=float, default=5.0)
    ap.add_argument("--freqmax", type=float, default=20.0)
    args = ap.parse_args()
    from train_test_environment.detector import DataConfig
    from train_test_environment.detector.data import Dataset, weights_path

    t0 = time.time()
    ds = Dataset(args.dataset, DataConfig(freqmin=args.freqmin, freqmax=args.freqmax))
    rows = pd.read_csv(ds.cache_path.with_suffix(".csv"))
    rows["global"] = rows.trace_name.str.slice(2, 8).astype(int)
    pos = trace_positions()
    # Traces not in the student streams (train_test_environment.picker.obs_data kept only exactly 15000 samples; these have 14998-15001)
    # are preprocessed here the same way, zero-padded at the end.
    allm = pd.concat([pd.read_csv(OBS / f"metadata{c}.csv", usecols=["trace_name", "trace_component_order"],
                                  low_memory=False).assign(chunk=c) for c in CHUNKS], ignore_index=True)
    print(f"{len(set(rows['global']) - set(pos))} training traces preprocessed here (not in the student streams)",
          flush=True)
    d = data_paths(MODE, SPAN)[0]
    streams, files = {}, {}

    def trace_input(i):
        x = np.zeros((PAD, 3), np.float32)
        if i in pos:
            key, k = pos[i]
            if key not in streams:
                streams[key] = np.load(d / f"{key}.npy", mmap_mode="r")
            x[:CHUNK_N] = streams[key][k * CHUNK_N:(k + 1) * CHUNK_N]
            return x
        r = allm.iloc[i]
        if r.chunk not in files:
            files[r.chunk] = h5py.File(OBS / f"waveforms{r.chunk}.hdf5", "r")
        raw = read_trace(files, r.chunk, r.trace_name, r.trace_component_order)
        x[:len(raw)] = causal_preprocess(raw, MODE)
        return x

    model = ms.build_model(ARCH, HEAD)
    model.load_weights(str(model_path(MODE, HEAD, SPAN, ARCH)))
    traces = np.array(sorted(set(rows["global"])))

    # Per-scale means of the CMI over a sample of training traces.
    rng = np.random.default_rng(0)
    sample = rng.choice(traces, min(N_SCALE_SAMPLE, len(traces)), replace=False)
    sums = None
    for a in range(0, len(sample), BATCH):
        scales, c = block_cmi(model, np.stack([trace_input(i) for i in sample[a:a + BATCH]]))
        part = np.array([x[:, :CHUNK_N // s].sum() for x, s in zip(c, scales)])
        cnt = np.array([x[:, :CHUNK_N // s].size for x, s in zip(c, scales)])
        sums = (part, cnt) if sums is None else (sums[0] + part, sums[1] + cnt)
    m_s = sums[0] / sums[1]
    print("mean CMI per block (nats) by scale:", dict(zip([s / SR for s in scales], np.round(m_s, 3))), flush=True)

    # The weight curve of every training trace.
    curves = {}
    for a in range(0, len(traces), BATCH):
        batch = traces[a:a + BATCH]
        scales, c = block_cmi(model, np.stack([trace_input(i) for i in batch]))
        w = np.mean([np.repeat(x, s, axis=1)[:, :CHUNK_N] / m for x, s, m in zip(c, scales, m_s)], axis=0)
        for i, wi in zip(batch, w):
            curves[int(i)] = wi.astype(np.float32)
        if (a // BATCH) % 100 == 0:
            print(f"  {a + len(batch)}/{len(traces)} traces ({time.time() - t0:.0f} s)", flush=True)

    # Cut at each piece's window, in the cache's batch layout.
    out = weights_path(ds.cache_path, "cmi")
    tmp = out.with_name(out.name + ".tmp")
    train_chunks = set(ds.chunk_ids(0, "train"))
    window, bs = ds.config.window, ds.config.batch_size
    total, count = 0.0, 0
    with h5py.File(tmp, "w") as f:
        f.attrs["cache"] = ds.cache_path.name
        f.attrs["scale_means"] = json.dumps(dict(zip([int(s) for s in scales], m_s.tolist())))
        for c, chunk in enumerate(ds.chunks):
            g = rows[rows.chunk_idx == c].reset_index(drop=True)
            assert (g.trace_name.to_numpy()[:len(chunk)] == chunk.trace_name.to_numpy()).all()
            for b in range(len(chunk) // bs):
                r = g.iloc[b * bs:(b + 1) * bs]
                lo = (np.round(r.piece_start_s.to_numpy() * SR).astype(int) + r.crop_offset.to_numpy().astype(int))
                w = np.stack([curves[i][a:a + window] for i, a in zip(r["global"], lo)])
                f.create_dataset(f"data/w/chunk{c}/{b}", data=w)
                if c in train_chunks:
                    total += float(w.sum(dtype=np.float64))
                    count += w.size
        f.attrs["train_mean"] = total / count
    os.replace(tmp, out)
    print(f"-> {out}, train mean {total / count:.4f} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
