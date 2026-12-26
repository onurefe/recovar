"""
Per-sample reconstruction weights for RECOVAR training (user's idea, 2026-12-22): the autoencoders' L2
reconstruction error is weighted by how much the signal statistics change at each sample, so that the
members spend their capacity on onsets rather than on stationary ocean noise. The weight is the classical
multi-scale KL statistic itself (no floor, no 1 + w; user's choice):

    c(t) = mean over the three components of M(t),   M = kl_targets.sliding_kl
           (KL(right || left) of 4-lag Gaussians, dilations 1-16, LEFT 3.5 s, RIGHT 0.5 s, split at t),

computed on the cached model input itself (band-passed, cropped, normalized), so it is aligned sample by
sample. M is undefined for the first ~4 s (LEFT + lag span) and the last 0.5 s. At the start, M with a 1 s
left side fills in; the rest of each edge takes the nearest defined value.

The trainer normalizes c (RunConfig.recon_weights):
  kl_global  w = c / (mean of c over the training part)   -> windows with strong changes weigh more overall;
  kl_local   w = c / (mean of c over the window)          -> every window weighs the same, only redistributed.

Writes <cache>_klweights.hdf5 next to the preprocessed cache, with data/w/chunk{c}/{b} of shape (batch, 3000)
in the cache's batch layout and the attribute train_mean.

    python -m experiment_scripts.obs.obs_kl_weights --freqmin 5 [--processes 12]
"""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("RECOVAR_SETTINGS", str(Path(__file__).resolve().parents[2] / "data" / "recovar_runs" / "settings_workstation.json"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from recovar_picker.kl_targets import sliding_kl  # noqa: E402

SHORT_LEFT = 100        # samples of left side for the window start
HEAD = 600              # samples the short version is computed on


def window_weight(x):
    """x (timesteps, channels) -> c (timesteps,): the mean over channels of M, edges filled."""
    out = []
    for ch in range(x.shape[1]):
        m = sliding_kl(x[:, ch])
        short = sliding_kl(x[:HEAD, ch], left=SHORT_LEFT)
        head = np.isnan(m[:HEAD]) & ~np.isnan(short)
        m[:HEAD][head] = short[head]
        ok = np.flatnonzero(~np.isnan(m))
        m[:ok[0]] = m[ok[0]]
        m[ok[-1] + 1:] = m[ok[-1]]
        out.append(m)
    return np.mean(out, axis=0).astype(np.float32)


def _batch(args):
    path, chunk, batch = args
    with h5py.File(path, "r") as f:
        x = f[f"data/x/chunk{chunk}/{batch}"][()]
    return chunk, batch, np.stack([window_weight(w) for w in x])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="OBS_ALASKA")
    parser.add_argument("--freqmin", type=float, default=1.0)
    parser.add_argument("--freqmax", type=float, default=20.0)
    parser.add_argument("--processes", type=int, default=12)
    args = parser.parse_args()

    from train_test_environment.detector import DataConfig
    from train_test_environment.detector.data import Dataset, weights_path
    ds = Dataset(args.dataset, DataConfig(freqmin=args.freqmin, freqmax=args.freqmax))
    out = weights_path(ds.cache_path, "kl")
    tmp = out.with_name(out.name + ".tmp")
    jobs = [(str(ds.cache_path), c, b) for c in range(len(ds.chunks))
            for b in range(len(ds.chunks[c]) // ds.config.batch_size)]
    train_chunks = set(ds.chunk_ids(0, "train"))
    total, count = 0.0, 0
    with h5py.File(tmp, "w") as f, Pool(args.processes) as pool:
        f.attrs["cache"] = ds.cache_path.name
        for i, (c, b, w) in enumerate(pool.imap_unordered(_batch, jobs)):
            f.create_dataset(f"data/w/chunk{c}/{b}", data=w)
            if c in train_chunks:
                total += float(w.sum(dtype=np.float64))
                count += w.size
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} batches", flush=True)
        f.attrs["train_mean"] = total / count
    os.replace(tmp, out)
    print(f"-> {out}, train mean {total / count:.4f}", flush=True)


if __name__ == "__main__":
    main()
