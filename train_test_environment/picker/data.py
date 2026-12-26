"""
The student's training data: per station one preprocessed stream (its stretches one after another), and the 60 s
windows cut from it, listed in windows.csv.

  ingv2024    unlabeled 5 min stretches of 2024 at 60 INGV stations (data_preparation.ingv.build_ingv_continuous; the
              test set is 2023), November-December for validation; built here
  obs_alaska  built by obs_data

    python -m train_test_environment.picker.data       # build the INGV 2024 streams and windows
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation.ingv.build_ingv_continuous import CACHE, CHUNK_N, chunk_array
from recovar_picker.inputs import SR, causal_preprocess
from recovar_picker.model import W60

DATA = Path(__file__).resolve().parents[2] / "data"
WARM_S = 30.0                        # filter and noise-floor warm-up before every window
STRIDE_S = 20.0
LEAD = 512                           # samples kept free before each window
CONTEXT = 1500                       # samples kept free on each side of a window
SEED = 0


def data_paths(mode, span):
    """(folder of the station streams, window table) of a training set."""
    d = DATA / f"student_{span}_{mode}"
    return d, d / "windows.csv"


def stretch_windows(raw, mode, rng):
    """(n, 3) samples with NaN in gaps -> (preprocessed stream, window starts). Each gap-free stretch is
    preprocessed on its own; windows lie on a STRIDE_S grid with a random offset each, after WARM_S + LEAD of
    warm-up, with CONTEXT samples on both sides."""
    stride, warm = int(STRIDE_S * SR), int(WARM_S * SR)
    gap = np.isnan(raw).any(axis=1)
    stream = np.zeros(raw.shape, np.float32)
    edges = np.flatnonzero(np.diff(np.concatenate([[1], gap.astype(int), [1]])))
    starts = []
    for a, b in zip(edges[::2], edges[1::2]):                             # gap-free stretches [a, b)
        if b - a < warm + LEAD + W60 + 2 * CONTEXT:
            continue
        stream[a:b] = causal_preprocess(raw[a:b], mode)
        first = a + max(warm + LEAD, CONTEXT)
        for s in range(first, b - W60 - CONTEXT, stride):
            s += int(rng.integers(0, stride))
            if s + W60 + CONTEXT > b or s - CONTEXT < a:
                continue
            starts.append(s)
    return stream, starts


def build_ingv2024(mode="highpass_floor"):
    """INGV 2024: the preprocessed stream of every station (its stretches one after another, CHUNK_N samples apart)
    and the window table; a window never leaves its stretch."""
    d, table = data_paths(mode, "ingv2024")
    d.mkdir(parents=True, exist_ok=True)
    chunks = pd.read_csv(CACHE / "chunks.csv", keep_default_na=False)
    rng, rows = np.random.default_rng(SEED), []
    for (net, sta), g in chunks.groupby(["network", "station"], sort=False):
        t0, key, n = time.time(), f"{net}.{sta}", len(rows)
        stream = np.zeros((len(g) * CHUNK_N, 3), np.float32)
        for c, r in enumerate(g.itertuples()):
            raw = chunk_array(net, sta, r.start)
            if raw is None:                                               # no data on the server
                continue
            stream[c * CHUNK_N:(c + 1) * CHUNK_N], starts = stretch_windows(raw, mode, rng)
            rows += [{"station": key, "start": c * CHUNK_N + s, "part": r.part, "kind": r.kind, "chunk_start": r.start}
                     for s in starts]
        np.save(d / f"{key}.npy", stream)
        print(f"  {key}: {len(rows) - n} windows in {len(g)} stretches ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(table, index=False)


if __name__ == "__main__":
    build_ingv2024()
