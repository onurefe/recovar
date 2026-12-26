"""
Training data for the covariance-spectrum student (train_test_environment.picker.train --head spectrum_gauss) on the Alaska OBS
traces (user, 2026-12-22): the student is to mark where an earthquake is going on, so that its belief can weight
RECOVAR's reconstruction loss there (the KL statistic marked only the arrivals).

Traces: the SeisBench OBS Alaska chunks 201805-201908 (build_obs_alaska.CHUNKS), 150 s each (P at 45 s), components
Z, 1, 2; the train split for training, the dev split for validation (part "val"). Each station's stream is its traces
one after another, CHUNK_N = 15000 samples apart (the layout of build_ingv_continuous), so a window never leaves its
trace.

Input mode highpass5_floor (recovar_picker.inputs): as the INGV student's highpass_floor, but with a 5 Hz causal high-pass,
the band where RECOVAR works on OBS (below 5 Hz the ocean noise dominates). The spectrum targets
(spectrum_targets.stretch_targets: log10 eigenvalues of the next 10 s lagged covariance, dilations 1-16, low-passed at
20 Hz) are computed per trace, standardized with the mean and std of a sample of the training part (stats.json).

Windows (windows.csv): the arch shared10 window (6144 samples + 512 lead) on a 20 s grid with a random offset each,
starting after 30 s of warm-up (noise floor) plus the lead, inside the trace.

    python -m train_test_environment.picker.obs_data [--workers 12]
    python -m train_test_environment.picker.obs_data --mode bandpass1_20_floor --lead 1024   # for --arch shared11 (2026-12-23)
"""
import argparse
import json
import os
import time
import zlib
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data_preparation.obs.obs_traces import CHUNK_N, OBS, read_trace, trace_table  # noqa: E402
from recovar_picker.inputs import causal_preprocess  # noqa: E402
from recovar_picker.spectrum_targets import DIM, stretch_targets  # noqa: E402
from .data import data_paths  # noqa: E402

MODE, SPAN = "highpass5_floor", "obs_alaska"
LEAD, W = 512, 6144                       # recovar_picker.model shared10
WARM, STRIDE = 3000, 2000
SEED = 0


def _station(job):
    key, traces, out_dir, mode, lead = job
    files = {}
    rng = np.random.default_rng(zlib.crc32(key.encode()) + SEED)
    stream = np.zeros((len(traces) * CHUNK_N, 3), np.float32)
    y = np.lib.format.open_memmap(out_dir / "spectrum_targets" / f"{key}.npy", mode="w+", dtype=np.float16,
                                  shape=(len(traces) * CHUNK_N, DIM))
    windows = []
    for k, t in enumerate(traces.itertuples()):
        if t.chunk not in files:
            files[t.chunk] = h5py.File(OBS / f"waveforms{t.chunk}.hdf5", "r")
        raw = read_trace(files, t.chunk, t.trace_name, t.trace_component_order)
        a = k * CHUNK_N
        y[a:a + CHUNK_N] = np.nan
        if not np.isfinite(raw).all() or (raw.std(axis=0) == 0).any():
            continue
        s = causal_preprocess(raw, mode)
        stream[a:a + CHUNK_N] = s
        y[a:a + CHUNK_N] = stretch_targets(s).astype(np.float16)
        for g in range(WARM + lead, CHUNK_N - W + 1, STRIDE):
            st = g + int(rng.integers(0, STRIDE))
            if st + W <= CHUNK_N:
                windows.append({"station": key, "start": a + st,
                                "part": "train" if t.split == "train" else "val", "kind": "obs",
                                "chunk_start": t.trace_name, "p_sample": t.trace_p_arrival_sample})
    y.flush()
    np.save(out_dir / f"{key}.npy", stream)
    return key, len(traces), windows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mode", default=MODE, help="student input mode (recovar_picker.inputs), e.g. bandpass1_20_floor")
    ap.add_argument("--lead", type=int, default=LEAD, help="samples before each window: 512 (shared10), 1024 (shared11)")
    args = ap.parse_args()
    d, table = data_paths(args.mode, SPAN)
    (d / "spectrum_targets").mkdir(parents=True, exist_ok=True)
    m = trace_table()
    print(f"{len(m)} traces ({(m.split == 'train').sum()} train, {(m.split == 'dev').sum()} dev) "
          f"at {m.station_code.nunique()} stations", flush=True)
    jobs = [(f"XO.{sta}", g.reset_index(drop=True), d, args.mode, args.lead) for sta, g in m.groupby("station_code")]
    t0, rows = time.time(), []
    with Pool(args.workers) as pool:
        for key, n, w in pool.imap_unordered(_station, jobs):
            rows += w
            print(f"  {key}: {n} traces, {len(w)} windows ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows).sort_values(["station", "start"]).reset_index(drop=True)

    # Standardize the targets per number with a sample of the training part, as spectrum_targets.build.
    rng = np.random.default_rng(SEED)
    sample = []
    for key, g in df[df.part == "train"].groupby("station"):
        y = np.load(d / "spectrum_targets" / f"{key}.npy", mmap_mode="r")
        for st in rng.choice(g.start.to_numpy(), min(20, len(g)), replace=False):
            sample.append(np.asarray(y[st:st + W:50], np.float32))
    sample = np.concatenate(sample)
    sample = sample[np.isfinite(sample).all(axis=1)]
    mean, std = sample.mean(axis=0), sample.std(axis=0)
    (d / "spectrum_targets" / "stats.json").write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist(),
                                                                   "n": int(len(sample)), "mode": args.mode}))
    for key in df.station.unique():
        y = np.load(d / "spectrum_targets" / f"{key}.npy", mmap_mode="r+")
        for a in range(0, len(y), 50 * CHUNK_N):
            y[a:a + 50 * CHUNK_N] = ((np.asarray(y[a:a + 50 * CHUNK_N], np.float32) - mean) / std).astype(np.float16)
        y.flush()
    df.to_csv(table, index=False)
    print(f"{len(df)} windows ({(df.part == 'train').sum()} train, {(df.part == 'val').sum()} val) -> {table}; "
          f"targets standardized from {len(sample)} rows ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
