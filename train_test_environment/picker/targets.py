"""
Builds what the student learns to forecast on the INGV 2024 training set, per station in the layout of its stream (each
stretch CHUNK_N samples apart, NaN where undefined). The OBS set's targets are built with the set (obs_data).

    python -m train_test_environment.picker.targets kl          # recovar_picker.kl_targets, --head klf_gauss
    python -m train_test_environment.picker.targets spectrum    # recovar_picker.spectrum_targets, --head spectrum_gauss
"""
import argparse
import json
import time
from multiprocessing import Pool

import recovar_picker  # noqa: F401  (keeps BLAS on one thread; must come before numpy)
import numpy as np
import pandas as pd

from data_preparation.ingv.build_ingv_continuous import CACHE, CHUNK_N, chunk_array
from recovar_picker.kl_targets import AHEAD, LEFT, RIGHT, forecast_target
from recovar_picker.spectrum_targets import DILATIONS, DIM, EPS, HORIZON_S, K, LAGS, stretch_targets
from .data import data_paths

FOLDERS = {"klf_gauss": "klf_targets", "spectrum_gauss": "spectrum_targets"}      # head -> folder of its targets


def target_dir(head, mode="highpass_floor", span="ingv2024"):
    return data_paths(mode, span)[0] / FOLDERS[head]


def _kl_station(args):
    net, sta, starts, out = args
    y = np.full(len(starts) * CHUNK_N, np.nan, np.float32)
    for c, start in enumerate(starts):
        raw = chunk_array(net, sta, start)
        if raw is None:
            continue
        gap = np.isnan(raw).any(axis=1)
        edges = np.flatnonzero(np.diff(np.concatenate([[1], gap.astype(int), [1]])))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a >= 2 * (LEFT + RIGHT + AHEAD):
                y[c * CHUNK_N + a:c * CHUNK_N + b] = forecast_target(raw[a:b])
    np.save(out / f"{net}.{sta}.npy", y)
    return f"{net}.{sta}", len(starts), float(np.nanmedian(y)), float(np.nanpercentile(y, 99))


def build_kl(mode="highpass_floor", span="ingv2024", processes=12):
    out = target_dir("klf_gauss", mode, span)
    out.mkdir(exist_ok=True)
    chunks = pd.read_csv(CACHE / "chunks.csv", keep_default_na=False)
    # the same station order and stretch order as data.build_ingv2024
    jobs = [(net, sta, list(g["start"]), out) for (net, sta), g in chunks.groupby(["network", "station"], sort=False)]
    t0 = time.time()
    with Pool(processes) as pool:
        for key, n, med, p99 in pool.imap_unordered(_kl_station, jobs):
            print(f"  {key}: {n} stretches, target median {med:.3f}, 99th percentile {p99:.3f} ({time.time() - t0:.0f} s)",
                  flush=True)
    d = data_paths(mode, span)[0]
    for net, sta, starts, _ in jobs:                    # same length as the student's stream
        assert len(np.load(d / f"{net}.{sta}.npy", mmap_mode="r")) == len(np.load(out / f"{net}.{sta}.npy", mmap_mode="r"))


def _spectrum_chunk(job):
    path, c, chunk_n = job
    x = np.load(path, mmap_mode="r")
    return stretch_targets(np.asarray(x[c * chunk_n:(c + 1) * chunk_n]))


def build_spectrum(mode="highpass_floor", span="ingv2024", processes=20):
    d = data_paths(mode, span)[0]
    out = target_dir("spectrum_gauss", mode, span)
    out.mkdir(exist_ok=True)
    chunks = pd.read_csv(CACHE / "chunks.csv", keep_default_na=False)
    stations = [(f"{net}.{sta}", g["part"].to_numpy()) for (net, sta), g in chunks.groupby(["network", "station"], sort=False)]
    t0 = time.time()
    with Pool(processes) as pool:
        jobs = [(d / f"{key}.npy", c, CHUNK_N) for key, parts in stations for c in np.flatnonzero(parts == "train")[::10]]
        train = np.concatenate([y[::7] for y in pool.map(_spectrum_chunk, jobs, chunksize=2)])
        train = train[np.isfinite(train).all(axis=1)]
        mean, std = train.mean(axis=0), train.std(axis=0)
        (out / "stats.json").write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist(), "dilations": DILATIONS,
                                                    "lags": LAGS, "horizon_s": HORIZON_S, "eps": EPS, "n": int(len(train))}))
        print(f"stats from {len(train)} rows of {len(jobs)} training chunks ({time.time() - t0:.0f} s)", flush=True)
        for key, parts in stations:
            x = np.load(d / f"{key}.npy", mmap_mode="r")
            y = np.full((len(x), DIM), np.nan, np.float16)
            res = pool.map(_spectrum_chunk, [(d / f"{key}.npy", c, CHUNK_N) for c in range(len(x) // CHUNK_N)], chunksize=2)
            for c, r in enumerate(res):
                y[c * CHUNK_N:(c + 1) * CHUNK_N] = ((r - mean) / std).astype(np.float16)
            np.save(out / f"{key}.npy", y)
            print(f"  {key}: {np.isfinite(y[:, 0]).mean():.1%} defined ({time.time() - t0:.0f} s)", flush=True)
    print("log10 eigenvalue mean per dilation (largest ... smallest):")
    for j, dl in enumerate(DILATIONS):
        print(f"  d={dl:>2}", np.round(mean[j * K:(j + 1) * K], 2).tolist(), "std", np.round(std[j * K:(j + 1) * K], 2).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=("kl", "spectrum"))
    parser.add_argument("--processes", type=int, default=12)
    args = parser.parse_args()
    {"kl": build_kl, "spectrum": build_spectrum}[args.target](processes=args.processes)
