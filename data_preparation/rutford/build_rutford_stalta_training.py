"""
Event-rich training windows for RECOVAR at Rutford, selected by STA/LTA on the training days
(build_rutford_continuous TRAIN_DAYS, never the test days).

The random windows of build_rutford_training hold a catalogued icequake in only about 1 in 7
cases and a clearly visible one in about 1 in 25. Here, per station-day:
  - the N_EVENTS strongest STA/LTA triggers (centred STA/LTA on the vertical channel, 10-200 Hz,
    0.01/0.25 s, as in rutford_curve_check; local maxima at least 1 s apart), each in a 5 s
    window with the trigger at a random 0.5-4.5 s, stored as "earthquake_local" with the trigger
    as p_arrival_sample so that the 3 s model crop keeps it 0.5 s or more from its edges;
  - N_RANDOM random windows, stored as "noise" as before (about 1 in 7 of them holds an event).
No threshold: the strongest triggers of each station-day are taken, whatever their level. No
catalogue and no analyst label is used; training never reads the categories, they only place
the crop.

Same layout as build_rutford_training; registered as RUTFORD_STALTA.

--seconds 8 stores 8 s windows instead (trigger at a random 0.5-7.5 s), for the 6 s (6000-sample)
models; registered as RUTFORD_STALTA_8S, in its own folder.

--stations 3 stores each window with the components of the station's 2 nearest neighbours next to
its own (9 channels: E, N, Z of the station, then of the nearest, then of the second nearest;
rutford_stations), cut at the same times. Triggers still come from the station's own vertical;
windows with a gap at any of the stations are left out. Registered as RUTFORD_STALTA_3STA.

    python -m data_preparation.rutford.build_rutford_stalta_training [--seconds 8] [--stations 3]
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("RECOVAR_SETTINGS", str(Path(__file__).resolve().parents[2] / "data" / "recovar_runs" / "settings_workstation.json"))

import h5py
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from data_preparation.settings import SETTINGS_PATH  # noqa: E402
from .build_rutford_continuous import OUT as CONTINUOUS, TRAIN_DAYS
from .build_rutford_training import SR, TRACE_SAMPLES as DEFAULT_TRACE_SAMPLES, station_arrays
from data_preparation.sta_lta import centred_sta_lta
from .rutford_stations import group, stacked

NAME = "RUTFORD_STALTA"
N_EVENTS = 1500
N_RANDOM = 1500
SEED = 0
MIN_SEPARATION = int(1.0 * SR)
DATA = CONTINUOUS.parent / "rutford_training_stalta"


def triggers(z, gap, n, trace_samples=DEFAULT_TRACE_SAMPLES):
    """Sample indices and heights of the n strongest STA/LTA maxima, at least 1 s apart, away from gaps."""
    sos = butter(4, [10, 200], btype="band", fs=SR, output="sos")
    r = centred_sta_lta(sosfiltfilt(sos, z - z.mean()), 11, 251)
    bad = np.concatenate([[0], np.cumsum(gap)])
    height = np.percentile(r[::97], 99.0)
    while True:
        idx, props = find_peaks(r, height=height, distance=MIN_SEPARATION)
        lo, hi = np.maximum(idx - trace_samples, 0), np.minimum(idx + trace_samples, len(r))
        ok = (bad[hi] - bad[lo]) == 0
        idx, h = idx[ok], props["peak_heights"][ok]
        if len(idx) >= n or height < 1.0:
            break
        height /= 2
    top = np.argsort(-h)[:n]
    return idx[top], h[top]


def main(seconds=DEFAULT_TRACE_SAMPLES / SR, n_stations=1):
    TRACE_SAMPLES = int(round(seconds * SR))
    name, folder = NAME, DATA
    if TRACE_SAMPLES != DEFAULT_TRACE_SAMPLES:
        name, folder = f"{name}_{seconds:g}S", folder.parent / f"{folder.name}_{seconds:g}s"
    if n_stations > 1:
        name, folder = f"{name}_{n_stations}STA", folder.parent / f"{folder.name}_{n_stations}sta"
    rng = np.random.default_rng(SEED)
    folder.mkdir(parents=True, exist_ok=True)
    h5_path, csv_path = folder / f"{name}_waveforms.hdf5", folder / f"{name}_metadata.csv"
    rows, levels = [], []
    with h5py.File(h5_path, "w") as h5:
        h5.attrs["sampling_rate"] = SR
        data = h5.create_group("data")
        for day in TRAIN_DAYS:
            for path in sorted((CONTINUOUS / day).glob("*.mseed")):
                sta = path.stem
                stations = group(day, sta, n_stations)
                if stations is None or len(stations) < n_stations:
                    print(f"{day} {sta}: skipped (channels or rate don't match)")
                    continue
                t0, raw, gap = stacked(day, stations)
                trig, h = triggers(raw[:, 2].astype(np.float64), gap, N_EVENTS, TRACE_SAMPLES)
                levels.append(h.min())

                def add(name, start, category, p):
                    w = raw[start:start + TRACE_SAMPLES].astype(np.int32)
                    if (w.std(axis=0) == 0).any():
                        return
                    data.create_dataset(name, data=w)
                    rows.append({"trace_name": name, "trace_category": category, "source_id": name,
                                 "network_code": "9B", "receiver_code": sta, "stations": " ".join(stations),
                                 "trace_start_time": str(t0 + start / SR),
                                 "p_arrival_sample": p, "s_arrival_sample": np.nan})

                n_ev = 0
                for k, t in enumerate(trig):
                    p = int(rng.integers(int(0.5 * SR), TRACE_SAMPLES - int(0.5 * SR)))
                    start = t - p
                    if start < 0 or start + TRACE_SAMPLES > len(raw) or gap[start:start + TRACE_SAMPLES].any():
                        continue
                    add(f"{sta}.{day}.ev{k:05d}", start, "earthquake_local", p)
                    n_ev += 1

                bad = np.concatenate([[0], np.cumsum(gap)])
                starts = np.arange(0, len(raw) - TRACE_SAMPLES)
                ok = starts[(bad[starts + TRACE_SAMPLES] - bad[starts]) == 0]
                for k, s in enumerate(np.sort(rng.choice(ok, N_RANDOM, replace=False))):
                    add(f"{sta}.{day}.rn{k:05d}", int(s), "noise", np.nan)
                print(f"{day} {sta}: {n_ev} trigger windows (weakest trigger STA/LTA {h.min():.0f}), "
                      f"{N_RANDOM} random ({len(rows)} in all)", flush=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    settings.setdefault("CUSTOM_DATASETS", {})[name] = {"metadata": str(csv_path), "waveforms": str(h5_path)}
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=4)
        f.write("\n")
    print(f"{len(rows)} windows; weakest trigger level per station-day: median {np.median(levels):.0f}; "
          f"registered {name} in {SETTINGS_PATH}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=DEFAULT_TRACE_SAMPLES / SR, help="window length stored")
    parser.add_argument("--stations", type=int, default=1, help="the station and its nearest neighbours, side by side")
    args = parser.parse_args()
    main(args.seconds, args.stations)
