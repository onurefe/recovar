"""
INGV land label-check windows in the OBS label-window format (build_obs_alaska), to test the student-CMI detector
on land (user's request, 2026-12-23): dev = the 2022 set (ingv2022_60ev), test = the 2023 set (ingv2023_150ev),
both from build_ingv_dataset: per event and station a 60 s "eq" trace with the analyst P 15-35 s in and a 60 s "no"
trace from minutes before the origin, each stored with 10 s of padding on both sides (80 s, E, N, Z, 100 Hz, counts).

- event window: from the eq trace, 30 s with the P 3-12 s after its start;
- noise window: from the no trace of the same event and station, a random 30 s;
each stored with 10 s of history and 2.5 s after, as Z, N, E, zeros in the Z12H layout (Z, 1, 2, H) the OBS scripts
read. Choices (score forms, STA/LTA settings) on dev, report on test.

    python -m data_preparation.ingv.build_ingv_label
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]
INGV = HERE / "data"  # build_ingv_dataset
OUT = HERE / "data" / "ingv_label"
SOURCES = {"dev": "ingv2022_60ev", "test": "ingv2023_150ev"}
SR = 100.0
HISTORY, WINDOW, AFTER = 10.0, 30.0, 2.5
SEED = 0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    n_seg = int((HISTORY + WINDOW + AFTER) * SR)
    for split, name in SOURCES.items():
        meta = pd.read_csv(INGV / f"{name}.csv")
        with h5py.File(INGV / f"{name}.hdf5") as f:
            assert f.attrs["channels"] == "ENZ" and f.attrs["sampling_rate"] == SR
            pad, wav = int(f.attrs["pad_samples"]), f["waveforms"][:]
        total = wav.shape[1] / SR
        keep, segs = [], []
        for i, row in meta.iterrows():
            if row.label == "eq":
                if np.isnan(row.p_arrival_sample):
                    continue
                p = (row.p_arrival_sample + pad) / SR
                w0 = p - rng.uniform(3.0, 12.0)
            else:
                w0 = rng.uniform(HISTORY, total - WINDOW - AFTER)
            lo = int(round((w0 - HISTORY) * SR))
            seg = wav[i, lo:lo + n_seg]
            if lo < 0 or len(seg) < n_seg or (seg.std(axis=0) == 0).any() or not np.isfinite(seg).all():
                continue
            segs.append(np.concatenate([seg[:, ::-1], np.zeros((n_seg, 1), seg.dtype)], axis=1))   # Z, N, E, 0
            keep.append({"label": "event" if row.label == "eq" else "noise", "trace": int(i),
                         "station": f"{row.network}.{row.station}", "source_id": row.event_id,
                         "ML": row.magnitude, "magnitude_type": row.magnitude_type, "depth_km": row.event_depth_km,
                         "epicentral_km": row.distance_deg * 111.19, "has_H": False,
                         "w0_s": w0, "p_in_window_s": p - w0 if row.label == "eq" else np.nan})
        with h5py.File(OUT / f"label_windows_{split}.hdf5", "w") as h5:
            h5.attrs["sampling_rate"] = SR
            h5.attrs["history_s"], h5.attrs["window_s"], h5.attrs["after_s"] = HISTORY, WINDOW, AFTER
            h5.attrs["components"] = "Z12H"
            h5.attrs["source"] = name
            h5.create_dataset("x", data=np.stack(segs).astype(np.float32))
        df = pd.DataFrame(keep)
        df.to_csv(OUT / f"label_windows_{split}.csv", index=False)
        print(f"{split} ({name}): {(df.label == 'event').sum()} event and {(df.label == 'noise').sum()} noise windows, "
              f"{df.station.nunique()} stations, {df.source_id.nunique()} events")


if __name__ == "__main__":
    main()
