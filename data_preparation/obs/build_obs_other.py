"""
Label-check windows from the non-Alaska deployments of the SeisBench OBS dataset (Bornstein et al. 2023, PickBlue;
chunk 000000), to test detectors chosen on Alaska on OBS data they never saw (user's request, 2026-12-23).

Same windows as build_obs_alaska, resampled to 100 Hz (SeisBench), Z, 1, 2, H in counts:
- event window: 30 s with the analyst P 3-12 s after its start;
- noise window: ends 4-5 s before the P (w0 = P - 35 ... P - 34 s);
each stored with 10 s of history and 2.5 s after. A trace takes part only if both windows fit, i.e. its P is at
least 45 s in (deployments with early P drop out), and it has Z, 1 and 2. A window is dropped when another event of
the dataset is due at the station within [w0 - 40, w0 + 35] s (its picks there, or its P and S predicted from the
hypocentre: 6.5 and 3.75 km/s, events within 800 km).

All splits are kept (column split, the dataset's own): nothing is tuned on these windows, so every one is a test
window for the CMI and STA/LTA; PickBlue trained on the train split, so it is compared on split == "test" only.

Output data/obs_other/label_windows_all.hdf5 + .csv (columns as build_obs_alaska, plus experiment and split).
Runs in the sbobs env:

    PYTHONNOUSERSITE=1 ~/anaconda3/envs/sbobs/bin/python -m data_preparation.obs.build_obs_other
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .build_obs_alaska import AFTER, GUARD, HISTORY, MAX_KM, VP, VS, WINDOW, has_z12, haversine_km

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "data" / "obs_other"
SR = 100.0
NOISE_END = (4.0, 5.0)              # s before the P
SEED = 0
# Label-check window sets of the OBS scripts (--set): data and results folder name, splits.
LABEL_SETS = {"alaska": ("obs_alaska", ("dev", "test")), "other": ("obs_other", ("all",)),
              "ingv": ("ingv_label", ("dev", "test"))}   # build_ingv_label: dev 2022, test 2023


def due_times(meta):
    """{station key: (sorted absolute times in s, their event ids)}: every pick at the station and the predicted P and
    S of every event within MAX_KM (build_obs_alaska.due_times with each trace's own sampling rate)."""
    t_start = pd.to_datetime(meta.trace_start_time, utc=True, format="mixed").astype("int64").values / 1e9
    events = meta.drop_duplicates("source_id")
    origin = pd.to_datetime(events.source_origin_time, utc=True, format="mixed").astype("int64").values / 1e9
    due = {}
    for sta, at in meta.groupby("station_key"):
        row = at.iloc[0]
        epi = haversine_km(row.station_latitude_deg, row.station_longitude_deg,
                           events.source_latitude_deg.values, events.source_longitude_deg.values)
        hypo = np.sqrt(epi ** 2 + np.nan_to_num(events.source_depth_km.values) ** 2)
        near = epi <= MAX_KM
        times = [origin[near] + hypo[near] / VP, origin[near] + hypo[near] / VS]
        ids = [events.source_id.values[near]] * 2
        rows = meta.index.get_indexer(at.index)
        for col in ("trace_p_arrival_sample", "trace_s_arrival_sample"):
            ok = at[col].notna().values
            times.append(t_start[rows[ok]] + at[col].values[ok] / at.trace_sampling_rate_hz.values[ok])
            ids.append(at.source_id.values[ok])
        times, ids = np.concatenate(times), np.concatenate(ids)
        order = np.argsort(times)
        due[sta] = (times[order], ids[order])
    return due, t_start


def main():
    import seisbench.data as sbd
    OUT.mkdir(parents=True, exist_ok=True)
    data = sbd.OBS(chunks=["000000"], component_order="Z12H", sampling_rate=SR)
    meta = data.metadata.copy()
    meta["station_key"] = meta.station_experiment.astype(str) + "." + meta.station_code.astype(str)
    due, t_start = due_times(meta)
    sr0 = meta.trace_sampling_rate_hz.values
    p_s = meta.trace_p_arrival_sample.values / sr0
    len_s = meta.trace_npts.values / sr0
    rng = np.random.default_rng(SEED)
    n_seg = int((HISTORY + WINDOW + AFTER) * SR)
    usable = (meta.trace_component_order.map(has_z12).values & ~np.isnan(p_s)
              & (p_s >= HISTORY + WINDOW + NOISE_END[1]) & (len_s - p_s >= WINDOW + AFTER))
    idx = np.where(usable)[0]
    print(f"{len(idx)} usable traces of {len(meta)}", flush=True)
    keep, segs, dropped = [], [], {"event": 0, "noise": 0}
    for n, i in enumerate(idx):
        row = meta.iloc[i]
        p = p_s[i]
        times, ids = due[row.station_key]
        x = None
        for label, w0 in (("event", p - rng.uniform(3.0, 12.0)),
                          ("noise", p - WINDOW - rng.uniform(*NOISE_END))):
            a = t_start[i] + w0
            inside = (times >= a + GUARD[0]) & (times <= a + GUARD[1])
            if (ids[inside] != row.source_id).any():
                dropped[label] += 1
                continue
            lo = int(round((w0 - HISTORY) * SR))
            if lo < 0:
                dropped[label] += 1
                continue
            if x is None:
                x = data.get_waveforms(int(i)).T.astype(np.float32)          # (samples at 100 Hz, Z12H)
            seg = x[lo:lo + n_seg]
            if len(seg) < n_seg or (seg[:, :3].std(axis=0) == 0).any() or not np.isfinite(seg).all():
                dropped[label] += 1
                continue
            segs.append(seg)
            epi = haversine_km(row.station_latitude_deg, row.station_longitude_deg,
                               row.source_latitude_deg, row.source_longitude_deg)
            keep.append({"label": label, "trace": int(i), "experiment": row.station_experiment,
                         "station": row.station_key, "split": row.split, "source_id": row.source_id,
                         "ML": row.source_magnitude, "magnitude_type": row.source_magnitude_type,
                         "depth_km": row.source_depth_km, "epicentral_km": epi,
                         "has_H": "H" in row.trace_component_order, "original_sr": sr0[i],
                         "w0_s": w0, "p_in_window_s": p - w0 if label == "event" else np.nan})
        if n % 1000 == 0:
            print(f"  {n}/{len(idx)} traces", flush=True)
    with h5py.File(OUT / "label_windows_all.hdf5", "w") as h5:
        h5.attrs["sampling_rate"] = SR
        h5.attrs["history_s"], h5.attrs["window_s"], h5.attrs["after_s"] = HISTORY, WINDOW, AFTER
        h5.attrs["components"] = "Z12H"
        h5.create_dataset("x", data=np.stack(segs))
    df = pd.DataFrame(keep)
    df.to_csv(OUT / "label_windows_all.csv", index=False)
    print(f"{(df.label == 'event').sum()} event and {(df.label == 'noise').sum()} noise windows; dropped {dropped}")
    print(df.groupby(["experiment", "label"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
