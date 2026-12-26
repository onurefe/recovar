"""
The Alaska part of the SeisBench OBS dataset (Bornstein et al. 2023, PickBlue): the Alaska
Amphibious Community Seismic Experiment (network XO), May 2018 - Aug 2019, 100 Hz, 150 s traces
with the analyst P at 45 s. Only traces with all of Z, 1 and 2 are used; the hydrophone (H) is
kept for PickBlue where it exists (zeros otherwise).

Two outputs, under data/obs_alaska/:

1. Training set OBS_ALASKA, from the dataset's train split. Every trace is cut into four 35 s
   pieces starting at 0, 38, 76 and 114 s (the pre-P noise, P and S, coda, late coda), stored as
   noise-category traces without picks, so training crops a random 30 s window from each piece
   and reads no label. Registered in the workstation settings.

2. Label-check windows of the dev and test splits (label_windows_<split>.hdf5 + .csv), from
   traces with a P pick, at most one event and one noise window per trace:
   - event window: 30 s with the P 3-12 s after its start (w0 = 33-42 s into the trace);
   - noise window: w0 = 10-11 s, so it ends 4-5 s before the P.
   Each stores the trace from w0 - 10 s to w0 + 32.5 s (10 s of history for STA/LTA, 2.5 s after
   for the band-pass), Z, 1, 2, H in counts. A window is dropped when another event of the
   dataset (any month) is due at the station within [w0 - 40, w0 + 35] s: its pick at the
   station, or its P and S predicted from the hypocentre (6.5 and 3.75 km/s, straight rays,
   events within 800 km). So both classes hold one event at most, the event windows their own.

The dataset has no station coordinates for XO; they come from the EarthScope station service
(network XO, 2018-2019; data/obs_alaska/xo_stations.csv, one position per station).

Runs in the sbobs env (SeisBench 0.13):

    PYTHONNOUSERSITE=1 ~/anaconda3/envs/sbobs/bin/python -m data_preparation.obs.build_obs_alaska
"""
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / "data" / "obs_alaska"
STATIONS = OUT / "xo_stations.csv"
SETTINGS_PATH = HERE / "data" / "recovar_runs" / "settings_workstation.json"
NAME = "OBS_ALASKA"
SR = 100.0
CHUNKS = [f"{y}{m:02d}" for y, m in [(2018, m) for m in range(5, 13)] + [(2019, m) for m in range(1, 9)]]
PIECE_STARTS = (0.0, 38.0, 76.0, 114.0)
PIECE = 35.0
P_IN_TRACE = 45.0
HISTORY, AFTER, WINDOW = 10.0, 2.5, 30.0
GUARD = (-40.0, 35.0)
VP, VS, MAX_KM = 6.5, 3.75, 800.0
SEED = 0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def has_z12(order):
    return isinstance(order, str) and all(c in order for c in "Z12")


def due_times(meta):
    """{station: (sorted absolute times in s, their event ids)} of every arrival due there: the
    picks of every trace at the station, and the predicted P and S of every event within MAX_KM."""
    t_start = pd.to_datetime(meta.trace_start_time, utc=True, format="mixed").astype("int64").values / 1e9
    events = meta.drop_duplicates("source_id")
    origin = pd.to_datetime(events.source_origin_time, utc=True, format="mixed").astype("int64").values / 1e9
    due = {}
    for sta, at in meta.groupby("station_code"):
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
            times.append(t_start[rows[ok]] + at[col].values[ok] / SR)
            ids.append(at.source_id.values[ok])
        times, ids = np.concatenate(times), np.concatenate(ids)
        order = np.argsort(times)
        due[sta] = (times[order], ids[order])
    return due, t_start


def main():
    import seisbench.data as sbd
    OUT.mkdir(parents=True, exist_ok=True)
    data = sbd.OBS(chunks=CHUNKS, component_order="Z12H")
    meta = data.metadata
    xo = pd.read_csv(STATIONS).set_index("station_code")
    meta["station_latitude_deg"] = meta.station_code.map(xo.latitude)
    meta["station_longitude_deg"] = meta.station_code.map(xo.longitude)
    if meta.station_latitude_deg.isna().any():
        raise ValueError(f"no coordinates for {sorted(set(meta.station_code[meta.station_latitude_deg.isna()]))}")
    print(f"{len(meta)} Alaska traces, {meta.source_id.nunique()} events, {meta.station_code.nunique()} stations")
    due, t_start = due_times(meta)
    rng = np.random.default_rng(SEED)
    usable = meta.trace_component_order.map(has_z12).values

    # 1. Training pieces (train split, no picks kept).
    rows = []
    h5_path, csv_path = OUT / f"{NAME}_waveforms.hdf5", OUT / f"{NAME}_metadata.csv"
    n_piece = int(PIECE * SR)
    with h5py.File(h5_path, "w") as h5:
        h5.attrs["sampling_rate"] = SR
        group = h5.create_group("data")
        for i in np.where(usable & (meta.split.values == "train"))[0]:
            x = data.get_waveforms(int(i))[:3].T.astype(np.float32)          # (samples, Z12)
            for k, s in enumerate(PIECE_STARTS):
                a = int(s * SR)
                w = x[a:a + n_piece]
                if len(w) < n_piece or (w.std(axis=0) == 0).any():
                    continue
                name = f"tr{i:06d}_{k}"
                group.create_dataset(name, data=w)
                rows.append({"trace_name": name, "trace_category": "noise", "source_id": meta.source_id.iloc[i],
                             "network_code": "XO", "receiver_code": meta.station_code.iloc[i],
                             "trace_start_time": meta.trace_start_time.iloc[i], "piece_start_s": s,
                             "p_arrival_sample": np.nan, "s_arrival_sample": np.nan})
            if len(rows) % 20000 < 4:
                print(f"training pieces: {len(rows)}", flush=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    settings.setdefault("CUSTOM_DATASETS", {})[NAME] = {"metadata": str(csv_path), "waveforms": str(h5_path)}
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=4)
        f.write("\n")
    print(f"{len(rows)} training pieces from {len(set(r['source_id'] for r in rows))} events; registered {NAME}.", flush=True)

    # 2. Label-check windows (dev, test).
    n_seg = int((HISTORY + WINDOW + AFTER) * SR)
    for split in ("dev", "test"):
        keep, segs, dropped = [], [], {"event": 0, "noise": 0}
        idx = np.where(usable & (meta.split.values == split) & meta.trace_p_arrival_sample.notna().values)[0]
        for i in idx:
            row = meta.iloc[i]
            p = row.trace_p_arrival_sample / SR
            times, ids = due[row.station_code]
            x = None
            for label, w0 in (("event", p - rng.uniform(3.0, 12.0)), ("noise", p - P_IN_TRACE + rng.uniform(10.0, 11.0))):
                a = t_start[i] + w0
                inside = (times >= a + GUARD[0]) & (times <= a + GUARD[1])
                if (ids[inside] != row.source_id).any():      # another event is due at the station
                    dropped[label] += 1
                    continue
                lo = int(round((w0 - HISTORY) * SR))
                if lo < 0:
                    dropped[label] += 1
                    continue
                if x is None:
                    x = data.get_waveforms(int(i)).T.astype(np.float32)      # (samples, Z12H)
                seg = x[lo:lo + n_seg]
                if len(seg) < n_seg or (seg[:, :3].std(axis=0) == 0).any():
                    dropped[label] += 1
                    continue
                segs.append(seg)
                epi = haversine_km(row.station_latitude_deg, row.station_longitude_deg,
                                   row.source_latitude_deg, row.source_longitude_deg)
                keep.append({"label": label, "trace": int(i), "station": row.station_code, "source_id": row.source_id,
                             "ML": row.source_magnitude, "magnitude_type": row.source_magnitude_type,
                             "depth_km": row.source_depth_km, "epicentral_km": epi,
                             "has_H": "H" in row.trace_component_order,
                             "w0_s": w0, "p_in_window_s": p - w0 if label == "event" else np.nan})
        with h5py.File(OUT / f"label_windows_{split}.hdf5", "w") as h5:
            h5.attrs["sampling_rate"] = SR
            h5.attrs["history_s"], h5.attrs["window_s"], h5.attrs["after_s"] = HISTORY, WINDOW, AFTER
            h5.attrs["components"] = "Z12H"
            h5.create_dataset("x", data=np.stack(segs))
        pd.DataFrame(keep).to_csv(OUT / f"label_windows_{split}.csv", index=False)
        df = pd.DataFrame(keep)
        print(f"{split}: {(df.label == 'event').sum()} event and {(df.label == 'noise').sum()} noise windows "
              f"from {len(idx)} traces with a P pick; dropped {dropped}", flush=True)


if __name__ == "__main__":
    main()
