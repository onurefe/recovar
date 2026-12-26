"""
Unlabeled training windows for RECOVAR at the Rutford Ice Stream: random 5 s windows from the
continuous records of the training days (build_rutford_continuous), at every station. Nothing
about events is used: no catalogue, no picks, no detector.

At this array, windows with an event are common without any help. The catalogue holds about
3,000 icequakes a day in January, each seen by about 20 of the 35 stations, so roughly one 3 s
model window in ten holds a catalogued event, and smaller uncatalogued ones come on top. (In
random Italian hours about 1% of 60 s windows hold an event; see build_ingv_continuous.)

Stored in the STEAD layout the training code reads: data/<trace_name> as (5000, 3) raw counts in
E, N, Z order (GH2, GH1, GHZ), with the sampling rate as a file attribute. The loader only knows
the categories earthquake_local and noise, so these unlabeled windows are stored as "noise";
training never reads the category. Windows that touch a gap are skipped. The dataset is
registered as RUTFORD_CONTINUOUS under CUSTOM_DATASETS in settings.json.

    python -m data_preparation.rutford.build_rutford_training
"""
import json

import h5py
import numpy as np
import pandas as pd
from obspy import read

from data_preparation.settings import SETTINGS_PATH
from .build_rutford_continuous import OUT as CONTINUOUS, TRAIN_DAYS

NAME = "RUTFORD_CONTINUOUS"
SR = 1000.0
TRACE_SAMPLES = 5000
PER_STATION_DAY = 3000
SEED = 0
CHANNELS = ("GH2", "GH1", "GHZ")          # E, N, Z
DATA = CONTINUOUS.parent / "rutford_training"


def station_arrays(path):
    """(start time, (n, 3) int32 array with gaps masked) of one station-day file."""
    st = read(str(path))
    st.merge(method=1, fill_value=None)
    traces = [st.select(channel=c) for c in CHANNELS]
    if any(len(t) != 1 for t in traces):
        return None
    traces = [t[0] for t in traces]
    if any(t.stats.sampling_rate != SR for t in traces):
        return None
    t0 = max(t.stats.starttime for t in traces)
    offsets = [int(round((t0 - t.stats.starttime) * SR)) for t in traces]
    n = min(len(t.data) - i0 for t, i0 in zip(traces, offsets))
    cols = [np.ma.masked_array(t.data[i0:i0 + n]) for t, i0 in zip(traces, offsets)]
    x = np.ma.stack(cols, axis=1)
    return t0, x


def main():
    rng = np.random.default_rng(SEED)
    DATA.mkdir(parents=True, exist_ok=True)
    h5_path, csv_path = DATA / f"{NAME}_waveforms.hdf5", DATA / f"{NAME}_metadata.csv"
    rows = []
    with h5py.File(h5_path, "w") as h5:
        h5.attrs["sampling_rate"] = SR
        data = h5.create_group("data")
        for day in TRAIN_DAYS:
            for path in sorted((CONTINUOUS / day).glob("*.mseed")):
                sta = path.stem
                got = station_arrays(path)
                if got is None:
                    print(f"{day} {sta}: skipped (channels or rate don't match)")
                    continue
                t0, x = got
                mask = np.ma.getmaskarray(x).any(axis=1)
                # Gap-free windows: no masked sample inside [s, s + TRACE_SAMPLES).
                bad = np.concatenate([[0], np.cumsum(mask)])
                starts = np.arange(0, len(x) - TRACE_SAMPLES)
                ok = starts[(bad[starts + TRACE_SAMPLES] - bad[starts]) == 0]
                if len(ok) < PER_STATION_DAY:
                    print(f"{day} {sta}: only {len(ok)} gap-free starts, skipped")
                    continue
                chosen = np.sort(rng.choice(ok, PER_STATION_DAY, replace=False))
                raw = np.ma.getdata(x)
                for k, s in enumerate(chosen):
                    name = f"{sta}.{day}.{k:05d}"
                    w = raw[s:s + TRACE_SAMPLES].astype(np.int32)
                    if (w.std(axis=0) == 0).any():
                        continue
                    data.create_dataset(name, data=w)
                    rows.append({"trace_name": name, "trace_category": "noise", "source_id": name,
                                 "network_code": "9B", "receiver_code": sta,
                                 "trace_start_time": str(t0 + s / SR),
                                 "p_arrival_sample": np.nan, "s_arrival_sample": np.nan})
                print(f"{day} {sta}: {len(chosen)} windows ({len(rows)} in all)", flush=True)
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    settings.setdefault("CUSTOM_DATASETS", {})[NAME] = {"metadata": str(csv_path), "waveforms": str(h5_path)}
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=4)
        f.write("\n")
    print(f"{len(rows)} windows; registered {NAME} in {SETTINGS_PATH}.")


if __name__ == "__main__":
    main()
