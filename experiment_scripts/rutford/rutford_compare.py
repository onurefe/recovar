"""
Compares QuakeMigrate detections with the RECOVAR and STA/LTA onsets at equal chance-event
rates (rutford_qm.py detect output, one day).

For each onset, events are peaks of the maximum-coalescence trace above a fixed threshold, at
least MIN_INTERVAL apart (as the trigger's 0.4 s). The shuffled run (stations shifted against
each other) gives the chance events at each threshold. For a set of chance rates (events per
day), each onset's threshold is the lowest at which its shuffled run stays at or below that rate.
At that threshold: events in the real run, the estimated real share (real minus chance), and the
catalogued icequakes recovered (an event within MATCH_S of the catalogue origin time), by
magnitude. The catalogue is a set of known-real events here, not a complete list.

    python -m experiment_scripts.rutford.rutford_compare --day 2019-01-20
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import read
from scipy.signal import find_peaks

BASE = Path(__file__).resolve().parents[2]
RUNS = BASE / "data" / "rutford_qm" / "runs"
CATALOGUE = BASE / "data" / "rutford_catalogue"
RESULTS = BASE / "results" / "rutford"
MIN_INTERVAL = 0.4
MATCH_S = 0.3
CHANCE_PER_DAY = (10, 30, 100, 300, 1000)


def coalescence(run, day):
    jday = pd.Timestamp(day).dayofyear
    st = read(str(RUNS / run / "detect" / "scanmseed" / f"{pd.Timestamp(day).year}_{jday:03d}.scanmseed"))
    st.merge(method=-1)
    coa = st.select(station="COA")[0]
    z = st.select(station="Z")[0].data / 1e6          # km (QuakeMigrate stores m x 1000)
    t = coa.times() + (coa.stats.starttime.timestamp - pd.Timestamp(day, tz="UTC").timestamp())
    return t, coa.data / 1e5, z, coa.stats.sampling_rate


def peaks(coa, sr, thr):
    idx, _ = find_peaks(coa, height=thr, distance=max(1, int(MIN_INTERVAL * sr)))
    return idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", default="2019-01-20")
    args = parser.parse_args()

    cat = pd.read_csv(CATALOGUE / "icequakes.txt", sep=r"\s+", usecols=["abs_time", "ML", "depth(km)"])
    cat["t"] = (pd.to_datetime(cat.abs_time, format="ISO8601") - pd.Timestamp(args.day, tz="UTC")).dt.total_seconds()
    cat = cat[(cat.t >= 0) & (cat.t < 86400)].sort_values("t").reset_index(drop=True)
    bins = [(-2.0, -1.4), (-1.4, -1.1), (-1.1, -0.3)]

    rows, found = [], {}
    for onset in ("recovar", "stalta"):
        t, coa, z, sr = coalescence(onset, args.day)
        ts, coas, _, srs = coalescence(f"{onset}_shuffle1", args.day)
        grid = np.quantile(coa, np.linspace(0.5, 0.99999, 400))
        n_null = np.array([len(peaks(coas, srs, g)) for g in grid])
        for rate in CHANCE_PER_DAY:
            ok = np.where(n_null <= rate)[0]
            if not len(ok):
                continue
            thr = grid[ok[0]]
            idx = peaks(coa, sr, thr)
            et = t[idx]
            j = np.searchsorted(et, cat.t.values)
            d = np.minimum(np.abs(et[np.clip(j - 1, 0, len(et) - 1)] - cat.t.values),
                           np.abs(et[np.clip(j, 0, len(et) - 1)] - cat.t.values))
            hit = d <= MATCH_S
            row = {"onset": onset, "chance_per_day": rate, "threshold": thr, "events": len(idx),
                   "chance": int(n_null[ok[0]]), "est_real": len(idx) - int(n_null[ok[0]]),
                   "bed_share": float(np.mean((z[idx] > 1.6) & (z[idx] < 2.3))),
                   "catalogue_recall": float(hit.mean())}
            for lo, hi in bins:
                m = (cat.ML >= lo) & (cat.ML < hi)
                row[f"recall_ML[{lo},{hi})"] = float(hit[m].mean())
            rows.append(row)
            found[(onset, rate)] = et
    out = pd.DataFrame(rows)

    # Overlap at each common chance rate: events within MATCH_S of an event of the other onset.
    for rate in CHANCE_PER_DAY:
        if ("recovar", rate) in found and ("stalta", rate) in found:
            a, b = found[("recovar", rate)], found[("stalta", rate)]
            j = np.searchsorted(b, a)
            d = np.minimum(np.abs(b[np.clip(j - 1, 0, len(b) - 1)] - a), np.abs(b[np.clip(j, 0, len(b) - 1)] - a))
            out.loc[(out.onset == "recovar") & (out.chance_per_day == rate), "also_in_other"] = float((d <= MATCH_S).mean())
            j = np.searchsorted(a, b)
            d = np.minimum(np.abs(a[np.clip(j - 1, 0, len(a) - 1)] - b), np.abs(a[np.clip(j, 0, len(a) - 1)] - b))
            out.loc[(out.onset == "stalta") & (out.chance_per_day == rate), "also_in_other"] = float((d <= MATCH_S).mean())

    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / f"compare_{args.day}.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(cat)} catalogued icequakes on {args.day}")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
