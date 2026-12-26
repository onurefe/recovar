"""
First check of RECOVAR's agreement curve as an onset function at Rutford, before QuakeMigrate:
at each station, does the curve rise at the predicted arrivals of catalogued icequakes, and
how does it compare with the STA/LTA onset QuakeMigrate uses?

The catalogue (Kufner et al. 2021) is only used as a set of real events here, never as a
complete list. Predicted arrivals: straight rays in homogeneous ice (vp 3.841, vs 1.970 km/s,
the catalogue's QuakeMigrate model) from the catalogue hypocentre (depth below sea level) to
the station (elevation above sea level), with the catalogue's station coordinates.

Onsets, both scaled so that noise sits near 1 at each station:
  recovar  1 + max(q, 0) / s, with s the median of the positive q of the station-day
  stalta   QuakeMigrate's centred STA/LTA (energy) on the vertical component, 10-200 Hz,
           STA 0.01 s, LTA 0.25 s (the P settings of Lee et al. 2026 at the same ice stream)

Measures, per event-station pair whose predicted P is at least 2 s from any other catalogued
arrival at that station:
  timing   where the onset peaks within [P - 0.5 s, S + 0.5 s], relative to P and to S
  contrast the peak in [P - 0.1 s, S + 0.3 s] against the same statistic in noise windows of
           equal length at random times at least 3 s from any catalogued arrival (ROC AUC);
           the noise windows may hold uncatalogued icequakes, so the AUC is a lower bound.

    python -m experiment_scripts.rutford.rutford_curve_check --day 2019-01-20
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from data_preparation.rutford.build_rutford_continuous import OUT as CONTINUOUS
from data_preparation.rutford.build_rutford_training import SR, station_arrays
from .scan_rutford import CURVES, grid_times
from data_preparation.rutford.rutford_catalogue import load_catalogue, travel_times
from data_preparation.sta_lta import centred_sta_lta
from experiment_scripts.label_checks import auc

RESULTS = Path(__file__).resolve().parents[2] / "results" / "rutford"
STA_S, LTA_S = 0.01, 0.25


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--day", default="2019-01-20")
    parser.add_argument("--curves", default=str(CURVES))
    parser.add_argument("--noise-per-station", type=int, default=2000)
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    cat, stations = load_catalogue()
    day0 = pd.Timestamp(args.day, tz="UTC")
    rows, noise_rows = [], []
    for path in sorted((Path(args.curves) / args.day).glob("*.npz")):
        name = path.stem
        if name not in set(stations.name):
            continue
        st = stations[stations.name == name].iloc[0]
        z = np.load(path)
        t0 = pd.Timestamp(str(z["t0"]))
        q = z["q"].astype(np.float64)
        qt = grid_times(len(q)) + (t0 - day0).total_seconds()      # seconds after day0
        pos = q[np.isfinite(q) & (q > 0)]
        rec = 1 + np.maximum(np.nan_to_num(q, nan=0.0), 0) / np.median(pos)

        got = station_arrays(CONTINUOUS / args.day / f"{name}.mseed")
        t0w, x = got
        zc = np.ma.getdata(x)[:, 2].astype(np.float64)
        zc = sosfiltfilt(butter(4, [10, 200], btype="band", fs=SR, output="sos"), zc - zc.mean())
        sl = centred_sta_lta(zc, int(STA_S * SR) + 1, int(LTA_S * SR) + 1)
        wt0 = (pd.Timestamp(str(t0w)) - day0).total_seconds()

        tp, ts, dist = travel_times(cat, st)
        p = (cat.time - day0).dt.total_seconds().values + tp.values
        s = (cat.time - day0).dt.total_seconds().values + ts.values
        today = (p > 1) & (p < 86399)
        arrivals = np.sort(np.concatenate([p[today], s[today]]))

        def sl_window(a, b):
            i0, i1 = int((a - wt0) * SR), int((b - wt0) * SR)
            if i0 < 0 or i1 > len(sl):
                return None
            return sl[i0:i1]

        def rec_window(a, b):
            m = (qt >= a) & (qt < b)
            return (qt[m], rec[m]) if m.sum() > 2 else (None, None)

        for k in np.where(today)[0]:
            # Isolated events only: no other event's P or S within 2 s of this P or this S.
            others = arrivals[(np.abs(arrivals - p[k]) > 1e-6) & (np.abs(arrivals - s[k]) > 1e-6)]
            if len(others) and min(np.min(np.abs(others - p[k])), np.min(np.abs(others - s[k]))) < 2.0:
                continue
            tt, rv = rec_window(p[k] - 0.5, s[k] + 0.5)
            w = sl_window(p[k] - 0.5, s[k] + 0.5)
            if tt is None or w is None:
                continue
            ttc, rvc = rec_window(p[k] - 0.1, s[k] + 0.3)
            wc = sl_window(p[k] - 0.1, s[k] + 0.3)
            rows.append({"station": name, "event": cat.ids.iloc[k], "ML": cat.ML.iloc[k], "dist_km": dist.iloc[k],
                         "sp_s": s[k] - p[k],
                         "rec_peak_rel_p": tt[np.argmax(rv)] - p[k], "rec_peak_rel_s": tt[np.argmax(rv)] - s[k],
                         "sl_peak_rel_p": (np.argmax(w) / SR) - 0.5, "sl_peak_rel_s": (np.argmax(w) / SR) - 0.5 - (s[k] - p[k]),
                         "rec_max": rvc.max() if rvc is not None else np.nan, "sl_max": wc.max()})
        # Noise windows: length of a typical P..S+0.3 window, >= 3 s from any catalogued arrival.
        L = 0.4 + np.median((s - p)[today])
        tries = rng.uniform(5, 86395, args.noise_per_station * 5)
        idx = np.searchsorted(arrivals, tries)
        lo = np.abs(tries - arrivals[np.clip(idx - 1, 0, len(arrivals) - 1)])
        hi = np.abs(arrivals[np.clip(idx, 0, len(arrivals) - 1)] - tries)
        ok = tries[(np.minimum(lo, hi) > 3.0 + L)][:args.noise_per_station]
        for a in ok:
            _, rv = rec_window(a, a + L)
            w = sl_window(a, a + L)
            if rv is None or w is None:
                continue
            noise_rows.append({"station": name, "rec_max": rv.max(), "sl_max": w.max()})
        print(f"{name}: {sum(r['station'] == name for r in rows)} event windows, "
              f"{sum(r['station'] == name for r in noise_rows)} noise windows", flush=True)

    ev, no = pd.DataFrame(rows), pd.DataFrame(noise_rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = Path(args.curves).name
    ev.to_csv(RESULTS / f"curve_check_events_{tag}_{args.day}.csv", index=False)
    no.to_csv(RESULTS / f"curve_check_noise_{tag}_{args.day}.csv", index=False)

    print(f"\n{len(ev)} event-station pairs, {len(no)} noise windows, {ev.event.nunique()} events")
    for k, lab in (("rec", "RECOVAR agreement"), ("sl", "STA/LTA (Z, 10-200 Hz)")):
        rp, rs = ev[f"{k}_peak_rel_p"], ev[f"{k}_peak_rel_s"]
        near_p = (rp.abs() <= 0.05).mean()
        near_s = (rs.abs() <= 0.05).mean()
        print(f"{lab}: peak within 50 ms of P {near_p:.0%}, of S {near_s:.0%}; "
              f"median peak - P {rp.median() * 1000:.0f} ms; AUC event vs noise {auc(ev[f'{k}_max'], no[f'{k}_max']):.3f}")
    for lo_, hi_ in ((-2.0, -1.4), (-1.4, -1.1), (-1.1, -0.3)):
        m = (ev.ML >= lo_) & (ev.ML < hi_)
        if m.sum() > 20:
            print(f"  ML [{lo_}, {hi_}): n={m.sum()}, AUC RECOVAR {auc(ev.rec_max[m], no.rec_max):.3f}, "
                  f"STA/LTA {auc(ev.sl_max[m], no.sl_max):.3f}")


if __name__ == "__main__":
    main()
