"""
Flags located events that are probably S waves of an earlier event. The picker does not know
phases and the association uses P only, so S onsets of one event can be located as a second,
later "event". An event is flagged when at least half of its picks (and at least two) lie
within TOL_S of the S arrival predicted (constant VS) from an earlier catalogued or located
event at the same stations, up to 90 s before it.

    python -m aic_coupling.flag_ghosts --threshold 0.45
"""
import argparse

import numpy as np
import pandas as pd

from .scan_continuous import OUT as SCAN

VS = 3.47
TOL_S = 1.5
LOOKBACK_S = 90.0


def km_between(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def run(threshold, tag=None):
    tag = tag or f"thr{threshold:g}"
    ev = pd.read_csv(SCAN / f"events_{tag}.csv")
    assign = pd.read_csv(SCAN / f"assignments_{tag}.csv")
    stations = pd.read_csv(SCAN / "stations.csv").set_index("id")
    cat = pd.read_csv(SCAN / "catalogue.csv")

    # Earlier events that could cast S waves: the catalogue and every located event.
    refs = pd.concat([cat.rename(columns={"timestamp": "t", "depth_km": "depth"})[["t", "latitude", "longitude", "depth"]],
                      ev.rename(columns={"time": "t"})[["t", "latitude", "longitude", "depth"]]], ignore_index=True)
    refs = refs.dropna().sort_values("t").reset_index(drop=True)
    rt = refs.t.to_numpy()

    ghost, ghost_of = [], []
    for _, e in ev.iterrows():
        p = assign[(assign.event_idx == e.idx) & (assign.phase == "P")]
        cand = refs[(rt < e.time - 1.0) & (rt >= e.time - LOOKBACK_S)]
        best, best_t = 0, np.nan
        for _, f in cand.iterrows():
            ts = np.array([f.t + np.hypot(km_between(f.latitude, f.longitude, stations.loc[s].latitude,
                                                     stations.loc[s].longitude), f.depth) / VS for s in p.station])
            hits = int(np.sum(np.abs(p.time.to_numpy() - ts) <= TOL_S))
            if hits > best:
                best, best_t = hits, f.t
        is_ghost = best >= max(2, 0.5 * len(p))
        ghost.append(is_ghost)
        ghost_of.append(e.time - best_t if is_ghost else np.nan)
    ev["s_ghost"] = ghost
    ev["s_ghost_after_s"] = ghost_of
    ev.to_csv(SCAN / f"events_{tag}.csv", index=False)

    tab = pd.crosstab(ev.n_stations, [ev.new, ev.s_ghost]).rename(columns=lambda c: c)
    print(f"Located events: {len(ev)}; flagged as S ghosts: {ev.s_ghost.sum()} "
          f"(of the {ev.new.sum()} not in the catalogue: {ev[ev.new].s_ghost.sum()}; "
          f"of the {(~ev.new).sum()} catalogued: {ev[~ev.new].s_ghost.sum()})")
    survivors = ev[ev.new & ~ev.s_ghost]
    print(f"Not in the catalogue and not S ghosts: {len(survivors)}")
    print("By number of stations (columns: in catalogue? / S ghost?):")
    print(tab.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    run(args.threshold, args.tag)
