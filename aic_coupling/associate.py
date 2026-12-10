"""
Associates and locates the RECOVAR + 8-block AIC picks of scan_continuous with PyOcto, and
compares the events with the ISC catalogue. Runs in the environment with PyOcto (seisbench):

    /opt/miniconda3/envs/seisbench/bin/python -m aic_coupling.associate --threshold 0.45

An event needs P picks at MIN_STATIONS stations or more. Velocity model: constant, VP km/s.
A located event matches a catalogue event within MATCH_TIME_S and MATCH_DISTANCE_KM; events
without a match are candidates for uncatalogued events. Catalogue recall counts the catalogue
events our stations could detect (P picks at MIN_STATIONS of them).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyocto

SCAN = Path(__file__).resolve().parent / "results" / "balikesir_scan"
VP, VS = 6.0, 3.47
MIN_STATIONS = 4
MATCH_TIME_S, MATCH_DISTANCE_KM = 3.0, 25.0
AREA = dict(lat=(38.4, 40.1), lon=(27.2, 29.4), zlim=(0.0, 30.0))


def km_between(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def run(threshold, tolerance, min_ratio, picks_file, tag):
    picks = pd.read_csv(SCAN / picks_file)
    if "phase" not in picks:
        picks["phase"] = "P"                    # RECOVAR + AIC picks have no phase label
    n_scored = int((picks.score >= threshold).sum())
    keep = picks.score >= threshold
    if "onset_ratio" in picks and min_ratio > 0:
        keep &= picks.onset_ratio >= min_ratio
    picks = picks[keep].reset_index(drop=True)
    print(f"{picks_file}: picks with score >= {threshold}: {n_scored}"
          + (f"; of those rising by >= {min_ratio}x (onsets, not coda decay): {len(picks)}"
             if "onset_ratio" in picks and min_ratio > 0 else "")
          + f"; by phase {picks.phase.value_counts().to_dict()}")
    stations = pd.read_csv(SCAN / "stations.csv")
    cat = pd.read_csv(SCAN / "catalogue.csv")

    model = pyocto.VelocityModel0D(p_velocity=VP, s_velocity=VS, tolerance=tolerance,
                                   association_cutoff_distance=200.0)
    assoc = pyocto.OctoAssociator.from_area(**AREA, velocity_model=model, time_before=60.0,
                                            n_picks=MIN_STATIONS, n_p_picks=MIN_STATIONS, n_s_picks=0,
                                            n_p_and_s_picks=0)
    assoc.transform_stations(stations)
    events, assignments = assoc.associate(
        pd.DataFrame({"station": picks.station, "phase": picks.phase, "time": picks.timestamp, "score": picks.score}),
        stations)
    assoc.transform_events(events)
    # Stations with a P pick (S picks, when there are any, come on top).
    n_p = assignments[assignments.phase == "P"].groupby("event_idx").station.nunique()
    events["n_stations"] = events["idx"].map(n_p).fillna(0).astype(int)
    events["n_s_picks"] = events["idx"].map(assignments[assignments.phase == "S"].groupby("event_idx").size()
                                            ).fillna(0).astype(int)
    events["origin_time"] = pd.to_datetime(events["time"], unit="s", utc=True)

    # Match with the catalogue.
    matched_cat = set()
    match_id, match_dt, match_dist, match_mag = [], [], [], []
    for _, e in events.iterrows():
        dt = cat.timestamp.to_numpy() - e.time
        dist = km_between(e.latitude, e.longitude, cat.latitude.to_numpy(), cat.longitude.to_numpy())
        ok = (np.abs(dt) <= MATCH_TIME_S) & (dist <= MATCH_DISTANCE_KM)
        if ok.any():
            j = np.where(ok)[0][np.argmin(np.abs(dt[ok]))]
            match_id.append(cat.event_id.iloc[j]); match_dt.append(dt[j]); match_dist.append(dist[j])
            match_mag.append(cat.magnitude.iloc[j]); matched_cat.add(cat.event_id.iloc[j])
        else:
            match_id.append(None); match_dt.append(np.nan); match_dist.append(np.nan); match_mag.append(np.nan)
    events["catalogue_event"] = match_id
    events["catalogue_dt_s"] = match_dt
    events["catalogue_distance_km"] = match_dist
    events["catalogue_magnitude"] = match_mag
    events["new"] = events["catalogue_event"].isna()

    detectable = cat[cat.n_our_stations_picked >= MIN_STATIONS]
    recall = detectable.event_id.isin(matched_cat).mean()
    tag = tag or f"thr{threshold:g}"
    events.to_csv(SCAN / f"events_{tag}.csv", index=False)
    assignments.to_csv(SCAN / f"assignments_{tag}.csv", index=False)   # event_idx, pick_idx, station, time, score
    cat.assign(detected=cat.event_id.isin(matched_cat)).to_csv(SCAN / f"catalogue_detected_{tag}.csv", index=False)

    print(f"Located events: {len(events)}; matched to the catalogue: {(~events.new).sum()}; "
          f"not in the catalogue: {events.new.sum()}")
    print(f"Catalogue: {len(cat)} events, {len(detectable)} with P picks at >= {MIN_STATIONS} of our stations; "
          f"recovered {recall:.1%} of those "
          f"({cat.event_id.isin(matched_cat).sum()} of all {len(cat)})")
    m = events[~events.new]
    if len(m):
        print(f"Matched events: origin time offset median {np.median(m.catalogue_dt_s):+.2f} s, "
              f"epicentre offset median {np.median(m.catalogue_distance_km):.1f} km")
    by_n = events.groupby("n_stations")["new"].agg(["size", "sum"]).rename(columns={"size": "events", "sum": "new"})
    print("Events by number of stations picked:\n" + by_n.to_string())
    print(f"Wrote events_{tag}.csv, assignments_{tag}.csv and catalogue_detected_{tag}.csv to {SCAN}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=0.45, help="RECOVAR window score for a pick")
    parser.add_argument("--tolerance", type=float, default=1.5, help="PyOcto travel-time tolerance (s)")
    parser.add_argument("--min-ratio", type=float, default=2.0,
                        help="minimum onset ratio of a pick (RMS after / before); 0 keeps every pick")
    parser.add_argument("--picks", default="picks.csv", help="pick file in the scan folder "
                        "(RECOVAR + AIC: picks.csv; PhaseNet: phasenet_<weights>_picks.csv)")
    parser.add_argument("--tag", default=None, help="name of the outputs (default thr<threshold>)")
    args = parser.parse_args()
    run(args.threshold, args.tolerance, args.min_ratio, args.picks, args.tag)
