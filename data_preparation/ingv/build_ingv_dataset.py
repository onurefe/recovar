"""
Builds a small labeled test set from INGV for testing pickers: 60 s three-component traces
holding an analyst (manual) P pick, and 60 s noise traces from the same stations.

Each earthquake trace has its P pick at a random position between 15 and 35 s. Each noise
trace ends at least 150 s before the P arrival at its station, in a stretch where the INGV
catalogue has no origin. Both are stored with PAD_S seconds of extra data on each side, so
filters and STA/LTA have room to settle; sample indexes in the metadata are relative to the
start of the unpadded 60 s trace.

    python -m data_preparation.ingv.build_ingv_dataset --n-events 150
"""
import argparse
import random
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from obspy import UTCDateTime
from obspy.clients.fdsn import Client

SR = 100.0
TRACE_S = 60.0
PAD_S = 10.0
P_POSITION_S = (15.0, 35.0)           # where the P pick sits in the 60 s trace
NOISE_END_BEFORE_P_S = (150, 300, 450, 600)
QUIET_BEFORE_S = 120.0                # no catalogued origin from this long before a noise trace to its end
MAX_DISTANCE_DEG = 1.5
STATIONS_PER_EVENT = 4
REGION = dict(minlatitude=36.0, maxlatitude=47.5, minlongitude=6.0, maxlongitude=19.0)

OUT_DIR = Path(__file__).resolve().parents[2] / "data"
N_SAMPLES = int(round((TRACE_S + 2 * PAD_S) * SR))
PAD = int(round(PAD_S * SR))


def event_id(event):
    return str(event.resource_id).split("eventId=")[-1]


def station_picks(event):
    """First manual P pick (HH?Z) and first S pick per station, within MAX_DISTANCE_DEG."""
    origin = event.preferred_origin() or event.origins[0]
    picks = {p.resource_id: p for p in event.picks}
    stations = {}
    for arrival in origin.arrivals:
        pick = picks.get(arrival.pick_id)
        if pick is None or arrival.phase is None:
            continue
        wid = pick.waveform_id
        key = (wid.network_code, wid.station_code, wid.location_code or "")
        entry = stations.setdefault(key, {"distance_deg": arrival.distance})
        phase = arrival.phase.upper()
        if phase.startswith("P"):
            if not (wid.channel_code.startswith("HH") and wid.channel_code.endswith("Z")):
                continue
            if pick.evaluation_mode != "manual":
                continue
            if "p" not in entry or pick.time < entry["p"].time:
                entry["p"] = pick
                entry["p_phase"] = arrival.phase
        elif phase.startswith("S"):
            if "s" not in entry or pick.time < entry["s"].time:
                entry["s"] = pick
    return {k: v for k, v in stations.items()
            if "p" in v and v["distance_deg"] is not None and v["distance_deg"] <= MAX_DISTANCE_DEG}


def quiet(t0, t1, origin_times):
    return not any(t0 - QUIET_BEFORE_S <= t <= t1 for t in origin_times)


def to_array(st, net, sta, loc, t0):
    """(N_SAMPLES, 3) array ordered E, N, Z (as STEAD), starting at t0; None if incomplete."""
    sel = st.select(network=net, station=sta, location=loc).copy()
    sel = sel.slice(t0 - 1.0, t0 + N_SAMPLES / SR + 1.0)
    try:
        sel.merge(method=0, fill_value=None)
    except Exception:
        return None, None
    channels = {}
    for tr in sel:
        if np.ma.isMaskedArray(tr.data):
            if np.ma.is_masked(tr.data):
                return None, None     # gaps
            tr.data = tr.data.filled()  # a slice of a gappy trace, itself without gaps
        if abs(tr.stats.sampling_rate - SR) > 1e-6:
            tr.resample(SR)
        channels[tr.stats.channel[-1]] = tr
    order = [("E", "2"), ("N", "1"), ("Z",)]
    traces = []
    for names in order:
        tr = next((channels[n] for n in names if n in channels), None)
        if tr is None:
            return None, None
        traces.append(tr)
    i0s = [int(round((t0 - tr.stats.starttime) * SR)) for tr in traces]
    if min(i0s) < 0:
        return None, None
    data = []
    for tr, i0 in zip(traces, i0s):
        seg = tr.data[i0:i0 + N_SAMPLES].astype(np.float64)
        if len(seg) < N_SAMPLES:
            return None, None
        data.append(seg)
    # Actual start time of the array, to the nearest sample.
    actual_t0 = traces[2].stats.starttime + i0s[2] / SR
    return np.stack(data, axis=-1).astype(np.float32), actual_t0


_local = threading.local()


def _client():
    if not hasattr(_local, "client"):
        _local.client = Client("INGV", timeout=180)
    return _local.client


def process_event(eid, seed):
    """Waveforms and metadata rows of one event's traces, or None if it has no usable ones."""
    client = _client()
    rng = random.Random(f"{seed}-{eid}")
    try:
        full = client.get_events(eventid=eid, includearrivals=True)[0]
        origin = full.preferred_origin() or full.origins[0]
        magnitude = full.preferred_magnitude() or (full.magnitudes[0] if full.magnitudes else None)
        stations = station_picks(full)
        if not stations:
            return None
        keys = sorted(stations)
        rng.shuffle(keys)
        keys = keys[:STATIONS_PER_EVENT]

        # Every catalogued origin before this event, to keep noise windows quiet.
        first_p = min(stations[k]["p"].time for k in keys)
        nearby = client.get_events(starttime=first_p - max(NOISE_END_BEFORE_P_S) - TRACE_S - QUIET_BEFORE_S - PAD_S,
                                   endtime=origin.time)
        origin_times = [(e.preferred_origin() or e.origins[0]).time for e in nearby]
        origin_times = [t for t in origin_times if abs(t - origin.time) > 1.0]

        windows = []
        for key in keys:
            p_time = stations[key]["p"].time
            windows.append((key, "eq", p_time - rng.uniform(*P_POSITION_S)))
            for before in NOISE_END_BEFORE_P_S:
                t1 = p_time - before
                if quiet(t1 - TRACE_S - PAD_S, t1 + PAD_S, origin_times):
                    windows.append((key, "no", t1 - TRACE_S))
                    break
        bulk = [(net, sta, loc, "HH?", t0 - PAD_S - 1.0, t0 + TRACE_S + PAD_S + 1.0)
                for (net, sta, loc), _, t0 in windows]
        st = client.get_waveforms_bulk(bulk)
    except Exception as exc:
        print(f"  event {eid}: skipped ({type(exc).__name__}: {str(exc)[:120]})", flush=True)
        return None

    waveforms, rows = [], []
    for key, label, t0 in windows:
        net, sta, loc = key
        x, actual_t0 = to_array(st, net, sta, loc, t0 - PAD_S)
        if x is None:
            continue
        trace_t0 = actual_t0 + PAD_S
        info = stations[key]
        p, s = info["p"], info.get("s")
        rows.append({
            "trace_name": f"{net}.{sta}.{loc}_{eid}_{label}",
            "label": label,
            "event_id": eid,
            "origin_time": str(origin.time),
            "magnitude": magnitude.mag if magnitude else np.nan,
            "magnitude_type": magnitude.magnitude_type if magnitude else None,
            "event_latitude": origin.latitude,
            "event_longitude": origin.longitude,
            "event_depth_km": (origin.depth or np.nan) / 1000.0,
            "network": net, "station": sta, "location": loc,
            "distance_deg": info["distance_deg"],
            "trace_start_time": str(trace_t0),
            "p_arrival_sample": (p.time - trace_t0) * SR if label == "eq" else np.nan,
            "s_arrival_sample": (s.time - trace_t0) * SR if (label == "eq" and s is not None) else np.nan,
            "p_phase": info["p_phase"],
            "p_uncertainty_s": p.time_errors.uncertainty if p.time_errors else None,
        })
        waveforms.append(x)
    if not rows:
        return None
    print(f"  event {eid} M{magnitude.mag if magnitude else '?'}: {len(rows)} traces", flush=True)
    return waveforms, rows


def build(n_events, year, min_mag, seed, workers):
    print(f"Querying INGV events of {year} with M >= {min_mag} ...", flush=True)
    catalog = _client().get_events(starttime=UTCDateTime(f"{year}-01-01"),
                                   endtime=UTCDateTime(f"{year + 1}-01-01"),
                                   minmagnitude=min_mag, **REGION)
    eids = sorted(event_id(e) for e in catalog)
    random.Random(seed).shuffle(eids)
    # Some events have no usable picks or data; process a few extra and keep the first n_events.
    candidates = eids[:int(n_events * 1.3) + 5]
    print(f"{len(eids)} events; processing {len(candidates)} to keep {n_events}", flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda eid: process_event(eid, seed), candidates))
    results = [r for r in results if r is not None][:n_events]

    waveforms = [x for w, _ in results for x in w]
    rows = [row for _, r in results for row in r]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"ingv{year}_{len(results)}ev"
    with h5py.File(OUT_DIR / f"{name}.hdf5", "w") as f:
        f.create_dataset("waveforms", data=np.stack(waveforms))
        f.attrs.update({"sampling_rate": SR, "pad_samples": PAD, "trace_samples": int(TRACE_S * SR),
                        "channels": "ENZ", "source": "INGV FDSN (webservices.ingv.it)"})
    pd.DataFrame(rows).to_csv(OUT_DIR / f"{name}.csv", index=False)
    n_eq = sum(r["label"] == "eq" for r in rows)
    print(f"Wrote {len(rows)} traces ({n_eq} eq, {len(rows) - n_eq} noise) of {len(results)} events "
          f"to {OUT_DIR / name}.hdf5/.csv", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-events", type=int, default=150)
    parser.add_argument("--year", type=int, default=2023)
    parser.add_argument("--min-mag", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4, help="events fetched in parallel")
    args = parser.parse_args()
    build(args.n_events, args.year, args.min_mag, args.seed, args.workers)
