"""
Builds a test set from the most active stretch of the 2025 Sındırgı (Balıkesir) sequence:
the hours after the Mw 6.1 mainshock of 2025-08-10 16:53:47 UTC. Same format as
build_ingv_dataset, so every script in picker runs on it.

  Picks:     ISC bulletin with arrivals (ISC has not reviewed these events; the preferred
             origins and the P picks at these stations come mostly from KOERI's bulletin).
  Waveforms: KOERI's EIDA node, three-component velocity sensors (HH broadband, EH short period).
  Traces:    60 s earthquake traces with a P pick at a random 15-35 s, and 60 s noise traces from
             the same stations and hours with no catalogued origin from 120 s before to the end
             (in a swarm they can still hold uncatalogued micro-events), with 10 s of padding.

Downloads are cached under data/balikesir/, so the build can be rerun or resumed.

    python -m data_preparation.balikesir.build_balikesir_dataset --hours 12
"""
import argparse
import random
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read, read_events
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException

from data_preparation.ingv.build_ingv_dataset import N_SAMPLES, PAD, PAD_S, P_POSITION_S, SR, TRACE_S, to_array

MAINSHOCK = UTCDateTime("2025-08-10T16:53:47")
START = UTCDateTime("2025-08-10T16:55:00")
REGION = dict(minlatitude=38.8, maxlatitude=39.7, minlongitude=27.6, maxlongitude=28.9)
# KOERI stations near the sequence with three-component velocity sensors.
STATIONS = {"GORD": "EH?", "SOMA": "EH?", "BALB": "EH?", "SUSR": "EH?",
            "KULA": "HH?", "SIMA": "HH?", "YAYO": "HH?", "GEDZ": "HH?"}
QUIET_BEFORE_S = 120.0
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CACHE = DATA_DIR / "balikesir"


def with_retries(fn, what, tries=4):
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:
            if k == tries - 1 or isinstance(exc, FDSNNoDataException):    # no data: asking again will not help
                raise
            print(f"  {what}: {type(exc).__name__}, retrying", flush=True)
            time.sleep(10 * (k + 1))


def fetch_isc(hours):
    client = Client("ISC", timeout=600)
    paths = []
    for h in range(hours):
        path = CACHE / "isc" / f"hour{h:02d}.xml"
        if not path.exists():
            t = START + 3600 * h
            cat = with_retries(lambda: client.get_events(starttime=t, endtime=t + 3600, includearrivals=True,
                                                         **REGION), f"ISC hour {h}")
            path.parent.mkdir(parents=True, exist_ok=True)
            cat.write(str(path), format="QUAKEML")
            print(f"  ISC hour {h}: {len(cat)} events", flush=True)
        paths.append(path)
    return paths


def parse_picks(paths):
    """One row per (event, station) with a P pick at our stations; and every origin time."""
    rows, origins = [], []
    for path in paths:
        for e in read_events(str(path)):
            o = e.preferred_origin() or e.origins[0]
            mag = e.preferred_magnitude() or (e.magnitudes[0] if e.magnitudes else None)
            origins.append(o.time)
            eid = str(e.resource_id).split("evid=")[-1].split("/")[-1]
            arrivals = {a.pick_id: a for a in o.arrivals}
            per_station = {}
            for p in e.picks:
                sta = p.waveform_id.station_code
                if sta not in STATIONS:
                    continue
                a = arrivals.get(p.resource_id)
                phase = ((a.phase if a and a.phase else p.phase_hint) or "").upper()
                entry = per_station.setdefault(sta, {"distance_deg": a.distance if a else np.nan})
                for kind in ("P", "S"):
                    if phase.startswith(kind) and (kind not in entry or p.time < entry[kind][0]):
                        entry[kind] = (p.time, a.phase if a else p.phase_hint)
            for sta, entry in per_station.items():
                if "P" not in entry:
                    continue
                rows.append({"event_id": eid, "origin_time": o.time, "magnitude": mag.mag if mag else np.nan,
                             "magnitude_type": mag.magnitude_type if mag else None,
                             "event_latitude": o.latitude, "event_longitude": o.longitude,
                             "event_depth_km": (o.depth or np.nan) / 1000.0,
                             "origin_agency": o.creation_info.agency_id if o.creation_info else None,
                             "station": sta, "distance_deg": entry["distance_deg"],
                             "p_time": entry["P"][0], "p_phase": entry["P"][1],
                             "s_time": entry["S"][0] if "S" in entry else None})
    return pd.DataFrame(rows), sorted(origins)


def hour_path(sta, h):
    return CACHE / "mseed" / sta / f"hour{h:02d}.mseed"


def fetch_waveforms(hours, workers=1):
    """Hourly miniSEED per station for hours 0 ... hours-1 after START, cached; `workers` requests at a time.
    An hour the server has no data for leaves an empty .nodata file, so it is not asked for again. Hours that
    still fail after the retries are listed at the end (a rerun fetches only what is missing)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    local = threading.local()

    def get(sta, t):
        # Standard FDSN paths, no service discovery: under load the discovery answer can come back incomplete,
        # and a client built from it has no dataselect service at all. A failed request gets a fresh client.
        if not hasattr(local, "client"):
            local.client = Client(base_url="https://eida.koeri.boun.edu.tr", timeout=600, _discover_services=False)
        try:
            return local.client.get_waveforms("KO", sta, "*", STATIONS[sta], t - 60, t + 3660)
        except FDSNNoDataException:
            raise
        except Exception:
            del local.client
            raise

    def fetch(sta, h):
        path = hour_path(sta, h)
        if path.exists() or path.with_suffix(".nodata").exists():
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        t = START + 3600 * h
        try:
            # A minute of overlap on both sides, so windows across hour boundaries are whole.
            st = with_retries(lambda: get(sta, t), f"{sta} hour {h}", tries=6)
        except FDSNNoDataException:
            path.with_suffix(".nodata").touch()
            print(f"  {sta} hour {h}: no data", flush=True)
            return None
        except Exception as exc:
            print(f"  {sta} hour {h}: failed ({type(exc).__name__}: {exc})", flush=True)
            return (sta, h)
        part = path.with_suffix(".part")
        st.write(str(part), format="MSEED")
        part.rename(path)                                  # a file under the final name is always complete
        return None

    jobs = [(sta, h) for h in range(hours) for sta in STATIONS]
    t0, failed = time.time(), []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, sta, h) for sta, h in jobs]
        for k, f in enumerate(as_completed(futures), 1):
            if f.result() is not None:
                failed.append(f.result())
            if k % 96 == 0 or k == len(jobs):
                print(f"  waveforms: {k}/{len(jobs)} station-hours ({time.time() - t0:.0f} s)", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} station-hours failed, rerun to fetch them: {sorted(failed)}")


def station_stream(sta, hours):
    st = Stream()
    for h in range(hours):
        path = hour_path(sta, h)
        if not path.exists() and path.with_suffix(".nodata").exists():
            continue                                       # the server had no data for this hour
        st += read(str(path))
    st.merge(method=1, fill_value=None)        # overlapping hours joined; real gaps stay masked
    for tr in st:
        # Merging many small records gives a masked array even without gaps; only real gaps stay masked.
        if np.ma.isMaskedArray(tr.data) and not tr.data.mask.any():
            tr.data = tr.data.filled()
    return st


def build(hours, n_eq, n_noise, seed):
    print(f"ISC picks for {hours} h from {START} ...", flush=True)
    picks, origins = parse_picks(fetch_isc(hours))
    end = START + 3600 * hours
    print(f"{picks.event_id.nunique()} events with P picks at our stations, {len(picks)} picks; "
          f"{len(origins)} catalogued origins", flush=True)
    print("KOERI waveforms ...", flush=True)
    fetch_waveforms(hours)

    rng = random.Random(seed)
    picks = picks.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    origin_s = np.array([float(t) for t in origins])
    waveforms, rows = [], []
    p_by_station = {sta: np.sort(np.array([float(t) for t in g.p_time])) for sta, g in picks.groupby("station")}

    for sta in STATIONS:
        st = station_stream(sta, hours)
        sta_picks = picks[picks.station == sta]
        share = len(sta_picks) / len(picks)
        n_eq_sta, n_no_sta = round(n_eq * share), round(n_noise * share)

        # Earthquake traces.
        made = 0
        for _, r in sta_picks.iterrows():
            if made >= n_eq_sta:
                break
            t0 = r.p_time - rng.uniform(*P_POSITION_S)
            if t0 - PAD_S < START or t0 + TRACE_S + PAD_S > end:
                continue
            x, actual_t0 = to_array(st, "KO", sta, "", t0 - PAD_S)
            if x is None:
                continue
            trace_t0 = actual_t0 + PAD_S
            others = p_by_station[sta][(p_by_station[sta] >= float(trace_t0)) &
                                       (p_by_station[sta] < float(trace_t0) + TRACE_S)]
            others = others[np.abs(others - float(r.p_time)) > 0.05]
            rows.append({"trace_name": f"KO.{sta}._{r.event_id}_eq", "label": "eq", "event_id": r.event_id,
                         "origin_time": str(r.origin_time), "magnitude": r.magnitude,
                         "magnitude_type": r.magnitude_type, "event_latitude": r.event_latitude,
                         "event_longitude": r.event_longitude, "event_depth_km": r.event_depth_km,
                         "network": "KO", "station": sta, "location": "", "distance_deg": r.distance_deg,
                         "trace_start_time": str(trace_t0),
                         "p_arrival_sample": (r.p_time - trace_t0) * SR,
                         "s_arrival_sample": (r.s_time - trace_t0) * SR if r.s_time is not None else np.nan,
                         "p_phase": r.p_phase, "p_uncertainty_s": np.nan, "origin_agency": r.origin_agency,
                         "n_other_p_in_trace": len(others),
                         "other_p_samples": ";".join(f"{(t - float(trace_t0)) * SR:.0f}" for t in others)})
            waveforms.append(x)
            made += 1

        # Noise traces: quiet stretches of the same hours.
        candidates = []
        t = float(START) + PAD_S + QUIET_BEFORE_S
        while t + TRACE_S + PAD_S < float(end):
            lo, hi = t - PAD_S - QUIET_BEFORE_S, t + TRACE_S + PAD_S
            if not np.any((origin_s >= lo) & (origin_s <= hi)):
                candidates.append(t)
            t += 10.0
        rng.shuffle(candidates)
        made_no = 0
        for t in candidates:
            if made_no >= n_no_sta:
                break
            x, actual_t0 = to_array(st, "KO", sta, "", UTCDateTime(t) - PAD_S)
            if x is None:
                continue
            trace_t0 = actual_t0 + PAD_S
            hour = int((float(trace_t0) - float(START)) // 3600)
            rows.append({"trace_name": f"KO.{sta}._noise{made_no:04d}_no", "label": "no",
                         "event_id": f"noise_{sta}_h{hour:02d}", "origin_time": None, "magnitude": np.nan,
                         "magnitude_type": None, "event_latitude": np.nan, "event_longitude": np.nan,
                         "event_depth_km": np.nan, "network": "KO", "station": sta, "location": "",
                         "distance_deg": np.nan, "trace_start_time": str(trace_t0),
                         "p_arrival_sample": np.nan, "s_arrival_sample": np.nan, "p_phase": None,
                         "p_uncertainty_s": np.nan, "origin_agency": None, "n_other_p_in_trace": 0,
                         "other_p_samples": ""})
            waveforms.append(x)
            made_no += 1
        print(f"  {sta}: {made} earthquake and {made_no} noise traces "
              f"({len(candidates)} quiet windows available)", flush=True)
        del st

    name = f"balikesir2025_{hours}h"
    with h5py.File(DATA_DIR / f"{name}.hdf5", "w") as f:
        f.create_dataset("waveforms", data=np.stack(waveforms))
        f.attrs.update({"sampling_rate": SR, "pad_samples": PAD, "trace_samples": int(TRACE_S * SR),
                        "channels": "ENZ",
                        "source": "ISC bulletin picks (mostly KOERI); KOERI EIDA waveforms; "
                                  f"{hours} h from {START}"})
    pd.DataFrame(rows).to_csv(DATA_DIR / f"{name}.csv", index=False)
    n_eq_made = sum(r["label"] == "eq" for r in rows)
    print(f"Wrote {len(rows)} traces ({n_eq_made} eq, {len(rows) - n_eq_made} noise) to {DATA_DIR / name}.hdf5/.csv",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hours", type=int, default=12)
    parser.add_argument("--n-eq", type=int, default=700)
    parser.add_argument("--n-noise", type=int, default=700)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args.hours, args.n_eq, args.n_noise, args.seed)
