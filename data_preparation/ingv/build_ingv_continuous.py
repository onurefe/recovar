"""
Unlabeled INGV recordings for training the causal student on the test network itself: 5-minute stretches of
three-component HH data from 2024 (the test set, build_ingv_dataset, is 2023) at the stations that occur most
often in the test set. No pick or label is used; train_test_environment.picker.data.build_ingv2024 cuts the training windows from them.

The INGV catalogue only chooses where to cut the stretches, so that windows with an event are not rare (in random
Italian hours about 1% of 60 s windows hold one; in the Balıkesir aftershock hours about half do): per station,
EVENT_CHUNKS stretches in which a catalogued event (M >= MIN_MAG within MAX_DISTANCE_DEG, as in the test set)
should arrive 120-180 s after the start, and RANDOM_CHUNKS stretches at random times of the year. Stretches from
VAL_FROM on are validation.

Downloads are cached under data/ingv_continuous/, so the build can be rerun or resumed.

    python -m data_preparation.ingv.build_ingv_continuous --workers 8
"""
import argparse
import io
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from obspy import UTCDateTime, read
from obspy.clients.fdsn import Client
from obspy.clients.fdsn.header import FDSNNoDataException
from obspy.geodetics import locations2degrees

from .build_ingv_dataset import MAX_DISTANCE_DEG, OUT_DIR, REGION, SR

YEAR = 2024
N_STATIONS = 60
EVENT_CHUNKS, RANDOM_CHUNKS = 60, 60
CHUNK_S = 300.0
CHUNK_N = int(round(CHUNK_S * SR))
P_IN_CHUNK_S = (120.0, 180.0)          # where the expected P of an event stretch falls
MIN_MAG = 2.0
VP_KM_S = 6.0                          # for the expected P time only
VAL_FROM = UTCDateTime(f"{YEAR}-11-01")
CACHE = OUT_DIR / "ingv_continuous"
EVENT_URL = "https://webservices.ingv.it/fdsnws/event/1/query"

_local = threading.local()


def _client():
    if not hasattr(_local, "client"):
        # No service discovery: run in parallel threads it can come back incomplete ("no dataselect service").
        _local.client = Client("INGV", timeout=180, _discover_services=False)
    return _local.client


def with_retries(fn, what, tries=5):
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:
            if k == tries - 1 or isinstance(exc, FDSNNoDataException):
                raise
            print(f"  {what}: {type(exc).__name__}, retrying", flush=True)
            if hasattr(_local, "client"):
                del _local.client
            time.sleep(5 * (k + 1))


def select_stations(n=N_STATIONS):
    """The test set's most frequent stations (earthquake traces) with HH channels open through YEAR."""
    path = CACHE / "stations.csv"
    if path.exists():
        return pd.read_csv(path, keep_default_na=False)
    meta = pd.read_csv(OUT_DIR / "ingv2023_150ev.csv")
    eq = meta[meta.label == "eq"].fillna({"location": ""})
    counts = eq.groupby(["network", "station", "location"]).size().sort_values(ascending=False)
    t0, t1 = UTCDateTime(f"{YEAR}-01-01"), UTCDateTime(f"{YEAR + 1}-01-01")
    rows = []
    for (net, sta, loc), n_traces in counts.items():
        try:
            inv = with_retries(lambda: _client().get_stations(network=net, station=sta, location=loc or "--",
                                                              channel="HH?", starttime=t0, endtime=t1,
                                                              level="channel"), f"{net}.{sta} metadata")
        except FDSNNoDataException:
            continue
        chans = [c for nw in inv for s in nw for c in s
                 if c.start_date <= t0 and (c.end_date is None or c.end_date >= t1)]
        if {c.code[-1] for c in chans} >= {"Z"} and len({c.code for c in chans}) >= 3:
            c = chans[0]
            rows.append({"network": net, "station": sta, "location": loc, "latitude": c.latitude,
                         "longitude": c.longitude, "test_traces": int(n_traces)})
            print(f"  {net}.{sta}.{loc}: {n_traces} test traces", flush=True)
        if len(rows) == n:
            break
    df = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def catalogue():
    """INGV catalogue of YEAR, M >= MIN_MAG in the test set's region (text format, one query per month)."""
    path = CACHE / f"catalogue_{YEAR}.csv"
    if path.exists():
        return pd.read_csv(path)
    parts = []
    for m in range(1, 13):
        t0 = f"{YEAR}-{m:02d}-01"
        t1 = f"{YEAR + (m == 12)}-{m % 12 + 1:02d}-01"
        url = (f"{EVENT_URL}?starttime={t0}&endtime={t1}&minmag={MIN_MAG}&format=text"
               f"&minlat={REGION['minlatitude']}&maxlat={REGION['maxlatitude']}"
               f"&minlon={REGION['minlongitude']}&maxlon={REGION['maxlongitude']}")
        text = with_retries(lambda: urllib.request.urlopen(url, timeout=120).read().decode(), f"catalogue {t0}")
        parts.append(pd.read_csv(io.StringIO(text), sep="|"))
    cat = pd.concat(parts, ignore_index=True)
    cat.columns = [c.strip("#").strip() for c in cat.columns]
    cat = cat.rename(columns={"Time": "time", "Latitude": "latitude", "Longitude": "longitude",
                              "Depth/Km": "depth_km", "Magnitude": "magnitude"})
    cat = cat[["EventID", "time", "latitude", "longitude", "depth_km", "magnitude"]]
    cat.to_csv(path, index=False)
    return cat


def choose_chunks(stations, cat, seed=0):
    """Per station: up to EVENT_CHUNKS stretches with an expected P at 120-180 s, RANDOM_CHUNKS at random times;
    no two stretches of a station overlap."""
    path = CACHE / "chunks.csv"
    if path.exists():
        return pd.read_csv(path, keep_default_na=False)
    rng = np.random.default_rng(seed)
    t_year0, t_year1 = UTCDateTime(f"{YEAR}-01-01"), UTCDateTime(f"{YEAR + 1}-01-01")
    origin = np.array([float(UTCDateTime(t)) for t in cat.time])
    rows = []
    for st in stations.itertuples():
        dist = locations2degrees(st.latitude, st.longitude, cat.latitude.to_numpy(), cat.longitude.to_numpy())
        near = np.flatnonzero(dist <= MAX_DISTANCE_DEG)
        hyp_km = np.hypot(dist[near] * 111.19, cat.depth_km.to_numpy()[near])
        p_time = origin[near] + hyp_km / VP_KM_S
        taken = []

        def free(t0):
            return all(abs(t0 - u) >= CHUNK_S for u in taken)

        n_event = 0
        for j in rng.permutation(len(near)):
            if n_event == EVENT_CHUNKS:
                break
            t0 = p_time[j] - rng.uniform(*P_IN_CHUNK_S)
            if t_year0 <= t0 and t0 + CHUNK_S <= t_year1 and free(t0):
                taken.append(t0); n_event += 1
                rows.append({"network": st.network, "station": st.station, "location": st.location,
                             "start": str(UTCDateTime(round(t0))), "kind": "event",
                             "magnitude": float(cat.magnitude.iloc[near[j]]), "distance_deg": float(dist[near[j]])})
        n_random = 0
        while n_random < RANDOM_CHUNKS:
            t0 = float(t_year0) + rng.uniform(0, float(t_year1) - float(t_year0) - CHUNK_S)
            if free(t0):
                taken.append(t0); n_random += 1
                rows.append({"network": st.network, "station": st.station, "location": st.location,
                             "start": str(UTCDateTime(round(t0))), "kind": "random", "magnitude": np.nan,
                             "distance_deg": np.nan})
    df = pd.DataFrame(rows)
    df["part"] = np.where([UTCDateTime(s) >= VAL_FROM for s in df.start], "val", "train")
    df.to_csv(path, index=False)
    return df


def chunk_path(net, sta, start):
    return CACHE / "mseed" / f"{net}.{sta}" / f"{UTCDateTime(start).strftime('%Y%m%dT%H%M%S')}.mseed"


def fetch_waveforms(chunks, workers=8):
    """One miniSEED per stretch, cached; a stretch the server has no data for leaves a .nodata file."""
    def fetch(r):
        path = chunk_path(r.network, r.station, r.start)
        if path.exists() or path.with_suffix(".nodata").exists():
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        t0 = UTCDateTime(r.start)
        try:
            st = with_retries(lambda: _client().get_waveforms(r.network, r.station, r.location or "--", "HH?",
                                                              t0 - 1, t0 + CHUNK_S + 1), f"{r.station} {r.start}")
        except FDSNNoDataException:
            path.with_suffix(".nodata").touch()
            return None
        except Exception as exc:
            print(f"  {r.station} {r.start}: failed ({type(exc).__name__}: {exc})", flush=True)
            return (r.station, r.start)
        part = path.with_suffix(".part")
        st.write(str(part), format="MSEED")
        part.rename(path)
        return None

    t0, failed = time.time(), []
    rows = list(chunks.itertuples())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, r) for r in rows]
        for k, f in enumerate(as_completed(futures), 1):
            if f.result() is not None:
                failed.append(f.result())
            if k % 500 == 0 or k == len(rows):
                print(f"  waveforms: {k}/{len(rows)} stretches ({time.time() - t0:.0f} s)", flush=True)
    if failed:
        raise RuntimeError(f"{len(failed)} stretches failed, rerun to fetch them: {sorted(failed)[:20]} ...")


def chunk_array(net, sta, start):
    """(CHUNK_N, 3) float array, E N Z, from `start`; NaN where there is no data (None if no file)."""
    path = chunk_path(net, sta, start)
    if not path.exists():
        return None
    st = read(str(path))
    st.merge(method=1, fill_value=None)
    t0 = UTCDateTime(start)
    out = np.full((CHUNK_N, 3), np.nan, dtype=np.float32)
    for c, names in enumerate((("E", "2"), ("N", "1"), ("Z",))):
        tr = next((t for t in st if t.stats.channel[-1] in names and abs(t.stats.sampling_rate - SR) < 1e-6), None)
        if tr is None:
            continue
        tr = tr.copy()
        tr.trim(t0, t0 + CHUNK_S, pad=True, fill_value=None, nearest_sample=True)
        k = int(round((tr.stats.starttime - t0) * SR))
        data = np.ma.filled(np.ma.masked_invalid(np.ma.asarray(tr.data, dtype=np.float64)), np.nan)
        lo, hi = max(k, 0), min(k + len(data), CHUNK_N)
        out[lo:hi, c] = data[lo - k:hi - k]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print("stations ...", flush=True)
    stations = select_stations()
    print(f"{len(stations)} stations, {stations.test_traces.sum()} of the test set's earthquake traces", flush=True)
    cat = catalogue()
    print(f"catalogue {YEAR}: {len(cat)} events with M >= {MIN_MAG}", flush=True)
    chunks = choose_chunks(stations, cat)
    print(f"{len(chunks)} stretches: {chunks.kind.value_counts().to_dict()}, {chunks.part.value_counts().to_dict()}",
          flush=True)
    fetch_waveforms(chunks, args.workers)
    print("done", flush=True)


if __name__ == "__main__":
    main()
