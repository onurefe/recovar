"""
Builds a STEAD-format dataset of event and noise windows from a catalog of hypocentres,
with the waveforms requested from an FDSN dataselect service. Meant for catalogs that give
locations but no per-station picks, such as icequake catalogs.

    - Earthquake traces: each event at its nearest operating stations. P and S arrivals are
      predicted from the hypocentre with constant velocities, and the P arrival is placed at a
      random point of the trace's first half.
    - Noise traces: windows at the same stations, from the same period, in which no event of
      the whole catalog has a predicted arrival at that station. Events missing from the
      catalog can still be in them.

Traces are resampled to the target rate with an anti-aliasing filter (scipy's resample_poly)
and stored unfiltered, as (timesteps, 3) in E, N, Z order, in raw counts. The HDF5 file
records its sampling rate.

An interrupted build continues where it stopped: the traces to make are fixed by the inputs
and the seed, and those already in the HDF5 file are skipped.
"""
import http.client
import io
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read
from scipy.signal import resample_poly

from .sampling_rate import ATTRIBUTE as SAMPLING_RATE_ATTRIBUTE

COMPONENTS = ("E", "N", "Z")        # channel order of STEAD traces
FDSN_TIME = "%Y-%m-%dT%H:%M:%S.%f"
PADDING = 1.0                       # seconds requested on both sides, so resampling edges are cut off
P_POSITION = (0.15, 0.45)           # share of the trace before the P arrival, drawn uniformly
NOISE_CLEARANCE = (2.0, 1.0)        # seconds free of predicted arrivals before and after a noise window
EARTH_RADIUS = 6371.0               # km
REQUEST_TIMEOUT = 180               # seconds without data before a request is retried


class EventCatalogPreprocessor:
    def __init__(self,
                 catalog,
                 events,
                 stations,
                 output_hdf5_path,
                 output_metadata_csv_path,
                 dataselect_url,
                 network,
                 channels,
                 location="--",
                 trace_length=12.0,
                 sampling_rate=500.0,
                 vp=3.84,
                 vs=1.92,
                 stations_per_event=3,
                 max_distance=5.0,
                 noise_ratio=1.0,
                 noise_period=None,
                 seed=0,
                 traces_per_request=50,
                 download_threads=4):
        """
        Args:
            catalog: DataFrame of every catalogued event: event_id, time (UTC, ISO string),
                lon, lat, depth_km (below sea level) and magnitude. Noise windows avoid all of them.
            events: the rows of catalog to make earthquake traces of.
            stations: DataFrame with station, lon, lat, elevation_m (above sea level), and
                start and end (UTC) of the station's recording.
            dataselect_url: FDSN dataselect query URL, e.g. https://service.earthscope.org/fdsnws/dataselect/1/query
            network, location: FDSN codes; "--" is the empty location code.
            channels: channel code of each component, e.g. {"E": "HHE", "N": "HHN", "Z": "HHZ"}.
            trace_length: seconds. sampling_rate: Hz, of the stored traces.
            vp, vs: km/s, for the predicted arrivals.
            stations_per_event: the nearest operating stations used for each event...
            max_distance: ...within this hypocentral distance, km.
            noise_ratio: noise traces per earthquake trace.
            noise_period: (start, end) UTC of the noise windows; by default, that of `events`.
        """
        self.catalog = _with_epoch(catalog)
        self.events = _with_epoch(events)
        self.stations = stations.reset_index(drop=True).copy()
        self.stations["start_epoch"] = [UTCDateTime(t).timestamp for t in self.stations["start"]]
        self.stations["end_epoch"] = [UTCDateTime(t).timestamp for t in self.stations["end"]]
        self.output_hdf5_path = Path(output_hdf5_path)
        self.output_metadata_csv_path = Path(output_metadata_csv_path)
        self.dataselect_url = dataselect_url
        self.network = network
        self.channels = channels
        self.location = location
        self.trace_length = float(trace_length)
        self.sampling_rate = float(sampling_rate)
        self.vp, self.vs = float(vp), float(vs)
        self.stations_per_event = stations_per_event
        self.max_distance = float(max_distance)
        self.noise_ratio = float(noise_ratio)
        if noise_period is None:
            self.noise_period = (float(self.events["epoch"].min()), float(self.events["epoch"].max()))
        else:
            self.noise_period = tuple(UTCDateTime(t).timestamp for t in noise_period)
        self.seed = seed
        self.traces_per_request = traces_per_request
        self.download_threads = download_threads
        self.n_samples = int(round(self.trace_length * self.sampling_rate))

    # ----------------------------------------------------------------------------------
    # Which traces to make
    # ----------------------------------------------------------------------------------

    def plan(self):
        """Metadata of every trace to make, earthquake traces first. Deterministic."""
        rng = np.random.default_rng(self.seed)
        eq = self._plan_earthquakes(rng)
        no = self._plan_noise(eq, rng)
        return pd.concat([eq, no], ignore_index=True)

    def _distances(self, events):
        """Hypocentral distances in km, shape (events, stations)."""
        s = self.stations
        epicentral = _epicentral_km(events["lon"].to_numpy()[:, None], events["lat"].to_numpy()[:, None],
                                    s["lon"].to_numpy()[None, :], s["lat"].to_numpy()[None, :])
        vertical = events["depth_km"].to_numpy()[:, None] + s["elevation_m"].to_numpy()[None, :] / 1000.0
        return np.sqrt(epicentral ** 2 + vertical ** 2)

    def _operating(self, t0, t1):
        """Boolean mask, shape (len(t0), stations): the station recorded all of [t0, t1]."""
        s = self.stations
        return (s["start_epoch"].to_numpy()[None, :] <= np.asarray(t0)[:, None]) & \
               (np.asarray(t1)[:, None] <= s["end_epoch"].to_numpy()[None, :])

    def _plan_earthquakes(self, rng):
        ev = self.events
        d = self._distances(ev)
        d[~self._operating(ev["epoch"] - self.trace_length, ev["epoch"] + self.trace_length)] = np.inf
        d[d > self.max_distance] = np.inf

        rows = []
        for i, e in enumerate(ev.itertuples()):
            for j in np.argsort(d[i])[:self.stations_per_event]:
                if not np.isfinite(d[i, j]):
                    break
                tp, ts = d[i, j] / self.vp, d[i, j] / self.vs
                p_position = rng.uniform(*P_POSITION) * self.trace_length
                p_sample = int(round(p_position * self.sampling_rate))
                s_sample = int(round((p_position + ts - tp) * self.sampling_rate))
                if s_sample >= self.n_samples:
                    continue
                station = self.stations.iloc[j]
                rows.append({
                    "trace_name": f"{self.network}.{station.station}.{e.event_id}_EV",
                    "trace_category": "earthquake_local",
                    "source_id": f"ev{e.event_id}",
                    "trace_start_time": str(UTCDateTime(e.epoch + tp - p_position)),
                    "p_arrival_sample": p_sample,
                    "s_arrival_sample": s_sample,
                    "source_origin_time": e.time,
                    "source_latitude": e.lat,
                    "source_longitude": e.lon,
                    "source_depth_km": e.depth_km,
                    "source_magnitude": e.magnitude,
                    "source_distance_km": round(float(d[i, j]), 4),
                    **self._receiver(station),
                })
        return pd.DataFrame(rows)

    def _plan_noise(self, eq, rng):
        n_noise = int(round(self.noise_ratio * len(eq)))
        if n_noise == 0:
            return pd.DataFrame()

        # Predicted P and S arrivals of every catalogued event, per station, sorted.
        d = self._distances(self.catalog)
        origin = self.catalog["epoch"].to_numpy()[:, None]
        arrivals = np.sort(np.concatenate([origin + d / self.vp, origin + d / self.vs]), axis=0)

        station_index = {name: j for j, name in enumerate(self.stations["station"])}
        before, after = NOISE_CLEARANCE
        lo, hi = self.noise_period[0], self.noise_period[1] - self.trace_length
        rows, used = [], set()
        for k in range(n_noise):
            name = eq["receiver_code"].iloc[k % len(eq)]
            j = station_index[name]
            station = self.stations.iloc[j]
            for _ in range(1000):
                t0 = float(rng.uniform(lo, hi))
                t0 = round(t0 * self.sampling_rate) / self.sampling_rate
                if not (station.start_epoch <= t0 and t0 + self.trace_length <= station.end_epoch):
                    continue
                a = np.searchsorted(arrivals[:, j], t0 - before)
                b = np.searchsorted(arrivals[:, j], t0 + self.trace_length + after)
                trace_name = f"{self.network}.{name}.{UTCDateTime(t0).strftime('%Y%m%dT%H%M%S%f')}_NO"
                if a == b and trace_name not in used:
                    used.add(trace_name)
                    rows.append({
                        "trace_name": trace_name,
                        "trace_category": "noise",
                        "source_id": trace_name,
                        "trace_start_time": str(UTCDateTime(t0)),
                        **self._receiver(station),
                    })
                    break
        if len(rows) < n_noise:
            print(f"Found {len(rows)} of {n_noise} noise windows free of catalogued arrivals.")
        return pd.DataFrame(rows)

    def _receiver(self, station):
        return {"receiver_code": station.station, "network_code": self.network,
                "receiver_latitude": station.lat, "receiver_longitude": station.lon,
                "receiver_elevation_m": station.elevation_m}

    # ----------------------------------------------------------------------------------
    # Making them
    # ----------------------------------------------------------------------------------

    def run(self):
        """Downloads and writes every planned trace missing from the HDF5 file, then the metadata."""
        plan = self.plan()
        n_eq = int((plan["trace_category"] == "earthquake_local").sum())
        print(f"Planned {n_eq} earthquake and {len(plan) - n_eq} noise traces.")

        self.output_hdf5_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(self.output_hdf5_path, "a") as h5:
            recorded = h5.attrs.get(SAMPLING_RATE_ATTRIBUTE)
            if recorded is not None and float(recorded) != self.sampling_rate:
                raise ValueError(f"{self.output_hdf5_path} holds traces at {recorded} Hz, not {self.sampling_rate} Hz.")
            h5.attrs[SAMPLING_RATE_ATTRIBUTE] = self.sampling_rate
            data = h5.require_group("data")

            todo = plan[~plan["trace_name"].isin(set(data.keys()))]
            if len(todo) < len(plan):
                print(f"{len(plan) - len(todo)} traces are already in {self.output_hdf5_path}.")
            batches = [todo.iloc[i:i + self.traces_per_request]
                       for i in range(0, len(todo), self.traces_per_request)]

            written = missing = 0
            with ThreadPoolExecutor(self.download_threads) as pool:
                futures = {pool.submit(self._fetch, batch): batch for batch in batches}
                for future in as_completed(futures):
                    batch, stream = futures[future], future.result()
                    for row in batch.itertuples():
                        x = self._trace(stream, row)
                        if x is None:
                            missing += 1
                            continue
                        data.create_dataset(row.trace_name, data=x)
                        written += 1
                    h5.flush()
                    print(f"  {written + missing}/{len(todo)}: {written} written, "
                          f"{missing} without complete data")
            present = set(data.keys())

        metadata = plan[plan["trace_name"].isin(present)]
        metadata.to_csv(self.output_metadata_csv_path, index=False)
        n_eq = int((metadata["trace_category"] == "earthquake_local").sum())
        print(f"{self.output_metadata_csv_path}: {n_eq} earthquake and {len(metadata) - n_eq} noise traces.")
        return metadata

    def _fetch(self, batch):
        """One dataselect request for every channel of every trace in the batch."""
        lines = []
        for row in batch.itertuples():
            t0 = UTCDateTime(row.trace_start_time) - PADDING
            t1 = t0 + self.trace_length + 2 * PADDING
            for c in COMPONENTS:
                lines.append(f"{self.network} {row.receiver_code} {self.location} {self.channels[c]} "
                             f"{t0.strftime(FDSN_TIME)} {t1.strftime(FDSN_TIME)}")
        request = urllib.request.Request(self.dataselect_url, data="\n".join(lines).encode())
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
                    body = response.read()
                return read(io.BytesIO(body)) if body else Stream()
            except urllib.error.HTTPError as e:
                if e.code in (204, 404):  # no data
                    return Stream()
                error = e
            except (OSError, http.client.HTTPException) as e:  # timeouts, dropped connections
                error = e
            if attempt == 4:
                raise error
            wait = 10 * 2 ** attempt
            print(f"  request for {len(batch)} traces failed ({error!r}); retrying in {wait} s", flush=True)
            time.sleep(wait)

    def _trace(self, stream, row):
        """The (timesteps, 3) trace of one row, or None if any channel has a gap or is missing."""
        t0 = UTCDateTime(row.trace_start_time)
        components = []
        for c in COMPONENTS:
            sel = stream.select(station=row.receiver_code, channel=self.channels[c]).slice(
                t0 - PADDING, t0 + self.trace_length + PADDING)
            try:
                sel.merge(method=1, fill_value=None)  # overlapping requests return the same records twice
            except Exception:
                return None
            if len(sel) != 1 or np.ma.is_masked(sel[0].data):
                return None
            tr = sel[0]
            x = tr.data.astype(np.float64)
            x -= x.mean()
            up, down = Fraction(self.sampling_rate / tr.stats.sampling_rate).limit_denominator(1000).as_integer_ratio()
            x = resample_poly(x, up, down) if (up, down) != (1, 1) else x
            i0 = int(round((t0 - tr.stats.starttime) * self.sampling_rate))
            if i0 < 0 or i0 + self.n_samples > len(x):
                return None
            components.append(x[i0:i0 + self.n_samples])
        return np.stack(components, axis=-1).astype(np.float32)


def _with_epoch(events):
    events = events.reset_index(drop=True).copy()
    times = pd.to_datetime(events["time"], utc=True, format="ISO8601")
    events["epoch"] = (times - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    return events


def _epicentral_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS * np.arcsin(np.sqrt(a))
