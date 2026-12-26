"""
QuakeMigrate at the Rutford Ice Stream (network 9B), with two interchangeable onset functions:

  stalta   QuakeMigrate's own STA/LTA, the recipe of the published catalogues (settings of
           Lee et al. 2026 at the same ice stream: P 10-200 Hz, STA/LTA 0.01/0.25 s on Z;
           S 10-175 Hz, 0.05/0.5 s on the horizontals; centred), at 500 Hz.
  recovar  RECOVAR's agreement curve (scan_rutford.py), the same curve serving as P and S
           onset, scaled so noise sits near 1 like an STA/LTA ratio:
           1 + max(q, 0) / median(positive q of the station-day), at 125 Hz.

Everything else is shared: stations (catalogue coordinates), a homogeneous ice model
(vp 3.841, vs 1.970 km/s; Kufner et al. 2021), the grid, and the trigger and locate settings
(marginal window 0.2 s, 0.4 s between events, as in Lee et al. 2026; QuakeMigrate's default
4 s would drop events in bursts, as the 2021 catalogue does).

Null test (--shuffle SEED): every station's onset is shifted in time by its own random offset
(10-100 s, circular), so arrivals of real events no longer line up across stations. Events
triggered and located from shifted onsets are chance alignments; their rate calibrates the
trigger threshold of each onset to the same false-event rate.

Runs in the QuakeMigrate environment (no TensorFlow there):

    python -m experiment_scripts.rutford.rutford_qm lut
    python -m experiment_scripts.rutford.rutford_qm detect  --onset stalta  --start 2019-01-20T00:00 --end 2019-01-21T00:00
    python -m experiment_scripts.rutford.rutford_qm trigger --onset stalta  --start ... --end ... --mad 8
    python -m experiment_scripts.rutford.rutford_qm locate  --onset stalta  --start ... --end ... --mad 8
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime
from pyproj import Proj

BASE = Path(__file__).resolve().parents[2]
DATA = BASE / "data"
ARCHIVE = DATA / "rutford_continuous"
CURVES = DATA / "rutford_curves"
CATALOGUE = DATA / "rutford_catalogue"
QM = DATA / "rutford_qm"
LUT_FILE = QM / "lut" / "rutford_homogeneous.LUT"
STATION_FILE = QM / "stations.csv"
VP, VS = 3.841, 1.970

# Grid: the array plus ~1.7 km on each side; from 0.5 km above sea level (the surface is at
# ~0.32 km) to 2.6 km below it (the bed is at ~1.8-2.1 km).
NODE_SPACING = [0.15, 0.15, 0.1]          # km
DETECT_DECIMATION = [4, 4, 2]
MARGIN_LON, MARGIN_LAT = 0.08, 0.015      # degrees, ~1.8 and ~1.7 km

# RECOVAR curve geometry (scan_rutford.py): value n at sample 32 (n + 24) - 4 of the day record.
CURVE_SR, CURVE_STEP, CURVE_OFFSET, CURVE_KEEP0 = 1000.0, 32, -4, 24


def station_table():
    s = pd.read_csv(CATALOGUE / "stations.txt", sep=r"\s+")
    st = pd.DataFrame({"Latitude": s.lat, "Longitude": s.lon, "Elevation": s.ele / 1000.0, "Name": s.name})
    STATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    st.to_csv(STATION_FILE, index=False)
    from quakemigrate.io import read_stations
    return read_stations(STATION_FILE)


def make_lut():
    from quakemigrate.lut import compute_traveltimes
    st = station_table()
    lon_c, lat_c = st.Longitude.mean(), st.Latitude.mean()
    grid_spec = {
        "ll_corner": [st.Longitude.min() - MARGIN_LON, st.Latitude.min() - MARGIN_LAT, -0.5],
        "ur_corner": [st.Longitude.max() + MARGIN_LON, st.Latitude.max() + MARGIN_LAT, 2.6],
        "node_spacing": NODE_SPACING,
        "grid_proj": Proj(proj="lcc", lon_0=lon_c, lat_0=lat_c, lat_1=lat_c + 0.05, lat_2=lat_c - 0.05,
                          datum="WGS84", ellps="WGS84", units="km", no_defs=True),
        "coord_proj": Proj(proj="longlat", ellps="WGS84", datum="WGS84", no_defs=True),
    }
    LUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    lut = compute_traveltimes(grid_spec, st, method="homogeneous", phases=["P", "S"], vp=VP, vs=VS,
                              log=True, save_file=str(LUT_FILE))
    print(lut)


def archive():
    from quakemigrate.io import Archive
    a = Archive(archive_path=str(ARCHIVE), stations=station_table(), archive_format="YEAR/JD/STATION")
    a.format = "{year}-{month:02d}-{day:02d}/{station}.mseed"
    return a


def shuffle_offsets(stations, seed, sampling_rate=None):
    rng = np.random.default_rng(seed)
    off = dict(zip(stations, rng.uniform(10.0, 100.0, len(stations))))
    return off if sampling_rate is None else {k: int(round(v * sampling_rate)) for k, v in off.items()}


def make_stalta(shuffle=None):
    from quakemigrate.signal.onsets import STALTAOnset

    class ShuffledSTALTA(STALTAOnset):
        """STA/LTA with each station's onsets rolled by its own offset (null test)."""
        def calculate_onsets(self, data, timespan=None):
            onsets, onset_data = super().calculate_onsets(data, timespan)
            if shuffle is not None:
                off = shuffle_offsets(sorted(set(data.stations)), shuffle, self.sampling_rate)
                keys = [k for k, v in onset_data.availability.items() if v]
                for i, key in enumerate(keys):
                    onsets[i] = np.roll(onsets[i], off[key.split("_")[0]])
            return onsets, onset_data

    onset = ShuffledSTALTA(position="centred", sampling_rate=500)
    onset.phases = ["P", "S"]
    onset.bandpass_filters = {"P": [10, 200, 4], "S": [10, 175, 4]}
    onset.sta_lta_windows = {"P": [0.01, 0.25], "S": [0.05, 0.5]}
    onset.channel_maps = {"P": "*Z", "S": "*[1,2]"}
    return onset


def make_recovar(curves=CURVES, shuffle=None, sampling_rate=125):
    from quakemigrate import util
    from quakemigrate.signal.onsets.base import Onset, OnsetData

    class RecovarOnset(Onset):
        """RECOVAR's agreement curve, read from scan_rutford's files, as P and S onset."""

        def __init__(self):
            super().__init__(sampling_rate=sampling_rate)
            self.phases = ["P", "S"]
            self.channel_maps = {"P": "*Z", "S": "*[1,2]"}
            self._days = {}
            self._pre_pad, self._post_pad = 0.5, 0.0

        def __str__(self):
            return f"RECOVAR agreement onset ({sampling_rate} Hz, shuffle={shuffle})"

        @property
        def pre_pad(self):
            return self._pre_pad

        @pre_pad.setter
        def pre_pad(self, value):
            self._pre_pad = value

        @property
        def post_pad(self):
            return self._post_pad

        @post_pad.setter
        def post_pad(self, value):
            self._post_pad = value

        def gaussian_halfwidth(self, phase):
            return CURVE_STEP / CURVE_SR * self.sampling_rate / 2

        def _day(self, station, day):
            key = (station, day)
            if key not in self._days:
                path = Path(curves) / day / f"{station}.npz"
                if not path.exists():
                    self._days[key] = None
                else:
                    z = np.load(path)
                    q = z["q"].astype(np.float64)
                    pos = q[np.isfinite(q) & (q > 0)]
                    v = 1.0 + np.maximum(q, 0.0) / np.median(pos)          # NaN stays NaN
                    t = (CURVE_OFFSET + CURVE_STEP * (CURVE_KEEP0 + np.arange(len(q)))) / CURVE_SR
                    self._days[key] = (UTCDateTime(str(z["t0"])), t, v)
            return self._days[key]

        def _values(self, station, start, n, offset_s):
            """Onset at start + k / sr (k < n), or None if a quarter of it is missing."""
            t_abs = np.arange(n) / self.sampling_rate
            out = np.full(n, np.nan)
            first = UTCDateTime(start.date)
            for d in range(-1, 3):
                day = first + 86400 * d
                got = self._day(station, day.strftime("%Y-%m-%d"))
                if got is None:
                    continue
                t0, t, v = got
                rel = (start - t0) + t_abs
                if offset_s:
                    rel = np.mod(rel + offset_s, 86400.0)
                m = (rel >= t[0]) & (rel <= t[-1])
                if m.any():
                    out[m] = np.interp(rel[m], t, v)
            if np.isnan(out).mean() > 0.25:
                return None
            return np.nan_to_num(out, nan=1.0)

        def calculate_onsets(self, data, timespan=None):
            n = int(round((data.endtime - data.starttime) * self.sampling_rate)) + 1
            off = shuffle_offsets(sorted(set(data.stations)), shuffle) if shuffle is not None else {}
            onsets, onsets_dict, availability = [], {}, {}
            for phase in self.phases:
                for station in data.stations:
                    v = self._values(station, data.starttime, n, off.get(station, 0.0))
                    availability[f"{station}_{phase}"] = int(v is not None)
                    if v is None:
                        continue
                    onsets_dict.setdefault(station, {})[phase] = v
                    onsets.append(v)
            if sum(availability.values()) == 0:
                raise util.DataAvailabilityException
            onset_data = OnsetData(onsets_dict, self.phases, self.channel_maps, Stream(), availability,
                                   data.starttime, data.endtime, self.sampling_rate)
            return np.stack(onsets, axis=0), onset_data

    return RecovarOnset()


def run_name(args):
    name = args.onset if args.onset == "stalta" or Path(args.curves) == CURVES else f"recovar_{Path(args.curves).name}"
    return name + (f"_shuffle{args.shuffle}" if args.shuffle is not None else "")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["lut", "detect", "trigger", "locate"])
    parser.add_argument("--onset", choices=["stalta", "recovar"])
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--shuffle", type=int)
    parser.add_argument("--mad", type=float, default=8.0, help="trigger threshold in MADs above the median")
    parser.add_argument("--curves", default=str(CURVES))
    parser.add_argument("--threads", type=int, default=20)
    args = parser.parse_args()

    if args.stage == "lut":
        make_lut()
        return

    from quakemigrate import QuakeScan, Trigger
    from quakemigrate.io import read_lut
    onset = make_stalta(args.shuffle) if args.onset == "stalta" else make_recovar(args.curves, args.shuffle)
    run_path = str(QM / "runs")
    lut = read_lut(lut_file=str(LUT_FILE))

    if args.stage == "detect":
        lut.decimate(DETECT_DECIMATION, inplace=True)
        scan = QuakeScan(archive(), lut, onset=onset, run_path=run_path, run_name=run_name(args), log=True)
        scan.timestep = 300.0
        scan.threads = args.threads
        scan.detect(args.start, args.end)

    elif args.stage == "trigger":
        trig = Trigger(lut, run_path=run_path, run_name=run_name(args), log=True, trigger_name=f"mad{args.mad:g}")
        trig.marginal_window = 0.2
        trig.min_event_interval = 0.4
        trig.threshold_method = "mad"
        trig.mad_window_length = 3600.0
        trig.mad_multiplier = args.mad
        trig.plot_trigger_summary = False
        trig.trigger(args.start, args.end, interactive_plot=False)

    elif args.stage == "locate":
        from quakemigrate.signal.pickers import GaussianPicker
        scan = QuakeScan(archive(), lut, onset=onset, run_path=run_path, run_name=run_name(args), log=True,
                         trigger_name=f"mad{args.mad:g}")
        scan.marginal_window = 0.2
        scan.threads = args.threads
        scan.plot_event_summary = False
        picker = GaussianPicker(onset=onset)
        picker.plot_picks = False
        scan.picker = picker
        # locate() doesn't look in a named trigger sub-run, so hand it the triggered events
        # of the requested period as one file.
        events_dir = QM / "runs" / run_name(args) / "trigger" / f"mad{args.mad:g}" / "events"
        trig = pd.concat([pd.read_csv(f) for f in sorted(events_dir.glob("*TriggeredEvents.csv"))])
        t = trig.CoaTime.map(UTCDateTime)
        trig = trig[(t >= UTCDateTime(args.start)) & (t < UTCDateTime(args.end))]
        tag = f"{UTCDateTime(args.start).strftime('%Y%m%dT%H%M%S')}_{UTCDateTime(args.end).strftime('%Y%m%dT%H%M%S')}"
        trigger_file = events_dir / f"selected_{tag}.csv"
        trig.to_csv(trigger_file, index=False)
        print(f"{len(trig)} triggered events to locate", flush=True)
        scan.locate(trigger_file=str(trigger_file))


if __name__ == "__main__":
    main()
