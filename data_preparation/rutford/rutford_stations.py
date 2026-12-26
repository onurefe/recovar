"""
Several Rutford stations side by side, for models that take more than one station's components.

A station's neighbours are the stations nearest to it horizontally (about 1.0 km for the nearest,
1.4 km for the second). stacked() puts their components next to the station's own on the
station's sample grid: (E, N, Z) of the station, then of its nearest neighbour, and so on.
"""
import functools

import numpy as np

from .build_rutford_continuous import OUT as CONTINUOUS
from .build_rutford_training import SR, station_arrays
from .rutford_catalogue import load_catalogue


def by_distance(day):
    """{station: every other station with a file on `day`, nearest first}."""
    _, s = load_catalogue()
    have = {p.stem for p in (CONTINUOUS / day).glob("*.mseed")}
    s = s[s.name.isin(have)].reset_index(drop=True)
    x = (s.lon - s.lon.mean()) * 111.32 * np.cos(np.radians(s.lat.mean()))
    y = (s.lat - s.lat.mean()) * 110.57
    d = np.hypot(x.values[:, None] - x.values[None], y.values[:, None] - y.values[None])
    return {s.name[i]: [s.name[j] for j in np.argsort(d[i]) if j != i] for i in range(len(s))}


@functools.lru_cache(maxsize=3)     # ~1 GB each; the machine has little memory to spare
def load(day, station):
    """(start time, (n, 3) int32 samples with gaps zeroed, (n,) gap mask), or None if unusable."""
    got = station_arrays(CONTINUOUS / day / f"{station}.mseed")
    if got is None:
        return None
    t0, x = got
    gap = np.ma.getmaskarray(x).any(axis=1)
    raw = np.where(gap[:, None], 0, np.ma.getdata(x)).astype(np.int32)
    return t0, raw, gap


def group(day, station, n_stations, neighbours=None):
    """The station and its n_stations - 1 nearest usable neighbours, or None if it is unusable."""
    if load(day, station) is None:
        return None
    neighbours = by_distance(day)[station] if neighbours is None else neighbours
    chosen = [station]
    for other in neighbours:
        if len(chosen) == n_stations:
            break
        if load(day, other) is not None:
            chosen.append(other)
    return chosen


def stacked(day, stations):
    """
    (start time, (n, 3 * len(stations)) int32 samples, (n,) gap mask) on the first station's
    sample grid. The gap mask is set wherever any of the stations has a gap or no data.
    """
    t0, raw0, gap0 = load(day, stations[0])
    n = len(raw0)
    raws, gap = [raw0], gap0.copy()
    for station in stations[1:]:
        t, r, g = load(day, station)
        shift = int(round((t0 - t) * SR))       # first station's sample i is this one's i + shift
        out, missing = np.zeros_like(raw0), np.ones(n, dtype=bool)
        lo, hi = max(0, -shift), min(n, len(r) - shift)
        if hi > lo:
            out[lo:hi] = r[lo + shift:hi + shift]
            missing[lo:hi] = g[lo + shift:hi + shift]
        raws.append(out)
        gap |= missing
    return t0, np.concatenate(raws, axis=1), gap
