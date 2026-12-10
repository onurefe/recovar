"""
Sorts the located events that are not in the ISC catalogue (associate.py, inspect_events.py):

  in EMSC        an EMSC event (which also carries AFAD's) within MATCH_TIME_S and MATCH_DISTANCE_KM
  mislocated     an ISC or EMSC origin within MATCH_TIME_S but farther away: probably the same
                 event, located poorly from P picks alone
  new            in neither catalogue. Graded A when picked at 6 or more stations with a pick
                 residual RMS under 0.5 s, B otherwise.

    python -m aic_coupling.crosscheck --threshold 0.45
"""
import argparse

import numpy as np
import pandas as pd
from obspy import UTCDateTime

from .build_balikesir_dataset import CACHE, START
from .scan_continuous import OUT as SCAN

MATCH_TIME_S, MATCH_DISTANCE_KM = 3.0, 25.0
REGION = "minlatitude=38.4&maxlatitude=40.1&minlongitude=27.2&maxlongitude=29.4"


def km_between(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def emsc(hours):
    path = CACHE / f"emsc_{hours}h.txt"
    if not path.exists():
        import urllib.request
        end = START + 3600 * hours
        url = (f"https://www.seismicportal.eu/fdsnws/event/1/query?starttime={(START - 120).isoformat()}"
               f"&endtime={end.isoformat()}&{REGION}&format=text&limit=20000")
        path.write_bytes(urllib.request.urlopen(url, timeout=300).read())
    d = pd.read_csv(path, sep="|")
    d.columns = [c.strip().lstrip("#").strip() for c in d.columns]
    d["timestamp"] = [float(UTCDateTime(t)) for t in d["Time"]]
    return d.rename(columns={"Latitude": "latitude", "Longitude": "longitude", "Magnitude": "magnitude",
                             "Author": "author"})


def run(threshold, hours, tag=None):
    tag = tag or f"thr{threshold:g}"
    ev = pd.read_csv(SCAN / f"events_{tag}_inspected.csv")       # carries s_ghost from flag_ghosts
    assign = pd.read_csv(SCAN / f"assignments_{tag}.csv")
    rms = assign[assign.phase == "P"].groupby("event_idx").residual.apply(lambda r: float(np.sqrt(np.mean(r ** 2))))
    ev["pick_residual_rms_s"] = ev.idx.map(rms)
    isc = pd.read_csv(SCAN / "catalogue.csv")
    em = emsc(hours)
    print(f"EMSC: {len(em)} events in the interval (authors {em.author.value_counts().to_dict()}); ISC: {len(isc)}")

    status, near = [], []
    for _, e in ev.iterrows():
        if not e.new:
            status.append("in ISC"); near.append(np.nan); continue
        if e.s_ghost:
            status.append("S ghost"); near.append(np.nan); continue
        dt_em = em.timestamp.to_numpy() - e.time
        d_em = km_between(e.latitude, e.longitude, em.latitude.to_numpy(), em.longitude.to_numpy())
        dt_isc = isc.timestamp.to_numpy() - e.time
        if np.any((np.abs(dt_em) <= MATCH_TIME_S) & (d_em <= MATCH_DISTANCE_KM)):
            status.append("in EMSC")
        elif np.any(np.abs(dt_em) <= MATCH_TIME_S) or np.any(np.abs(dt_isc) <= MATCH_TIME_S):
            status.append("mislocated")
        elif e.n_stations >= 6 and e.pick_residual_rms_s < 0.5:
            status.append("new (A)")
        else:
            status.append("new (B)")
        near.append(min(np.min(np.abs(dt_em)), np.min(np.abs(dt_isc))))
    ev["status"] = status
    ev["nearest_any_catalogue_s"] = near
    ev.to_csv(SCAN / f"events_{tag}_crosschecked.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nLocated events by status:")
    print(ev.status.value_counts().to_string())
    new = ev[ev.status.str.startswith("new")].sort_values(["status", "n_stations", "magnitude_est"],
                                                          ascending=[True, False, False])
    print(f"\nNew events: {len(new)}; estimated magnitude median {new.magnitude_est.median():.2f}, "
          f"range {new.magnitude_est.min():.1f}-{new.magnitude_est.max():.1f}")
    print(new.groupby("status").magnitude_est.describe()[["count", "min", "50%", "max"]].round(2).to_string())
    cols = ["status", "origin_time", "latitude", "longitude", "depth", "n_stations", "pick_residual_rms_s",
            "magnitude_est", "nearest_any_catalogue_s"]
    print(new[cols].round(2).to_string(index=False))
    print(f"\nWrote events_{tag}_crosschecked.csv to {SCAN}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--hours", type=int, default=12)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    run(args.threshold, args.hours, args.tag)
