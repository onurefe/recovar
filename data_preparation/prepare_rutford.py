"""
Builds a STEAD-format dataset of Rutford Ice Stream icequakes (West Antarctica) and noise,
and registers it under CUSTOM_DATASETS. The settings are under PREPARE_RUTFORD in settings.json.

    python -m data_preparation.prepare_rutford

Events: the icequake catalog of Kufner et al., UK Polar Data Centre, GB/NERC/BAS/PDC/01432
(doi:10.5285/54757cbe-0b13-4385-8b31-4dfaa1dab55e; 227,029 events, ML -2.0 to -0.3,
Nov 2018 - Feb 2019). It has hypocentres but no picks, so arrivals are predicted with VP and VS.
Waveforms: network 9B (BEAMISH), 1000 Hz, 4.5 Hz geophones, from EarthScope. GH1 points north
and GH2 east. Station coordinates are those of the catalog's station list.

The catalog and station list are downloaded into OUTPUT_DIR/bas_catalog on the first run.
An interrupted build continues where it stopped when run again with the same settings.
"""
import json
import urllib.request
from pathlib import Path

import pandas as pd
from obspy import UTCDateTime

from train_test_environment import SETTINGS_PATH
from .event_catalog_processor import EventCatalogPreprocessor

RAMADDA = "https://ramadda.data.bas.ac.uk/repository/entry/get/{name}?entryid=synth:b809a040-8305-4bc5-baff-76aa2b823734:{path}"
CATALOG_FILES = {
    "RutfordIceStream_Icequakes_2018-19.txt": "L1J1dGZvcmRJY2VTdHJlYW1fSWNlcXVha2VzXzIwMTgtMTkudHh0",
    "RutfordIceStream_SeismicStations_2018-19.txt": "L1J1dGZvcmRJY2VTdHJlYW1fU2Vpc21pY1N0YXRpb25zXzIwMTgtMTkudHh0",
    "README.txt": "L1JFQURNRS50eHQ=",
}
DATASELECT_URL = "https://service.earthscope.org/fdsnws/dataselect/1/query"
NETWORK = "9B"
CHANNELS = {"E": "GH2", "N": "GH1", "Z": "GHZ"}


def download_catalog(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, path in CATALOG_FILES.items():
        target = folder / name
        if not target.exists():
            print(f"Downloading {name}")
            tmp = target.with_name(name + ".tmp")
            urllib.request.urlretrieve(RAMADDA.format(name=name, path=path), tmp)
            tmp.rename(target)


def load_catalog(folder):
    catalog = pd.read_csv(folder / "RutfordIceStream_Icequakes_2018-19.txt", sep=r"\s+", dtype={"ids": str},
                          usecols=["ids", "abs_time", "lon", "lat", "depth(km)", "ML"])
    return catalog.rename(columns={"ids": "event_id", "abs_time": "time", "depth(km)": "depth_km",
                                   "ML": "magnitude"})


def load_stations(folder):
    stations = pd.read_csv(folder / "RutfordIceStream_SeismicStations_2018-19.txt", sep=r"\s+")
    julian = lambda s: UTCDateTime(year=int(s[:4]), julday=int(s[5:]))
    return pd.DataFrame({
        "station": stations["name"], "lon": stations["lon"], "lat": stations["lat"],
        "elevation_m": stations["ele"],
        # Days of the first and last recording; the whole last day is included.
        "start": [str(julian(s)) for s in stations["start"]],
        "end": [str(julian(s) + 86400) for s in stations["end"]],
    })


def main():
    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    s = settings["PREPARE_RUTFORD"]

    output_dir = Path(s["OUTPUT_DIR"])
    catalog_dir = output_dir / "bas_catalog"
    download_catalog(catalog_dir)
    catalog = load_catalog(catalog_dir)

    times = pd.to_datetime(catalog["time"], utc=True, format="ISO8601")
    start, end = pd.Timestamp(s["START"], tz="UTC"), pd.Timestamp(s["END"], tz="UTC")
    events = catalog[(times >= start) & (times < end)]
    if s["MAX_EVENTS"] is not None and len(events) > s["MAX_EVENTS"]:
        events = events.sample(n=s["MAX_EVENTS"], random_state=s["SEED"]).sort_index()
    print(f"{len(events)} of the catalog's {len(catalog)} events, from {start:%Y-%m-%d} to {end:%Y-%m-%d}.")

    # Noise windows avoid every catalogued event near the period, not only the selected ones.
    margin = pd.Timedelta(hours=1)
    nearby = catalog[(times >= start - margin) & (times < end + margin)]

    waveforms_path = output_dir / f"{s['NAME']}_waveforms.hdf5"
    metadata_path = output_dir / f"{s['NAME']}_metadata.csv"
    EventCatalogPreprocessor(
        catalog=nearby,
        events=events,
        stations=load_stations(catalog_dir),
        output_hdf5_path=waveforms_path,
        output_metadata_csv_path=metadata_path,
        dataselect_url=DATASELECT_URL,
        network=NETWORK,
        channels=CHANNELS,
        trace_length=s["TRACE_LENGTH"],
        sampling_rate=s["SAMPLING_RATE"],
        vp=s["VP"],
        vs=s["VS"],
        stations_per_event=s["STATIONS_PER_EVENT"],
        max_distance=s["MAX_DISTANCE"],
        noise_ratio=s["NOISE_RATIO"],
        noise_period=(str(UTCDateTime(start.to_pydatetime())), str(UTCDateTime(end.to_pydatetime()))),
        seed=s["SEED"],
    ).run()

    settings["CUSTOM_DATASETS"][s["NAME"]] = {"metadata": str(metadata_path), "waveforms": str(waveforms_path)}
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=4)
        f.write("\n")
    print(f"Registered {s['NAME']} under CUSTOM_DATASETS in {SETTINGS_PATH}.")


if __name__ == "__main__":
    main()
