"""
Builds STEAD-format datasets of stations from their continuous MSEED data and a phase pick
catalog, as <OUTPUT_DIR>/<station>_continuous_{waveforms.hdf5,metadata.csv}. The settings
are under PREPARE_STATIONS in settings.json.

    python -m data_preparation.prepare_stations
"""
import os

from train_test_environment.config import settings
from .continuous_data_processor import ContinuousDataPreprocessor


def main():
    s = settings()["PREPARE_STATIONS"]

    def output_paths(station):
        return (os.path.join(s["OUTPUT_DIR"], f"{station}_continuous_waveforms.hdf5"),
                os.path.join(s["OUTPUT_DIR"], f"{station}_continuous_metadata.csv"))

    # Check every station before building any. The preprocessor appends to its output files,
    # so an existing dataset would get the new windows mixed into it.
    for station in s["STATIONS"]:
        station_dir = os.path.join(s["WAVEFORMS_DIR"], station)  # one folder per station
        if not os.path.isdir(station_dir):
            raise FileNotFoundError(f"No waveform folder for station {station}: {station_dir}")
        for path in output_paths(station):
            if os.path.exists(path):
                raise FileExistsError(f"{path} already exists; remove it or change PREPARE_STATIONS.OUTPUT_DIR")

    os.makedirs(s["OUTPUT_DIR"], exist_ok=True)
    for station in s["STATIONS"]:
        waveforms_path, metadata_path = output_paths(station)
        preprocessor = ContinuousDataPreprocessor(
            catalog_csv=s["CATALOG_CSV"],
            output_hdf5_path=waveforms_path,
            output_metadata_csv_path=metadata_path,
            window_length=s["WINDOW_LENGTH"],
            sampling_rate=s["SAMPLING_RATE"],
            freqmin=s["FREQMIN"],
            freqmax=s["FREQMAX"],
        )
        preprocessor.process_station(os.path.join(s["WAVEFORMS_DIR"], station))


if __name__ == "__main__":
    main()
