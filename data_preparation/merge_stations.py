"""
Merges the CUSTOM_DATASETS entries listed under MERGE_STATIONS in settings.json into one
dataset, and registers it under CUSTOM_DATASETS.

    python -m data_preparation.merge_stations
"""
import json

from train_test_environment import SETTINGS_PATH
from .merge_datasets import merge_datasets


def main():
    with open(SETTINGS_PATH) as f:
        settings = json.load(f)
    custom = settings["CUSTOM_DATASETS"]
    s = settings["MERGE_STATIONS"]

    dataset_configs = [{"name": name,
                        "metadata_path": custom[name]["metadata"],
                        "waveforms_path": custom[name]["waveforms"]}
                       for name in s["DATASETS"]]
    metadata_path, waveforms_path = merge_datasets(dataset_configs, s["NAME"], s["OUTPUT_DIR"])

    custom[s["NAME"]] = {"metadata": metadata_path, "waveforms": waveforms_path}
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=4)
        f.write("\n")


if __name__ == "__main__":
    main()
