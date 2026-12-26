"""
Data for the detector and the picker alike; nothing here depends on either.

  continuous_data_processor, event_catalog_processor, merge_datasets   STEAD-format datasets from continuous data or
                                                                       event catalogs, and merging them
  prepare_stations, merge_stations, prepare_rutford                    scripts that run them with settings.json
  ingv/, obs/, rutford/, balikesir/                                    the data sets of the experiments
  settings, sampling_rate, sta_lta                                     shared helpers
"""
import importlib

# Imported on first use, so that a helper module can be used without obspy or h5py.
_MODULES = {"ContinuousDataPreprocessor": "continuous_data_processor", "EventCatalogPreprocessor": "event_catalog_processor",
            "get_sampling_rate": "sampling_rate", "set_sampling_rate": "sampling_rate"}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{_MODULES[name]}", __name__), name)
