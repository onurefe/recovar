"""
Datasets made here record their sampling rate, in Hz, in the "sampling_rate" attribute of
their HDF5 file; train_test_environment.detector reads it from there. Resampling happens only here,
when a dataset is made.
"""
import h5py

ATTRIBUTE = "sampling_rate"


def get_sampling_rate(hdf5_path):
    """The recorded sampling rate, or None if the file doesn't record one."""
    with h5py.File(hdf5_path, "r") as f:
        rate = f.attrs.get(ATTRIBUTE)
    return None if rate is None else float(rate)


def set_sampling_rate(hdf5_path, rate):
    """Records the sampling rate of a dataset, e.g. one made before datasets recorded it."""
    with h5py.File(hdf5_path, "a") as f:
        f.attrs[ATTRIBUTE] = float(rate)
