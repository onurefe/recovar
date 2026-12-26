"""
Datasets, chunks, folds, the preprocessed cache and batch sequences.

A dataset is split into chunks by source_id, so traces of one event never end up in
different chunks. Folds are made of whole chunks. Every chunk is preprocessed once into
fixed batches and stored in a cache file named after the preprocessing settings.
"""
import json
import os
import random
from dataclasses import dataclass

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tensorflow.keras.utils import Sequence

from data_preparation.sampling_rate import ATTRIBUTE as SAMPLING_RATE_ATTRIBUTE
from data_preparation.settings import SETTINGS_PATH, settings
from .config import cache_dir, short_hash

# STEAD and INSTANCE are distributed at 100 Hz and don't record it in their files. Datasets
# made by data_preparation record their rate in SAMPLING_RATE_ATTRIBUTE of their HDF5 file.
PUBLIC_DATASETS_SAMPLING_RATE = 100.0


# --------------------------------------------------------------------------------------
# Raw datasets
# --------------------------------------------------------------------------------------

@dataclass
class RawDataset:
    name: str
    metadata: pd.DataFrame   # standardized: trace_name, source_id, label ("eq"/"no"), picks
    eq_hdf5_path: str
    no_hdf5_path: str
    last_axis: str           # "channels" or "timesteps"
    sampling_rate: float     # Hz
    trace_samples: int       # samples per stored trace

    def samples(self, seconds):
        return int(seconds * self.sampling_rate)


def load_raw_dataset(name):
    s = settings()
    custom = s.get("CUSTOM_DATASETS", {})
    dirs = s["DATASET_DIRECTORIES"]

    if name in custom:
        waveforms = custom[name]["waveforms"]
        return _raw_dataset(name, _parse_stead_metadata(custom[name]["metadata"]),
                            waveforms, waveforms, "channels", _recorded_sampling_rate(waveforms))
    if name == "stead":
        return _raw_dataset(name, _parse_stead_metadata(dirs["STEAD_METADATA_CSV_PATH"]),
                            dirs["STEAD_WAVEFORMS_HDF5_PATH"], dirs["STEAD_WAVEFORMS_HDF5_PATH"],
                            "channels", PUBLIC_DATASETS_SAMPLING_RATE)
    if name == "instance":
        return _raw_dataset(name, _parse_instance_metadata(dirs["INSTANCE_EQ_METADATA_CSV_PATH"],
                                                           dirs["INSTANCE_NOISE_METADATA_CSV_PATH"]),
                            dirs["INSTANCE_EQ_WAVEFORMS_HDF5_PATH"], dirs["INSTANCE_NOISE_WAVEFORMS_HDF5_PATH"],
                            "timesteps", PUBLIC_DATASETS_SAMPLING_RATE)

    raise ValueError(f"Unknown dataset {name!r}: use 'stead', 'instance' or a "
                     f"CUSTOM_DATASETS entry of {SETTINGS_PATH}.")


def _raw_dataset(name, metadata, eq_hdf5_path, no_hdf5_path, last_axis, sampling_rate):
    """A RawDataset whose trace length is read from its first earthquake and noise traces."""
    lengths = set()
    for path, label in ((eq_hdf5_path, "eq"), (no_hdf5_path, "no")):
        trace_names = metadata.loc[metadata.label == label, "trace_name"]
        if len(trace_names):
            with h5py.File(path, "r") as f:
                shape = f["data"][trace_names.iloc[0]].shape
            lengths.add(shape[0] if last_axis == "channels" else shape[-1])
    if len(lengths) != 1:
        raise ValueError(f"{name}: expected one trace length for its earthquake and noise traces, "
                         f"found {sorted(lengths)}.")
    return RawDataset(name, metadata, eq_hdf5_path, no_hdf5_path, last_axis, sampling_rate, lengths.pop())


def _recorded_sampling_rate(hdf5_path):
    with h5py.File(hdf5_path, "r") as f:
        rate = f.attrs.get(SAMPLING_RATE_ATTRIBUTE)
    if rate is None:
        raise ValueError(
            f"{hdf5_path} doesn't record its sampling rate. If its traces are at R Hz, record it with\n"
            f"    python -c \"from data_preparation import set_sampling_rate; "
            f"set_sampling_rate('{hdf5_path}', R)\"")
    return float(rate)


def _parse_stead_metadata(metadata_csv):
    metadata = pd.read_csv(metadata_csv)

    metadata["source_id"] = metadata["source_id"].astype(str)
    metadata.rename({"receiver_code": "station_name"}, axis=1, inplace=True)

    eq_metadata = metadata[metadata.trace_category == "earthquake_local"].copy()
    no_metadata = metadata[metadata.trace_category == "noise"].copy()

    # Noise traces have no source. trace_name is unique, so it serves as their source_id.
    no_metadata["source_id"] = no_metadata["trace_name"]

    eq_metadata["label"] = "eq"
    no_metadata["label"] = "no"

    return pd.concat([eq_metadata, no_metadata])


def _parse_instance_metadata(eq_metadata_csv, no_metadata_csv):
    eq_metadata = pd.read_csv(eq_metadata_csv)
    no_metadata = pd.read_csv(no_metadata_csv)

    eq_metadata["source_id"] = eq_metadata["source_id"].astype(str)
    eq_metadata.rename(
        columns={
            "station_code": "station_name",
            "trace_P_arrival_sample": "p_arrival_sample",
            "trace_S_arrival_sample": "s_arrival_sample",
        },
        inplace=True,
    )
    no_metadata.rename(columns={"station_code": "station_name"}, inplace=True)

    # source_id isn't unique for noise traces; trace_name is.
    no_metadata["source_id"] = no_metadata["trace_name"]

    eq_metadata["label"] = "eq"
    no_metadata["label"] = "no"

    return pd.concat([eq_metadata, no_metadata])


# --------------------------------------------------------------------------------------
# Chunks and folds
# --------------------------------------------------------------------------------------

@dataclass
class Fold:
    train: list
    val: list
    test: list


def assign_folds(cfg):
    """Chunk indexes for the train, val and test part of every fold."""
    chunks = range(cfg.n_chunks)

    if cfg.n_folds > 1:
        kfold = KFold(shuffle=True, random_state=cfg.seed, n_splits=cfg.n_folds)
        train_val, test = zip(*kfold.split(chunks))
    else:
        chunk_list = list(chunks)
        random.seed(cfg.seed)
        random.shuffle(chunk_list)
        n_train_val = int(len(chunk_list) * (1. - cfg.single_split_test_ratio))
        train_val, test = [chunk_list[:n_train_val]], [chunk_list[n_train_val:]]

    folds = []
    random.seed(cfg.seed)
    for fold_train_val, fold_test in zip(train_val, test):
        n_train = int(len(fold_train_val) * cfg.train_val_ratio)
        random.shuffle(fold_train_val)
        folds.append(Fold(train=[int(c) for c in fold_train_val[:n_train]],
                          val=[int(c) for c in fold_train_val[n_train:]],
                          test=[int(c) for c in fold_test]))
    return folds


def prepare_chunks(raw, cfg):
    """Splits the dataset into chunks and fixes each trace's crop window."""
    chunks = _split_to_chunks(raw.metadata, "source_id", cfg.n_chunks, cfg.seed)
    chunks = [chunk.sample(frac=cfg.subsampling_factor, random_state=cfg.seed) for chunk in chunks]

    # Drop the leftover rows so every chunk is a whole number of batches.
    chunks = [chunk[0:(len(chunk) // cfg.batch_size) * cfg.batch_size].copy() for chunk in chunks]

    chunks = [_assign_crop_offsets(chunk, raw, cfg) for chunk in chunks]
    for chunk_idx, chunk in enumerate(chunks):
        chunk["chunk_idx"] = chunk_idx

    return chunks


def _split_to_chunks(metadata, colname, n_chunks, seed):
    unique_vals = list(set(list(metadata[colname].values)))
    unique_vals.sort()

    # Chunks are formed randomly but deterministically. The last chunk may be smaller.
    random.seed(seed)
    sampling_size = len(unique_vals) // n_chunks

    chunks = []
    for i in range(n_chunks):
        chunks.append(random.sample(unique_vals, min(sampling_size, len(unique_vals))))
        unique_vals = list(set(unique_vals) - set(chunks[-1]))
        unique_vals.sort()

    return [metadata[metadata[colname].isin(chunk)] for chunk in chunks]


def _assign_crop_offsets(metadata, raw, cfg):
    """
    Picks where the model window starts in each trace (crop_offset, in samples). A share
    of the eq traces is guaranteed to have a pick inside the window, away from its edges.
    """
    metadata.reset_index(drop=True, inplace=True)

    metadata["crop_offset_low_limit"] = 0
    metadata["crop_offset_high_limit"] = raw.trace_samples - cfg.window
    metadata["crop_offset_min"] = metadata["crop_offset_low_limit"]
    metadata["crop_offset_max"] = metadata["crop_offset_high_limit"]

    metadata_eq = metadata[metadata.label == "eq"]
    metadata_no = metadata[metadata.label == "no"]

    n_pick_ensured = int(cfg.pick_ensured_crop_ratio * len(metadata_eq))
    metadata_eq_pick_ensured = _pick_ensured_crop_offset_ranges(metadata_eq[0:n_pick_ensured], raw, cfg)
    metadata_eq_random = metadata_eq[n_pick_ensured:]

    metadata = pd.concat([metadata_eq_pick_ensured, metadata_eq_random, metadata_no], axis=0)

    np.random.seed(cfg.seed)
    metadata["crop_offset"] = metadata["crop_offset_min"] + (
        metadata["crop_offset_max"] - metadata["crop_offset_min"]
    ) * np.random.uniform(0, 1, len(metadata))
    metadata["crop_offset"] = metadata["crop_offset"].astype(int)

    metadata.drop(["crop_offset_low_limit", "crop_offset_high_limit",
                   "crop_offset_min", "crop_offset_max"], axis=1, inplace=True)

    # Restore the original order.
    metadata.sort_index(inplace=True)
    return metadata


def _pick_ensured_crop_offset_ranges(eq_metadata, raw, cfg):
    eq_metadata = eq_metadata.copy()
    margin = raw.samples(cfg.pick_ensuring_margin)
    window = cfg.window

    first_pick = eq_metadata[["p_arrival_sample", "s_arrival_sample"]].min(axis=1)
    last_pick = eq_metadata[["p_arrival_sample", "s_arrival_sample"]].max(axis=1)

    eq_metadata["crop_offset_min"] = first_pick + margin - window
    eq_metadata["crop_offset_min"] = eq_metadata[["crop_offset_min", "crop_offset_low_limit"]].max(axis=1)

    eq_metadata["crop_offset_max"] = last_pick - margin
    eq_metadata["crop_offset_max"] = eq_metadata[["crop_offset_max", "crop_offset_high_limit"]].min(axis=1)

    return eq_metadata


# --------------------------------------------------------------------------------------
# Preprocessed cache
# --------------------------------------------------------------------------------------

def cache_settings(raw, cfg):
    """Everything the cached batches depend on: the DataConfig, and the dataset's own format."""
    return {**cfg.cache_settings(), "sampling_rate": raw.sampling_rate,
            "trace_samples": raw.trace_samples, "model_window": cfg.window}


def build_cache(path, raw, chunks, cfg):
    """
    Preprocesses every chunk into fixed batches. Written to a temporary file first, so an
    interrupted build never leaves a cache that looks complete.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")

    with h5py.File(raw.eq_hdf5_path, "r") as f_eq, h5py.File(raw.no_hdf5_path, "r") as f_no, \
            h5py.File(tmp_path, "w") as cache:
        cache.attrs["dataset"] = raw.name
        cache.attrs["cache_settings"] = json.dumps(cache_settings(raw, cfg), sort_keys=True)

        for chunk_idx, chunk in enumerate(chunks):
            n_batches = len(chunk) // cfg.batch_size

            for batch_idx in range(n_batches):
                rows = chunk.iloc[batch_idx * cfg.batch_size:(batch_idx + 1) * cfg.batch_size]
                x, y = _preprocess_batch(rows, f_eq["data/"], f_no["data/"], raw, cfg)
                cache.create_dataset(f"data/x/chunk{chunk_idx}/{batch_idx}", data=x, compression=None)
                cache.create_dataset(f"data/y/chunk{chunk_idx}/{batch_idx}", data=y, compression=None)

            cache.create_dataset(f"metadata/chunk{chunk_idx}/num_batches", data=n_batches)

    os.replace(tmp_path, path)
    pd.concat(chunks).to_csv(path.with_suffix(".csv"))


def open_cache(path, raw, cfg):
    cache = h5py.File(path, "r")
    expected = json.dumps(cache_settings(raw, cfg), sort_keys=True)
    if cache.attrs.get("dataset") != raw.name or cache.attrs.get("cache_settings") != expected:
        cache.close()
        raise ValueError(f"{path} was built for different settings; delete it to rebuild.")
    return cache


def weights_path(cache_path, source):
    """The sidecar file of per-sample reconstruction weights from `source` (e.g. "kl") for a cache."""
    return cache_path.with_name(f"{cache_path.stem}_{source}weights.hdf5")


def inputs_path(cache_path, source):
    """The sidecar file of model inputs from `source` (e.g. "cmi") that replace a cache's waveforms."""
    return cache_path.with_name(f"{cache_path.stem}_{source}inputs.hdf5")


def _preprocess_batch(rows, eq_waveforms, no_waveforms, raw, cfg):
    """
    Bandpass filters each trace, crops the model window at its crop_offset, then demeans
    and normalizes every channel. Returns x of shape (batch, timesteps, channels) and
    y (1 for eq, 0 for noise).
    """
    x = [eq_waveforms[name] if label == "eq" else no_waveforms[name]
         for name, label in zip(rows["trace_name"], rows["label"])]
    x = np.array(x).astype(np.float32)

    # Shape (batch, 1, 1), to broadcast against (batch, timesteps, channels).
    crop_offsets = np.array(rows["crop_offset"]).astype(np.float32)
    crop_offsets = np.expand_dims(np.expand_dims(crop_offsets, axis=1), axis=2)

    freqs = np.fft.fftfreq(raw.trace_samples, 1.0 / raw.sampling_rate)
    f = np.expand_dims(np.expand_dims(freqs, axis=0), axis=2)

    if raw.last_axis == "timesteps":
        x = np.transpose(x, axes=[0, 2, 1])

    xw = np.fft.fft(x, axis=1)

    # Shift each trace left by its crop offset, in the Fourier domain.
    xw = xw * np.exp(1j * 2 * np.pi * f * crop_offsets / raw.sampling_rate)

    # Bandpass.
    mask = (np.abs(freqs) < cfg.freqmin) | (np.abs(freqs) > cfg.freqmax)
    xw[:, mask, :] = 0

    x = np.fft.ifft(xw, axis=1)
    x = np.real(x).astype(np.float32)
    x = x[:, 0:cfg.window, :]

    x = x - np.mean(x, axis=1, keepdims=True)
    x = x / (1e-37 + np.sqrt(np.sum(np.square(x), axis=1, keepdims=True)))

    y = np.array(list(rows["label"] == "eq"), dtype=np.int32)
    return x, y


# --------------------------------------------------------------------------------------
# Dataset: everything above, for one dataset and one DataConfig
# --------------------------------------------------------------------------------------

class Dataset:
    """
    A dataset prepared under one DataConfig. Builds the cache on first use.
    Parts of a fold are "train", "val" and "test".
    """

    def __init__(self, name, cfg):
        self.name = name
        self.config = cfg

        raw = load_raw_dataset(name)
        _check_fits(raw, cfg)
        self.sampling_rate = raw.sampling_rate
        self.samples = raw.samples
        self.chunks = prepare_chunks(raw, cfg)
        self.folds = assign_folds(cfg)

        self.cache_path = cache_dir(name) / f"{name}_{short_hash(cache_settings(raw, cfg))}.hdf5"
        if not self.cache_path.exists():
            print(f"Building preprocessed cache {self.cache_path}")
            build_cache(self.cache_path, raw, self.chunks, cfg)
        self.cache = open_cache(self.cache_path, raw, cfg)

    def chunk_ids(self, fold, part):
        if not 0 <= fold < len(self.folds):
            raise ValueError(f"Fold {fold} doesn't exist; there are {len(self.folds)}.")
        return getattr(self.folds[fold], part)

    def sequence(self, fold, part, labels=True):
        batches = [(chunk, batch)
                   for chunk in self.chunk_ids(fold, part)
                   for batch in range(len(self.chunks[chunk]) // self.config.batch_size)]
        return BatchSequence(self.cache, batches, labels)

    def input_sequence(self, fold, part, source, labels=True):
        """
        sequence(fold, part) with the inputs of the sidecar file inputs_path(cache, source) (same batches, other
        channels, e.g. "cmi": experiment_scripts.obs.obs_cmi_inputs) in place of the cached waveforms.
        """
        path = inputs_path(self.cache_path, source)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; build it first (e.g. experiment_scripts.obs.obs_cmi_inputs).")
        inputs = h5py.File(path, "r")
        if inputs.attrs.get("cache") != self.cache_path.name:
            raise ValueError(f"{path} was built for {inputs.attrs.get('cache')}, not {self.cache_path.name}.")
        batches = [(chunk, batch)
                   for chunk in self.chunk_ids(fold, part)
                   for batch in range(len(self.chunks[chunk]) // self.config.batch_size)]
        return BatchSequence(inputs, batches, labels)

    def weight_sequence(self, fold, part, source):
        """
        Per-sample reconstruction weights (batch, timesteps) in the batch order of sequence(fold, part),
        from the sidecar file weights_path(cache, source), and the mean weight over the training part.
        """
        path = weights_path(self.cache_path, source)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; build it first (e.g. experiment_scripts.obs.obs_kl_weights).")
        weights = h5py.File(path, "r")
        if weights.attrs.get("cache") != self.cache_path.name:
            raise ValueError(f"{path} was built for {weights.attrs.get('cache')}, not {self.cache_path.name}.")
        batches = [(chunk, batch)
                   for chunk in self.chunk_ids(fold, part)
                   for batch in range(len(self.chunks[chunk]) // self.config.batch_size)]
        return WeightSequence(weights, batches), float(weights.attrs["train_mean"])

    def metadata(self, fold, part):
        """Metadata rows in the same order as the batches of sequence(fold, part)."""
        chunks = [self.chunks[chunk] for chunk in self.chunk_ids(fold, part)]
        return pd.concat(chunks) if chunks else pd.DataFrame()


def _check_fits(raw, cfg):
    """The DataConfig's times and frequencies must make sense at the dataset's sampling rate."""
    window_seconds = cfg.window / raw.sampling_rate
    if raw.trace_samples < cfg.window:
        raise ValueError(f"{raw.name}: its traces have {raw.trace_samples} samples, fewer than "
                         f"the {cfg.window} the model sees.")
    if cfg.freqmax > raw.sampling_rate / 2:  # equal to it: no low-pass
        raise ValueError(f"freqmax ({cfg.freqmax:g} Hz) must be at most half of {raw.name}'s "
                         f"sampling rate ({raw.sampling_rate:g} Hz).")
    if 2 * raw.samples(cfg.pick_ensuring_margin) >= cfg.window:
        raise ValueError(f"pick_ensuring_margin ({cfg.pick_ensuring_margin:g} s) must be under half "
                         f"of the model window, which is {window_seconds:g} s at {raw.name}'s "
                         f"{raw.sampling_rate:g} Hz.")


class Datasets(dict):
    """Datasets by (name, DataConfig), each loaded on first use: datasets[name, cfg]."""

    def __missing__(self, key):
        self[key] = Dataset(*key)
        return self[key]


class BatchSequence(Sequence):
    """Cached batches, in order: (x, y), or x alone when labels=False."""

    def __init__(self, cache, batches, labels=True):
        self.cache = cache
        self.batches = batches
        self.labels = labels

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, idx):
        chunk, batch = self.batches[idx]
        x = self.cache[f"data/x/chunk{chunk}/{batch}"][()].astype(np.float32, copy=False)  # sidecars store float16
        if not self.labels:
            return x
        return x, self.cache[f"data/y/chunk{chunk}/{batch}"][()]


class WeightSequence(Sequence):
    """Cached per-sample weights, batch by batch, in the order of a BatchSequence."""

    def __init__(self, weights, batches):
        self.weights = weights
        self.batches = batches

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, idx):
        chunk, batch = self.batches[idx]
        return self.weights[f"data/w/chunk{chunk}/{batch}"][()]
