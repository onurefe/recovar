"""
Everything that defines a training run, in one place.

settings.json holds machine-specific paths (dataset files and output folders), the defaults
of the DataConfig fields marked FROM_SETTINGS, and the settings of the data preparation
scripts. Every other training setting lives here, in code.
"""
import hashlib
import json
from dataclasses import dataclass, field, fields, asdict
from typing import Optional
from pathlib import Path

from data_preparation.settings import SETTINGS_PATH, settings
from recovar_detector import ARCHITECTURES, BATCH_SIZE

def _floats_as_floats(config):
    # 1 and 1.0 must give the same run name, so float fields always hold floats.
    for f in fields(config):
        if f.type is float:
            object.__setattr__(config, f.name, float(getattr(config, f.name)))


# The default of a DataConfig field marked with this is in settings.json, under DATA_CONFIG
# and the field's name in capitals. Passing a value to DataConfig overrides it as usual.
FROM_SETTINGS = None


def _default_from_settings(name):
    key = name.upper()
    defaults = settings().get("DATA_CONFIG", {})
    if key not in defaults:
        raise KeyError(f"{SETTINGS_PATH} has no DATA_CONFIG.{key}, the default of DataConfig.{name}.")
    return defaults[key]


@dataclass(frozen=True)
class DataConfig:
    """
    How waveforms are preprocessed, cached and assigned to folds.

    Times are in seconds and frequencies in Hz. They are converted to samples with each
    dataset's own sampling rate, which comes from the dataset. The model sees `window`
    samples, which must match its input (RunConfig checks this): 3000 is 30 s of a 100 Hz
    dataset, 3 s of a 1000 Hz one.
    """

    # Preprocessing. Changing any of these produces a new preprocessed cache.
    freqmin: float = 1.0                               # bandpass, Hz
    freqmax: float = 20.0                              # bandpass, Hz
    pick_ensured_crop_ratio: float = FROM_SETTINGS     # share of eq windows guaranteed to contain a pick
    pick_ensuring_margin: float = FROM_SETTINGS        # seconds a pick must be away from the window edges
    subsampling_factor: float = FROM_SETTINGS          # share of each chunk that is kept
    n_chunks: int = FROM_SETTINGS                      # the dataset is split into chunks by source_id
    batch_size: int = BATCH_SIZE
    seed: int = 0
    window: int = 3000                                 # samples the model sees (in the cache as model_window)

    # Fold assignment of the chunks. Doesn't affect the cache.
    n_folds: int = FROM_SETTINGS
    train_val_ratio: float = FROM_SETTINGS             # share of non-test chunks used for training
    single_split_test_ratio: float = FROM_SETTINGS     # share of chunks used for testing when n_folds == 1

    def __post_init__(self):
        for f in fields(self):
            if getattr(self, f.name) is FROM_SETTINGS:
                object.__setattr__(self, f.name, _default_from_settings(f.name))
        _floats_as_floats(self)
        if not 0 <= self.freqmin < self.freqmax:
            raise ValueError(f"The bandpass needs 0 <= freqmin < freqmax; got {self.freqmin} and {self.freqmax}.")

    CACHE_FIELDS = (
        "freqmin", "freqmax", "pick_ensured_crop_ratio", "pick_ensuring_margin",
        "subsampling_factor", "n_chunks", "batch_size", "seed",
    )

    def cache_settings(self):
        return {name: getattr(self, name) for name in self.CACHE_FIELDS}


# Samples each detector architecture sees.
MODEL_WINDOWS = {name: block.N_TIMESTEPS for name, block in ARCHITECTURES.items()}


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float = 1e-4
    beta_1: float = 0.99
    beta_2: float = 0.999
    epsilon: float = 1e-7

    def __post_init__(self):
        _floats_as_floats(self)


@dataclass(frozen=True)
class RunConfig:
    """
    One way of training the model on one dataset. Each fold of it is trained separately.

    Sample selection: every training step looks at `batch_multiplier` batches and trains on
    the highest-scoring samples among them. The amount kept shrinks linearly over the
    epochs, from all of them to `keep_top_batches` batches' worth.
    batch_multiplier=1 and keep_top_batches=1 is standard training on every sample.

    alignment_top_k: None aligns the ensemble members by their correlation over the whole
    window (the default loss); an integer k by the mean of their k best-agreeing latent steps.

    alignment_kernel: latent steps each member's convolutional alignment head spans (1: pointwise).

    model: the detector's architecture, a key of MODEL_WINDOWS. data.window must equal its input.

    channels: channels of the dataset's traces, which the model takes as input (3: one station's
    components; 9: three stations side by side).

    recon_weights: None weights every sample of the reconstruction error alike (the original loss).
    "<source>_global" or "<source>_local" weights it per sample by the curve in the cache's sidecar
    file data.weights_path(cache, source) (e.g. "kl": experiment_scripts.obs.obs_kl_weights), divided by its
    mean over the training part (global: windows with a higher curve weigh more) or by its mean over
    each window (local: every window weighs the same, the weight is only redistributed in time).
    "<source>log_local" (e.g. "kllog_local") uses log(1 + curve) instead, which keeps the emphasis
    but tames a heavy-tailed curve.

    inputs: None trains on the cached waveforms. A source name (e.g. "cmi") trains on the cache's sidecar
    file data.inputs_path(cache, source) instead, the same windows in other channels (e.g. the 10 scales
    of the OBS student's CMI, experiment_scripts.obs.obs_cmi_inputs); channels must match the file.
    """

    dataset: str
    epochs: int = 20
    batch_multiplier: int = 1
    keep_top_batches: float = 1
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    alignment_top_k: Optional[int] = None
    alignment_kernel: int = 1
    model: str = "30s"
    channels: int = 3
    recon_weights: Optional[str] = None
    inputs: Optional[str] = None

    def __post_init__(self):
        _floats_as_floats(self)
        if self.alignment_top_k is not None and self.alignment_top_k < 1:
            raise ValueError("alignment_top_k must be None or a positive number of latent steps.")
        if self.alignment_kernel < 1 or self.alignment_kernel % 2 == 0:
            raise ValueError("alignment_kernel must be a positive odd number of latent steps.")
        if self.model not in MODEL_WINDOWS:
            raise ValueError(f"model must be one of {sorted(MODEL_WINDOWS)}; got {self.model}.")
        if self.data.window != MODEL_WINDOWS[self.model]:
            raise ValueError(f"The {self.model} model sees {MODEL_WINDOWS[self.model]} samples; "
                             f"data.window is {self.data.window}.")
        if not 0 < self.keep_top_batches <= self.batch_multiplier:
            raise ValueError("keep_top_batches must be in (0, batch_multiplier].")
        if self.recon_weights is not None:
            if self.recon_weights.rsplit("_", 1)[-1] not in ("global", "local") or "_" not in self.recon_weights:
                raise ValueError('recon_weights must be None or "<source>_global" / "<source>_local".')
            if self.batch_multiplier != 1 or self.keep_top_batches != 1:
                raise ValueError("recon_weights is only supported with standard training.")

    @classmethod
    def from_dict(cls, d):
        """The inverse of dataclasses.asdict."""
        return cls(**{**d, "data": DataConfig(**d["data"]), "optimizer": OptimizerConfig(**d["optimizer"])})

    @property
    def procedure(self):
        if self.batch_multiplier == 1 and self.keep_top_batches == 1:
            procedure = "standard"
        else:
            procedure = f"top{self.keep_top_batches:g}of{self.batch_multiplier}"
        if self.alignment_top_k is not None:
            procedure += f"_aligntop{self.alignment_top_k}"
        if self.alignment_kernel != 1:
            procedure += f"_conv{self.alignment_kernel}"
        if self.model != "30s":
            procedure += f"_{self.model}"
        if self.channels != 3:
            procedure += f"_{self.channels}ch"
        if self.recon_weights is not None:
            procedure += f"_w{self.recon_weights}"
        if self.inputs is not None:
            procedure += f"_in{self.inputs}"
        return procedure

    @property
    def name(self):
        d = asdict(self)
        # Runs from before these options keep their names.
        for key, default in (("alignment_top_k", None), ("alignment_kernel", 1), ("model", "30s"), ("channels", 3),
                             ("recon_weights", None), ("inputs", None)):
            if d[key] == default:
                del d[key]
        if d["data"]["window"] == 3000:
            del d["data"]["window"]
        return f"{self.dataset}_{self.procedure}_ep{self.epochs}_{short_hash(d)}"


def short_hash(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:8]


# Output locations. Everything a run produces is under a folder named after its config.

def run_dir(run):
    return Path(settings()["TRAINED_MODELS_DIR"]) / run.name


def checkpoint_path(run, fold, epoch):
    return run_dir(run) / f"fold{fold}" / f"ep{epoch}.h5"


def history_path(run, fold):
    return run_dir(run) / f"fold{fold}" / "history.csv"


def run_results_dir(run):
    return Path(settings()["RESULTS_DIR"]) / run.name


def results_dir(run, fold, test_dataset):
    return run_results_dir(run) / f"fold{fold}" / f"test_{test_dataset}"


def cache_dir(dataset):
    return Path(settings()["PREPROCESSED_DATASET_DIRECTORY"]) / dataset
