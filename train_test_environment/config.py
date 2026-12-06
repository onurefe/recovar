"""
Everything that defines a training run, in one place.

settings.json holds machine-specific paths (dataset files and output folders), the defaults
of the DataConfig fields marked FROM_SETTINGS, and the settings of the data preparation
scripts. Every other training setting lives here, in code.
"""
import functools
import hashlib
import json
import os
from dataclasses import dataclass, field, fields, asdict
from pathlib import Path

from recovar import BATCH_SIZE

# settings.json at the top of the repository, unless RECOVAR_SETTINGS points elsewhere.
SETTINGS_PATH = Path(os.environ.get("RECOVAR_SETTINGS", Path(__file__).resolve().parent.parent / "settings.json"))


@functools.lru_cache(maxsize=None)
def settings():
    with open(SETTINGS_PATH) as f:
        return json.load(f)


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
    dataset's own sampling rate, which comes from the dataset. The model always sees as many
    samples as its input holds (3000): 30 s of a 100 Hz dataset, 6 s of a 500 Hz one.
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
    """

    dataset: str
    epochs: int = 20
    batch_multiplier: int = 1
    keep_top_batches: float = 1
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    def __post_init__(self):
        _floats_as_floats(self)
        if not 0 < self.keep_top_batches <= self.batch_multiplier:
            raise ValueError("keep_top_batches must be in (0, batch_multiplier].")

    @classmethod
    def from_dict(cls, d):
        """The inverse of dataclasses.asdict."""
        return cls(**{**d, "data": DataConfig(**d["data"]), "optimizer": OptimizerConfig(**d["optimizer"])})

    @property
    def procedure(self):
        if self.batch_multiplier == 1 and self.keep_top_batches == 1:
            return "standard"
        return f"top{self.keep_top_batches:g}of{self.batch_multiplier}"

    @property
    def name(self):
        return f"{self.dataset}_{self.procedure}_ep{self.epochs}_{short_hash(asdict(self))}"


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
