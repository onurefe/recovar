"""
Training and evaluation of RECOVAR on k-fold splits of seismic datasets.

An experiment script lists RunConfigs and passes them to run() or command_line().
"""
from .config import RunConfig, DataConfig, OptimizerConfig, SETTINGS_PATH
from .data import Dataset
from .train import train
from .evaluate import evaluate, crop_offset_filter
from .run import run, command_line
