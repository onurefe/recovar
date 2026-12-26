"""
Training and evaluation of the RECOVAR detector on k-fold splits of seismic datasets.

An experiment script lists RunConfigs and passes them to run() or command_line().
"""
from .config import RunConfig, DataConfig, OptimizerConfig
from .data import Dataset
from .train import train
from .evaluate import evaluate, crop_offset_filter
from .run import run, command_line
