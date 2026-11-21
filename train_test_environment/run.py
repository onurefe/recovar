"""
Runs a list of experiments: trains every fold of every run, then evaluates them.

Trained folds are skipped, and so are tests whose scores already exist, so an experiment
script can be rerun after adding runs. AUCs are written to RESULTS_DIR/<run name>/auc.csv.
"""
import argparse

import pandas as pd

from .config import run_results_dir
from .data import Dataset
from .train import train
from .evaluate import evaluate


def run(runs, folds, test_datasets=(None,), action="all"):
    """
    Trains and/or evaluates every fold in `folds` of every RunConfig in `runs`.
    Each test dataset is tested on the test part of the same fold; None stands for the
    run's own training dataset. `action` is "all", "train" or "evaluate".
    """
    datasets = {}

    def dataset(name, data_config):
        if (name, data_config) not in datasets:
            datasets[(name, data_config)] = Dataset(name, data_config)
        return datasets[(name, data_config)]

    for experiment in runs:
        rows = []
        for fold in folds:
            if action in ("train", "all"):
                train(experiment, fold, dataset(experiment.dataset, experiment.data))

            if action in ("evaluate", "all"):
                for test_name in test_datasets:
                    test_dataset = dataset(test_name or experiment.dataset, experiment.data)
                    result = evaluate(experiment, fold, test_dataset)
                    rows.append({"fold": fold, "test_dataset": test_dataset.name,
                                 "epoch": result["epoch"], "n_traces": result["n_traces"],
                                 "auc": result["auc"]})
                    print(f"{experiment.name} fold {fold} on {test_dataset.name}: "
                          f"AUC {result['auc']:.4f} (epoch {result['epoch']})")

        if rows:
            pd.DataFrame(rows).to_csv(run_results_dir(experiment) / "auc.csv", index=False)


def command_line(runs, folds, test_datasets=(None,)):
    """For experiment scripts: `python <script>.py [all|train|evaluate]` runs them."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", nargs="?", default="all", choices=["all", "train", "evaluate"])
    run(runs, folds, test_datasets, parser.parse_args().action)
