"""
Runs a list of experiments: trains every fold of every run, then evaluates them.

Trained folds are skipped, and so are tests whose scores already exist, so an experiment
script can be rerun after adding runs. AUCs are written to RESULTS_DIR/<run name>/auc.csv.

Given GPUs, each fold is trained and tested in a process of its own on one of them, as many
folds at a time as there are GPUs. A fold's output goes to log.txt next to its weights.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from queue import Queue

import pandas as pd
import tensorflow as tf

from .config import run_dir, run_results_dir
from .data import Datasets
from .train import train, is_trained
from .evaluate import evaluate, best_epoch, has_scores

REPO_ROOT = Path(__file__).resolve().parent.parent


def run(runs, folds, test_datasets=(None,), action="all", gpus=None):
    """
    Trains and/or evaluates every fold in `folds` of every RunConfig in `runs`.
    Each test dataset is tested on the test part of the same fold; None stands for the
    run's own training dataset. `action` is "all", "train" or "evaluate".
    `gpus` lists GPU ids (as in CUDA_VISIBLE_DEVICES) to run folds on in parallel, one fold
    per GPU at a time; without it, the folds run here, one after another.
    """
    datasets = Datasets()
    if gpus:
        run_on_gpus(runs, folds, test_datasets, action, gpus, datasets)
        if action == "train":
            return
        action = "evaluate"  # every score exists now, so this only collects the AUCs

    for experiment in runs:
        rows = []
        for fold in folds:
            if action in ("train", "all"):
                train(experiment, fold, datasets[experiment.dataset, experiment.data])

            if action in ("evaluate", "all"):
                for test_name in test_datasets:
                    test_dataset = datasets[test_name or experiment.dataset, experiment.data]
                    result = evaluate(experiment, fold, test_dataset)
                    rows.append({"fold": fold, "test_dataset": test_dataset.name,
                                 "epoch": result["epoch"], "n_traces": result["n_traces"],
                                 "auc": result["auc"]})
                    print(f"{experiment.name} fold {fold} on {test_dataset.name}: "
                          f"AUC {result['auc']:.4f} (epoch {result['epoch']})")

        if rows:
            pd.DataFrame(rows).to_csv(run_results_dir(experiment) / "auc.csv", index=False)


def run_on_gpus(runs, folds, test_datasets, action, gpus, datasets):
    """Runs every fold that has work left in a process of its own, one per GPU at a time."""
    tf.config.set_visible_devices([], "GPU")  # leaves the GPUs to the fold processes

    # Build missing caches here first, so that the fold processes don't build the same one.
    for experiment in runs:
        names = [experiment.dataset] if action in ("train", "all") else []
        if action in ("evaluate", "all"):
            names += [name or experiment.dataset for name in test_datasets]
        for name in names:
            datasets[name, experiment.data]

    jobs = [(experiment, fold) for experiment in runs for fold in folds
            if _has_work(experiment, fold, test_datasets, action)]
    free_gpus = Queue()
    for gpu in gpus:
        free_gpus.put(gpu)

    def work(job):
        gpu = free_gpus.get()
        try:
            return _run_fold_process(*job, test_datasets, action, gpu)
        finally:
            free_gpus.put(gpu)

    with ThreadPoolExecutor(len(gpus)) as pool:
        succeeded = list(pool.map(work, jobs))

    failed = [f"{experiment.name} fold {fold}" for (experiment, fold), ok in zip(jobs, succeeded) if not ok]
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(jobs)} folds failed, see their log.txt: "
                           + ", ".join(failed))


def _has_work(experiment, fold, test_datasets, action):
    if not is_trained(experiment, fold):
        return True  # with "evaluate", its process reports that the fold isn't trained
    if action == "train":
        return False
    epoch = best_epoch(experiment, fold)
    return not all(has_scores(experiment, fold, name or experiment.dataset, epoch)
                   for name in test_datasets)


def _run_fold_process(experiment, fold, test_datasets, action, gpu):
    """Runs worker.py for one fold on one GPU. Returns whether it succeeded."""
    log_path = run_dir(experiment) / f"fold{fold}" / "log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    job = {"name": experiment.name, "run": asdict(experiment), "fold": fold,
           "test_datasets": list(test_datasets), "action": action}
    # The repository root comes first on the path, so the process runs this same code.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
               PYTHONPATH=os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])))

    print(f"GPU {gpu}: started {experiment.name} fold {fold}, log: {log_path}", flush=True)
    start = time.time()
    with open(log_path, "a") as log:
        returncode = subprocess.run(
            [sys.executable, "-m", "train_test_environment.worker", json.dumps(job)],
            env=env, stdout=log, stderr=subprocess.STDOUT).returncode

    status = "finished" if returncode == 0 else f"FAILED (exit code {returncode})"
    hours = (time.time() - start) / 3600
    print(f"GPU {gpu}: {status} {experiment.name} fold {fold} after {hours:.1f} h", flush=True)
    return returncode == 0


def command_line(runs, folds, test_datasets=(None,)):
    """
    For experiment scripts:
    `python -m experiment_scripts.<script> [all|train|evaluate] [--gpus 0,1,2,3]` runs them.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("action", nargs="?", default="all", choices=["all", "train", "evaluate"])
    parser.add_argument("--gpus", type=lambda ids: ids.split(","),
                        help="GPUs to run folds on in parallel, one fold per GPU, e.g. 0,1,2,3")
    args = parser.parse_args()
    run(runs, folds, test_datasets, args.action, args.gpus)
