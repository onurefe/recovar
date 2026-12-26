"""
Trains and/or evaluates one fold of one run, in a process of its own. run() starts one per
fold when it is given GPUs, with the job as JSON:

    python -m train_test_environment.detector.worker '{"name": ..., "run": ..., "fold": 0, "test_datasets": [null], "action": "all"}'
"""
import json
import os
import sys

from .config import RunConfig
from .data import Datasets
from .train import train
from .evaluate import evaluate


def main(job):
    experiment = RunConfig.from_dict(job["run"])
    if experiment.name != job["name"]:
        raise ValueError(f"The run config changed on the way: {experiment.name} != {job['name']}")
    fold, action = job["fold"], job["action"]
    print(f"{experiment.name} fold {fold}: {action}, "
          f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    datasets = Datasets()
    if action in ("train", "all"):
        train(experiment, fold, datasets[experiment.dataset, experiment.data])

    if action in ("evaluate", "all"):
        for test_name in job["test_datasets"]:
            test_dataset = datasets[test_name or experiment.dataset, experiment.data]
            result = evaluate(experiment, fold, test_dataset)
            print(f"{experiment.name} fold {fold} on {test_dataset.name}: "
                  f"AUC {result['auc']:.4f} (epoch {result['epoch']})")


if __name__ == "__main__":
    main(json.loads(sys.argv[1]))
