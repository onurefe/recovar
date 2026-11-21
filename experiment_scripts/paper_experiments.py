"""
The paper's experiments: 5-fold training on STEAD and on INSTANCE, each tested on both.

    python -m experiment_scripts.paper_experiments [all|train|evaluate] [--gpus 0,1,2,3]

n_chunks and phase_ensured_crop_ratio are the values the README listed for reproducing the
paper; everything else uses the defaults in train_test_environment/config.py. The paper
compared three representation learning models; only the autoencoder ensemble remains.
"""
from train_test_environment import RunConfig, DataConfig, command_line

PAPER_DATA = DataConfig(n_chunks=20, phase_ensured_crop_ratio=0.666666)

RUNS = [RunConfig(dataset=dataset, epochs=20, data=PAPER_DATA) for dataset in ("stead", "instance")]

FOLDS = list(range(PAPER_DATA.n_folds))

TEST_DATASETS = ["stead", "instance"]

if __name__ == "__main__":
    command_line(RUNS, FOLDS, TEST_DATASETS)
