"""
The paper's experiments: 5-fold training on STEAD and on INSTANCE, each tested on both.

    python -m experiment_scripts.paper_experiments [all|train|evaluate] [--gpus 0,1,2,3]

n_chunks and pick_ensured_crop_ratio are the values the README listed for reproducing the
paper, and the other data settings are the ones the code used then. They are all given here,
so that the defaults in settings.json don't change them. The paper compared three
representation learning models; only the autoencoder ensemble remains.
"""
from train_test_environment.detector import RunConfig, DataConfig, command_line

PAPER_DATA = DataConfig(
    n_chunks=20, n_folds=5, train_val_ratio=0.75,
    single_split_test_ratio=0.2,  # unused with 5 folds, given so that settings.json can't change the run names
    pick_ensured_crop_ratio=0.666666, pick_ensuring_margin=6.0, subsampling_factor=1.0,
)

RUNS = [RunConfig(dataset=dataset, epochs=20, data=PAPER_DATA) for dataset in ("stead", "instance")]

FOLDS = list(range(PAPER_DATA.n_folds))

TEST_DATASETS = ["stead", "instance"]

if __name__ == "__main__":
    command_line(RUNS, FOLDS, TEST_DATASETS)
