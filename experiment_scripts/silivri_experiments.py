"""
Experiments on the merged SILIVRI 2019 stations: standard training, and dynamic training
on the top-scoring samples.

    python -m experiment_scripts.silivri_experiments [all|train|evaluate] [--gpus 0,1,2,3]
"""
from train_test_environment.detector import RunConfig, command_line

RUNS = [
    RunConfig(dataset="MERGED_fixed", epochs=20),
    RunConfig(dataset="MERGED_fixed", epochs=10, batch_multiplier=10, keep_top_batches=1),
]

FOLDS = [0]

# None tests each run on its own dataset; add dataset names for cross-dataset testing.
TEST_DATASETS = [None]

if __name__ == "__main__":
    command_line(RUNS, FOLDS, TEST_DATASETS)
