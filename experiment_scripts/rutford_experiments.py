"""
Experiments on the Rutford Ice Stream icequakes (made by data_preparation.prepare_rutford):
1000 Hz, the geophones' own rate, so the model sees 3 s windows.

    python -m experiment_scripts.rutford_experiments [all|train|evaluate] [--gpus 0,1,2,3]
"""
from train_test_environment.detector import RunConfig, DataConfig, command_line

# Icequake arrivals last tens of ms, so a 0.5 s margin keeps P well inside the 3 s window (S
# follows within ~1.3 s at the stations used). The band goes up to the Nyquist frequency, so
# there is no low-pass.
RUTFORD_DATA = DataConfig(freqmin=1.0, freqmax=500.0, pick_ensuring_margin=0.5)

RUNS = [
    RunConfig(dataset="RUTFORD", epochs=20, data=RUTFORD_DATA),
]

FOLDS = [0]

# None tests each run on its own dataset; add dataset names for cross-dataset testing.
TEST_DATASETS = [None]

if __name__ == "__main__":
    command_line(RUNS, FOLDS, TEST_DATASETS)
