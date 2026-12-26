# RECOVAR

[![arXiv](https://img.shields.io/badge/arXiv-2407.18402v1-b31b1b.svg)](https://arxiv.org/abs/2407.18402)

## Overview

**RECOVAR** is an unsupervised machine learning framework for detecting seismic signals from continuous waveform data. By leveraging representation learning through deep auto-encoders, this method aims to effectively distinguish between seismic signals and noise without supervision, offering competitive performances to many state-of-the-art supervised methods in cross-dataset scenarios.

## Features
- **Unsupervised Learning**: Utilizes deep auto-encoders to learn compressed representations of seismic waveforms, requiring raw waveforms.
- **Robust Performance**: Demonstrates superior detection capabilities compared to existing supervised methods, with strong cross-dataset generalization.
- **Scalability**: Designed to handle large-scale time-series data, making it applicable to various signal detection tasks beyond seismology.
- **Intuitive Design**: Employs a time-axis-preserving approach and a straightforward triggering mechanism to differentiate noise from signals.

## Table of Contents

- [Recovar:](#recovar)
  - [Table of Contents](#table-of-contents)
  - [Installation](#installation)
    - [Prerequisites](#prerequisites)
    - [Using conda (Without GPU)](#using-conda-without-gpu)
    - [Using conda (With GPU)](#using-conda-with-gpu)
    - [Direct installation (Without GPU)](#direct-installation-without-gpu)
    - [Direct installation (With GPU)](#direct-installation-with-gpu)
  - [Repository layout](#repository-layout)
  - [The detector](#the-detector)
  - [Reproducing the Results](#reproducing-the-results)
   - [Training and testing](#training-and-testing)
  - [Experimenting with Custom Data](#experimenting-with-custom-data)
  - [License](#license)
  - [Contact](#contact)

---

## Installation

### Prerequisites

- **Python Version:** Ensure you are using **Python 3.10**.
- **NVIDIA GPU Drivers (If using GPU):** Required for GPU support.
- **CUDA and cuDNN Libraries (If using GPU):** Compatible versions for TensorFlow 2.14.0.

### Using conda (Without GPU)
- **Create and activate conda environment**
   ```bash
   conda create -n <environment_name> python=3.10
   conda activate <environment_name>
   ```
- **Install package SeismicPurifier**
   ```bash
   git clone git@github.com:onurefe/SeismicPurifier.git
   cd SeismicPurifier
   python setup.py install
   ```

### Using conda (With GPU)
- **Create and activate conda environment**
   ```bash
   conda create -n <environment_name> python=3.10
   conda activate <environment_name>
   ```

- **Install tensorflow and cuda/cudnn libraries**
   ```bash
   pip install tensorflow[and-cuda]==2.14
   ```

- **Install package SeismicPurifier**
   ```bash
   git clone git@github.com:onurefe/SeismicPurifier.git
   cd SeismicPurifier
   python setup.py install
   ```

### Direct installation (Without GPU)
- **Install package SeismicPurifier**
   ```bash
   git clone git@github.com:onurefe/SeismicPurifier.git
   cd SeismicPurifier
   python setup.py install
   ```

### Direct installation (With GPU)
- **Install tensorflow and cuda/cudnn libraries**
   ```bash
   pip install tensorflow[and-cuda]==2.14
   ```

- **Install package SeismicPurifier**
   ```bash
   git clone git@github.com:onurefe/SeismicPurifier.git
   cd SeismicPurifier
   python setup.py install
   ```

## Repository layout
   - **data_preparation/**: everything that makes data, for the detector and the picker alike: STEAD-format datasets from continuous data or from an event catalog, merging datasets, with the scripts that run them with the settings in settings.json (**prepare_stations.py**, **merge_stations.py**, **prepare_rutford.py**), and one folder per data set of the experiments (**ingv/**, **obs/**, **rutford/**, **balikesir/**).
   - **recovar_detector/**: the detector, one model (`RecovarDetector`).
   - **recovar_picker/**: the picker, in progress: a causal student network, and the classical onset pickers it is compared with.
   - **train_test_environment/**: **detector/** has datasets, folds and preprocessing, training, evaluation, and the runner used by the experiment scripts; **picker/** has the student's training data, targets and training.
   - **experiment_scripts/**: the experiment scripts (**paper_experiments.py**, **silivri_experiments.py**, **rutford_experiments.py**), the quick start notebooks (**model_train.ipynb**, **model_test.ipynb**), and one folder of experiments per data set.
   - **auxiliary/**: everything else, such as notes, logs and integrations.
   - **models/**, **data/**: the pretrained detector and a small numpy dataset used by the notebooks. Data, weights and results (**results/**) made on your machine also go there and stay out of git.
   - **settings.json**: paths on your machine, and the settings of the data preparation scripts.

## The detector
Five autoencoders with the same architecture and different random weights learn to reconstruct unlabeled windows. Each has a convolutional alignment head that maps its latent sequence into a space all members share, trained to make the members agree. The score of a window is how well they agree on it. With `alignment_kernel=1`, the default, the head is a pointwise convolution: the same linear map at every latent step.

```python
from recovar_detector import RecovarDetector

detector = RecovarDetector()
detector.load_weights("models/representation_cross_covariances.h5")
scores = detector.score(windows)    # (n, 3000, 3) -> (n,), between 0 and 1
```

Weights saved by earlier versions (`RepresentationLearningMultipleAutoencoder`) load as they are.

## Reproducing the Results
### Downloading dataset
In order to reproduce the results given in the paper, first you need to download stead and instance datasets. Visit [STEAD](https://github.com/smousavi05/STEAD) and [INSTANCE](http://repo.pi.ingv.it/instance) for downloading instructions.

### Adjusting paths
After downloading the datasets, set the paths in **settings.json** at the top of the repository. Besides paths on your machine, it holds the default data settings (DATA_CONFIG) and the settings of the data preparation scripts (see [Experimenting with Custom Data](#experimenting-with-custom-data)); every other training setting is in **train_test_environment/detector/config.py**.

   - **DATA_CONFIG**: defaults of the `DataConfig` fields with the same names in lowercase.
      - **PICK_ENSURED_CROP_RATIO**: share of earthquake windows guaranteed to contain the P pick.
      - **PICK_ENSURING_MARGIN**: seconds the pick must be away from the window edges in those windows, and in the earthquake traces kept for evaluation.
      - **SUBSAMPLING_FACTOR**: share of each chunk that is kept.
      - **N_CHUNKS**: number of chunks the dataset is split into, by source_id.
      - **N_FOLDS**: number of folds. With 1, there is a single split, fold 0.
      - **TRAIN_VAL_RATIO**: share of the non-test chunks used for training; the rest are for validation.
      - **SINGLE_SPLIT_TEST_RATIO**: share of chunks used for testing when N_FOLDS is 1.
   - **DATASET_DIRECTORIES**
      - **STEAD_WAVEFORMS_HDF5_PATH**, **STEAD_METADATA_CSV_PATH**: STEAD waveforms (HDF5) and metadata (CSV).
      - **INSTANCE_EQ_WAVEFORMS_HDF5_PATH**, **INSTANCE_EQ_METADATA_CSV_PATH**: INSTANCE earthquake waveforms and metadata.
      - **INSTANCE_NOISE_WAVEFORMS_HDF5_PATH**, **INSTANCE_NOISE_METADATA_CSV_PATH**: INSTANCE noise waveforms and metadata.
   - **CUSTOM_DATASETS**: Additional datasets in STEAD format, each with a `metadata` CSV and a `waveforms` HDF5 path. Use the entry's name as the dataset name in a run. The HDF5 file must record its sampling rate in Hz as its `sampling_rate` attribute; datasets made by **data_preparation** do. For a dataset made before, record it once with `python -c "from data_preparation import set_sampling_rate; set_sampling_rate('<waveforms path>', 100)"`.
   - **PREPROCESSED_DATASET_DIRECTORY**: Where preprocessed caches are stored.
   - **TRAINED_MODELS_DIR**: Where trained weights and loss histories are stored.
   - **RESULTS_DIR**: Where test scores and AUCs are stored.

### Settings
**train_test_environment/detector/config.py** defines a run:
   - **RunConfig**: the training dataset, the number of epochs, and the sample selection (`batch_multiplier` and `keep_top_batches`; 1 and 1 is standard training on every sample).
   - **DataConfig**: preprocessing (bandpass, crop settings, subsampling, chunks, batch size, seed) and fold assignment (number of folds, train/validation ratio). The crop, subsampling, chunk and fold settings take their defaults from DATA_CONFIG in settings.json.
   - **OptimizerConfig**: Adam parameters.

Times and frequencies are given in seconds and Hz. Each dataset is used at its own sampling rate: 100 Hz for STEAD and INSTANCE, and the recorded rate for custom datasets. The traces' length is read from the files. The model always sees 3000 samples, so its window is 30 s of a 100 Hz dataset and 6 s of a 500 Hz one. A run checks that its settings fit the dataset: `freqmax` must be at most half the sampling rate (half means no low-pass), and `pick_ensuring_margin` under half the model window. Resampling happens only in **data_preparation**, when a dataset is made.

An experiment script can override any default, e.g. `DataConfig(n_folds=5)`. Every setting, including those from settings.json, is part of the run's name and its `config.json`. The defaults in settings.json give a single split of 5 chunks with every earthquake window guaranteed to contain a pick. **experiment_scripts/paper_experiments.py** gives all of the paper's data settings itself (5 folds of 20 chunks, `pick_ensured_crop_ratio=0.666666`), so settings.json doesn't change them.

### Training and testing
Each experiment is a script in the **experiment_scripts** folder that lists its runs, folds and test datasets. **paper_experiments.py** trains 5 folds on STEAD and on INSTANCE and tests each on both datasets. Run the scripts as modules from the top of the repository:

```bash
python -m experiment_scripts.paper_experiments            # train, then evaluate
python -m experiment_scripts.paper_experiments train
python -m experiment_scripts.paper_experiments evaluate
python -m experiment_scripts.paper_experiments --gpus 0,1,2,3   # 4 folds at a time, one per GPU
```

For a new experiment, copy one of the experiment scripts and change its lists.

With `--gpus`, every fold is trained and tested in a process of its own, restricted to one GPU through `CUDA_VISIBLE_DEVICES`, and the next fold starts on a GPU as soon as it is free. Missing preprocessed caches are built first, before any training starts. Each fold's output goes to `log.txt` next to its weights in `TRAINED_MODELS_DIR`; the terminal shows when each fold starts and finishes, and then the AUCs. Without `--gpus`, the folds run one after another in a single process.

Each run's outputs are stored under a folder named after its settings (dataset, procedure, epochs and a hash of the full configuration), next to a `config.json` describing it. Already trained folds and existing test scores are skipped, so an experiment script can be rerun after adding runs. Evaluation uses the epoch with the lowest validation loss and writes the ROC AUC of every fold and test dataset to `RESULTS_DIR/<run name>/auc.csv`.

The first run on a dataset builds its preprocessed cache, which may take a couple of hours but speeds up training significantly. The cache is named after its preprocessing settings, so changing them builds a new one. On NVIDIA RTX3090 Ti, the full training procedure used in the paper (5-Fold, three models, whole of two datasets and for 20 epochs) took approximately a day.

## Experimenting with Custom Data.
If your dataset is compatible with the structure of either INSTANCE or STEAD datasets, you can use all machinery under the folder **train_test_environment/detector**. Or, a different option could be converting your data
into STEAD dataset format by using [QuakeLabeler](https://maihao14.github.io/QuakeLabeler/) or [SeisBench](https://github.com/seisbench/seisbench).

The **data_preparation** folder builds STEAD-format datasets from continuous MSEED data and a phase pick catalog (`ContinuousDataPreprocessor`), and merges several such datasets into one (`merge_datasets`). Its scripts run them with the settings in settings.json, which hold the SILIVRI 2019 settings:

```bash
python -m data_preparation.prepare_stations   # one dataset per station, settings under PREPARE_STATIONS
python -m data_preparation.merge_stations     # one merged dataset, settings under MERGE_STATIONS
```

   - **PREPARE_STATIONS**: the phase pick catalog (`CATALOG_CSV`), the folder with one subfolder of MSEED files per station (`WAVEFORMS_DIR`), where to write the datasets (`OUTPUT_DIR`; the script stops if a station's dataset is already there), which stations (`STATIONS`), and the window length in seconds, sampling rate and bandpass corners (`WINDOW_LENGTH`, `SAMPLING_RATE`, `FREQMIN`, `FREQMAX`). The datasets are resampled to `SAMPLING_RATE` and filtered to this band when they are made, so a run's `DataConfig` band can only narrow it.
   - **MERGE_STATIONS**: the CUSTOM_DATASETS entries to merge (`DATASETS`), the merged dataset's name (`NAME`) and where to write it (`OUTPUT_DIR`). The merged dataset is registered under CUSTOM_DATASETS.

For a catalog of hypocentres without picks, `EventCatalogPreprocessor` builds the dataset with waveforms requested from an FDSN service: each event at its nearest operating stations, with P and S predicted from constant velocities, and noise windows at the same stations in which no catalogued event has a predicted arrival. Events missing from the catalog can still be in the noise windows. The traces are resampled with an anti-aliasing filter and stored unfiltered. An interrupted build continues where it stopped when run again.

**prepare_rutford.py** uses it for the icequakes of the Rutford Ice Stream, Antarctica: the BAS catalog of 227,029 events (UK Polar Data Centre, [doi:10.5285/54757cbe-0b13-4385-8b31-4dfaa1dab55e](https://doi.org/10.5285/54757cbe-0b13-4385-8b31-4dfaa1dab55e)) and the 1000 Hz geophones of network 9B from EarthScope. It downloads the catalog on its first run and registers the dataset under CUSTOM_DATASETS. **experiment_scripts/rutford_experiments.py** trains on it.

```bash
python -m data_preparation.prepare_rutford    # settings under PREPARE_RUTFORD
```

   - **PREPARE_RUTFORD**: the dataset's name (`NAME`) and folder (`OUTPUT_DIR`); the events, from `START` to `END` (dates, end excluded), at most `MAX_EVENTS` of them drawn at random (`null` for all); how many of the nearest stations within `MAX_DISTANCE` km (hypocentral) to use per event (`STATIONS_PER_EVENT`); the trace length in seconds and sampling rate (`TRACE_LENGTH`, `SAMPLING_RATE`); noise traces per earthquake trace (`NOISE_RATIO`); the P and S velocities in km/s (`VP`, `VS`), and the random seed (`SEED`). The predicted arrivals are about 25 ms earlier than the observed ones, since the velocities ignore the firn layer.

For other types of data, it's possible to feed numpy arrays directly for training. **experiment_scripts/model_train.ipynb** provides example for this case. You can also test your data as well. Please 
check **experiment_scripts/model_test.ipynb**. For training and testing, pretrained models are stored in **models** folder. Besides, **data** involves small dataset
for experimenting. 

## License
This project is licensed under the MIT License.

## Contact
For any questions, issues, or feature requests, please open an issue on the GitHub repository contact onur.efe44@gmail.com.
