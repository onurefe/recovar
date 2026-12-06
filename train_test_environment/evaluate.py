"""
Scores the test part of a fold with a trained run, and computes the ROC from the scores.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc

from recovar import RepresentationLearningMultipleAutoencoder, earthquake_score
from .config import checkpoint_path, history_path, results_dir
from .data import MODEL_WINDOW


def crop_offset_filter(meta, dataset):
    """
    Keeps noise traces, and eq traces whose model window holds the P pick at least
    pick_ensuring_margin away from both window edges.
    """
    margin = dataset.samples(dataset.config.pick_ensuring_margin)
    window = MODEL_WINDOW
    p_pick, crop_offset = meta["p_arrival_sample"], meta["crop_offset"]

    pick_inside = (p_pick + margin - window < crop_offset) & (crop_offset < p_pick - margin)
    return ((meta["label"] != "eq") | pick_inside).to_numpy()


def evaluate(run, fold, dataset, epoch=None, filters=(crop_offset_filter,)):
    """
    ROC of `run` (trained on `fold`) on the test part of the same fold of `dataset`.
    Uses the epoch with the lowest validation loss unless `epoch` is given. Each filter
    maps (metadata, Dataset) to a boolean mask of the traces to keep.
    """
    epoch = best_epoch(run, fold) if epoch is None else epoch

    if not has_scores(run, fold, dataset.name, epoch):
        test(run, fold, epoch, dataset)

    out = results_dir(run, fold, dataset.name)
    scores = pd.read_csv(out / f"scores{epoch}.csv")["eq_probabilities"].to_numpy()
    meta = pd.read_csv(out / "meta.csv")

    keep = np.ones(len(meta), dtype=bool)
    for f in filters:
        keep &= f(meta, dataset)

    fpr, tpr, thresholds = roc_curve(meta["label"][keep] == "eq", scores[keep])
    return {"epoch": epoch, "auc": auc(fpr, tpr), "n_traces": int(keep.sum()),
            "fpr": fpr, "tpr": tpr, "thresholds": thresholds}


def test(run, fold, epoch, dataset):
    """Writes scores{epoch}.csv and meta.csv (same row order) for the test part of `fold`."""
    out = results_dir(run, fold, dataset.name)
    out.mkdir(parents=True, exist_ok=True)

    model = load_model(run, fold, epoch)
    seq = dataset.sequence(fold, "test", labels=False)
    scores = [earthquake_score(model.aligned_representations(seq[i])) for i in range(len(seq))]

    pd.DataFrame({"eq_probabilities": np.concatenate(scores)}).to_csv(out / f"scores{epoch}.csv")
    dataset.metadata(fold, "test").to_csv(out / "meta.csv")


def has_scores(run, fold, dataset_name, epoch):
    out = results_dir(run, fold, dataset_name)
    return (out / f"scores{epoch}.csv").exists() and (out / "meta.csv").exists()


def best_epoch(run, fold):
    """The epoch with the lowest validation loss."""
    return int(pd.read_csv(history_path(run, fold))["val_loss"].idxmin())


def load_model(run, fold, epoch):
    model = RepresentationLearningMultipleAutoencoder()
    model(np.zeros((1, model.N_TIMESTEPS, model.N_CHANNELS), dtype=np.float32))  # builds the weights
    model.load_weights(str(checkpoint_path(run, fold, epoch)))
    return model
