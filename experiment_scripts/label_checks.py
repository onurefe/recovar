"""What the window-level detection checks (obs_label_check, rutford_label_check) share."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

KS = ("all", 16, 4, 1)          # latent steps averaged: all = the whole window, 1 = the maximum
PAIRS = list(combinations(range(5), 2))
MID_STEPS = 94                  # latent steps of the 3000-sample model


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().values
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def model_scores(model, x):
    """(weighted (n,), {form: (n, steps) per-step agreement}) of windows x (n, samples, channels):
    the mean pairwise lag-0 covariance ("cov") or correlation ("norm") of the aligned representations."""
    from recovar_detector import agreement_score
    weighted, curves = [], []
    for b in range(0, len(x), 256):
        reps = model.aligned_representations(x[b:b + 256])
        weighted.append(np.asarray(agreement_score(reps)))
        r = reps.numpy().astype(np.float64)
        rc = r - r.mean(axis=2, keepdims=True)
        rn = rc / (1e-27 + np.sqrt((rc ** 2).mean(axis=2, keepdims=True)))
        curves.append({form: np.mean([(z[:, i] * z[:, j]).mean(-1) for i, j in PAIRS], axis=0)
                       for form, z in (("cov", rc), ("norm", rn))})
    return np.concatenate(weighted), {form: np.concatenate([c[form] for c in curves]) for form in curves[0]}


def top_k_scores(curves):
    """{score name: (n,) values}: the mean of the k largest per-step agreements, for each form and k."""
    out = {}
    for form, q in curves.items():
        # A longer model is also scored on its central 3 s only (the steps of the 3 s window),
        # as a sliding scan would use it: the same window, with context on both sides.
        parts = {"": q}
        if q.shape[1] > MID_STEPS:
            first = (q.shape[1] - MID_STEPS) // 2
            parts["_mid3s"] = q[:, first:first + MID_STEPS]
        for suffix, part in parts.items():
            part = -np.sort(-part, axis=1)
            for k in KS:
                out[f"{form}_k{k}{suffix}"] = part[:, :None if k == "all" else k].mean(1)
    return out


def load_run_model(weights):
    """The detector of a checkpoint, built as its run's config.json says (the default detector without one)."""
    weights = Path(weights)
    config = next((d / "config.json" for d in weights.parents if (d / "config.json").exists()), None)
    if config is None:
        from recovar_detector import RecovarDetector
        model = RecovarDetector()
    else:
        from train_test_environment.detector import RunConfig
        from train_test_environment.detector.train import build_model
        d = json.loads(config.read_text())
        d.pop("name", None)
        model = build_model(RunConfig.from_dict(d))
    model.load_weights(str(weights))
    return model
