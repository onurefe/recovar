"""
Trains one fold of a run. Standard and dynamic training are the same loop; they differ
only in which samples of each step are kept (see RunConfig).
"""
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import tensorflow as tf

from recovar_detector import BATCH_SIZE, RecovarDetector
from .config import run_dir, checkpoint_path, history_path

def build_model(run):
    """The detector `run` trains, with fresh weights."""
    return RecovarDetector(run.model, n_channels=run.channels, alignment_kernel=run.alignment_kernel,
                           alignment_top_k=run.alignment_top_k)


def train(run, fold, dataset):
    """
    Trains `run` on one fold of `dataset` (a data.Dataset built with run.data). Saves the
    weights after every epoch and the loss history. Skips folds that are already trained.
    """
    if is_trained(run, fold):
        print(f"{run.name} fold {fold}: already trained, skipping.")
        return

    _save_run_config(run)
    history_path(run, fold).parent.mkdir(parents=True, exist_ok=True)

    if run.inputs is None:
        train_seq = dataset.sequence(fold, "train")
        val_seq = dataset.sequence(fold, "val")
    else:
        train_seq = dataset.input_sequence(fold, "train", run.inputs)
        val_seq = dataset.input_sequence(fold, "val", run.inputs)
        if train_seq[0][0].shape[-1] != run.channels:
            raise ValueError(f"{run.inputs} inputs have {train_seq[0][0].shape[-1]} channels; run.channels is {run.channels}.")
    train_w = val_w = None
    if run.recon_weights is not None:
        source, normalization = run.recon_weights.rsplit("_", 1)
        compress = source.endswith("log")  # "<source>log": log(1 + curve), e.g. "kllog"
        if compress:
            source = source[:-3]
            if normalization == "global":
                raise ValueError("Compressed weights are only implemented with local normalization.")
        train_w, train_mean = dataset.weight_sequence(fold, "train", source)
        val_w, _ = dataset.weight_sequence(fold, "val", source)

        def weights(seq, i):
            w = seq[i]
            if compress:
                w = np.log1p(w)
            if normalization == "global":
                return w / train_mean
            return w / w.mean(axis=1, keepdims=True)
    if len(train_seq) == 0:
        raise ValueError(f"Fold {fold} of {dataset.name} has no training batches.")

    model = build_model(run)
    model(train_seq[0][0])  # builds the weights

    optimizer = tf.keras.optimizers.Adam(**asdict(run.optimizer))
    train_step = make_train_step(model, optimizer)
    loss_step = make_loss_step(model)

    history = []
    for epoch in range(run.epochs):
        kept = kept_batches(run, epoch)
        print(f"{run.name} fold {fold}, epoch {epoch}: keeping {kept:.2f} of every "
              f"{run.batch_multiplier} batches")

        losses = []
        groups = _batch_groups(len(train_seq), run.batch_multiplier)
        for group_idx, group in enumerate(groups):
            x = np.concatenate([train_seq[i][0] for i in group], axis=0)
            if train_w is not None:  # standard training only (RunConfig checks), so every sample is kept
                w = np.concatenate([weights(train_w, i) for i in group], axis=0)
                losses.append(float(train_step(x, w)))
            else:
                x = select_top_scoring(model, x, n_kept_samples(run, kept, len(group)), top_k=run.alignment_top_k)
                losses.append(float(train_step(x)))

            if (group_idx + 1) % 10 == 0:
                print(f"  step {group_idx + 1}/{len(groups)}, loss: {losses[-1]:.4f}")

        val_loss = np.mean([float(loss_step(val_seq[i][0]) if val_w is None else loss_step(val_seq[i][0], weights(val_w, i)))
                            for i in range(len(val_seq))])
        history.append({"loss": float(np.mean(losses)), "val_loss": float(val_loss)})
        print(f"  loss: {history[-1]['loss']:.4f}, val_loss: {history[-1]['val_loss']:.4f}")

        model.save_weights(str(checkpoint_path(run, fold, epoch)))
        pd.DataFrame(history).to_csv(history_path(run, fold))


def is_trained(run, fold):
    path = history_path(run, fold)
    return path.exists() and len(pd.read_csv(path)) >= run.epochs


def make_train_step(model, optimizer, max_samples=BATCH_SIZE):
    """
    One gradient step on the model's own loss (the losses it adds in call()). Inputs larger than
    max_samples (dynamic training keeps up to batch_multiplier batches per step) are split into
    chunks whose gradients are averaged, weighted by chunk size, before the single optimizer
    step: the same step as on the whole input, except that batch normalisation sees the
    statistics of each chunk. This keeps GPU memory at one batch's worth.
    """
    @tf.function(reduce_retracing=True)
    def train_step(x, w=None):
        with tf.GradientTape() as tape:
            model(x, training=True, recon_weights=w)
            loss = tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    @tf.function(reduce_retracing=True)
    def gradient_step(x, w=None):
        with tf.GradientTape() as tape:
            model(x, training=True, recon_weights=w)
            loss = tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        return loss, [g if g is not None else tf.zeros_like(v) for g, v in zip(gradients, model.trainable_variables)]

    def accumulated_step(x, w=None):
        if len(x) <= max_samples:
            return train_step(x) if w is None else train_step(x, w)
        loss, total = 0.0, None
        for start in range(0, len(x), max_samples):
            chunk = x[start:start + max_samples]
            weight = len(chunk) / len(x)
            chunk_loss, gradients = (gradient_step(chunk) if w is None
                                     else gradient_step(chunk, w[start:start + max_samples]))
            loss += weight * float(chunk_loss)
            weighted = [weight * g for g in gradients]
            total = weighted if total is None else [a + b for a, b in zip(total, weighted)]
        optimizer.apply_gradients(zip(total, model.trainable_variables))
        return loss

    return accumulated_step


def make_loss_step(model):
    @tf.function(reduce_retracing=True)
    def loss_step(x, w=None):
        model(x, training=False, recon_weights=w)
        return tf.add_n(model.losses)

    return loss_step


def kept_batches(run, epoch):
    """Batches' worth of samples kept per step: shrinks linearly from all to keep_top_batches."""
    m, k = run.batch_multiplier, run.keep_top_batches
    return m - (epoch / run.epochs) * (m - k)


def n_kept_samples(run, kept, n_batches_in_group):
    if n_batches_in_group == run.batch_multiplier:
        return int(kept * run.data.batch_size)
    # The last group of an epoch can be smaller; keep the same share of it.
    return max(1, int(kept * run.data.batch_size * n_batches_in_group / run.batch_multiplier))


def select_top_scoring(model, x, n_keep, top_k=None):
    """
    The n_keep samples of x with the highest earthquake score (all of x if n_keep >= len(x)).
    With top_k (a model trained with the top-k alignment loss), the score is the matching top-k
    score, so the samples kept are those the model's own alignment marks as events.
    """
    if n_keep >= len(x):
        return x
    scores = model.score(x, top_k=top_k)
    return x[np.argsort(scores)[::-1][:n_keep]]


def _batch_groups(n_batches, group_size):
    return [list(range(start, min(start + group_size, n_batches)))
            for start in range(0, n_batches, group_size)]


def _save_run_config(run):
    path = run_dir(run) / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"name": run.name, **asdict(run)}, f, indent=2)
