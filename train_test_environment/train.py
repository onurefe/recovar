"""
Trains one fold of a run. Standard and dynamic training are the same loop; they differ
only in which samples of each step are kept (see RunConfig).
"""
import json
from dataclasses import asdict

import numpy as np
import pandas as pd
import tensorflow as tf

from recovar import RepresentationLearningMultipleAutoencoder, earthquake_score
from .config import run_dir, checkpoint_path, history_path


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

    train_seq = dataset.sequence(fold, "train")
    val_seq = dataset.sequence(fold, "val")
    if len(train_seq) == 0:
        raise ValueError(f"Fold {fold} of {dataset.name} has no training batches.")

    model = RepresentationLearningMultipleAutoencoder()
    model(train_seq[0][0])  # builds the weights
    if model.N_TIMESTEPS != run.data.samples(run.data.model_window):
        raise ValueError("DataConfig.model_window doesn't match the model's input length.")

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
            x = select_top_scoring(model, x, n_kept_samples(run, kept, len(group)))
            losses.append(float(train_step(x)))

            if (group_idx + 1) % 10 == 0:
                print(f"  step {group_idx + 1}/{len(groups)}, loss: {losses[-1]:.4f}")

        val_loss = np.mean([float(loss_step(val_seq[i][0])) for i in range(len(val_seq))])
        history.append({"loss": float(np.mean(losses)), "val_loss": float(val_loss)})
        print(f"  loss: {history[-1]['loss']:.4f}, val_loss: {history[-1]['val_loss']:.4f}")

        model.save_weights(str(checkpoint_path(run, fold, epoch)))
        pd.DataFrame(history).to_csv(history_path(run, fold))


def is_trained(run, fold):
    path = history_path(run, fold)
    return path.exists() and len(pd.read_csv(path)) >= run.epochs


def make_train_step(model, optimizer):
    """One gradient step on the model's own loss (the losses it adds in call())."""
    @tf.function(reduce_retracing=True)
    def train_step(x):
        with tf.GradientTape() as tape:
            model(x, training=True)
            loss = tf.add_n(model.losses)
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return loss

    return train_step


def make_loss_step(model):
    @tf.function(reduce_retracing=True)
    def loss_step(x):
        model(x, training=False)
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


def select_top_scoring(model, x, n_keep):
    """The n_keep samples of x with the highest earthquake score (all of x if n_keep >= len(x))."""
    if n_keep >= len(x):
        return x
    scores = earthquake_score(model.aligned_representations(x))
    return x[np.argsort(scores)[::-1][:n_keep]]


def _batch_groups(n_batches, group_size):
    return [list(range(start, min(start + group_size, n_batches)))
            for start in range(0, n_batches, group_size)]


def _save_run_config(run):
    path = run_dir(run) / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({"name": run.name, **asdict(run)}, f, indent=2)
