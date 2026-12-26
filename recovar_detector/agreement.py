"""
How well the ensemble members agree on a window: the detector's score. Each member encodes the window on
its own; on an earthquake their aligned representations rise and fall together, on noise they don't.
"""
from itertools import combinations

import numpy as np
import tensorflow as tf

LAG_SIGMA = 1.25    # latent steps


def agreement_score(aligned, zero_lag=False, top_k=None):
    """
    Scores windows by the agreement of their aligned representations (batch, members, timesteps, channels).

    zero_lag: False (default) averages the members' cross covariance over the lags near zero, with
        Gaussian weights (LAG_SIGMA). True takes lag 0 only.
    top_k: an integer k instead averages the lag-0 agreement of the k best-agreeing latent steps
        (1: the maximum), for events that fill only a few steps. Overrides zero_lag.

    Returns (batch,) unnormalized earthquake probabilities in [0, 1).
    """
    if top_k is not None:
        z = tf.reduce_mean(tf.math.top_k(per_step_agreement(aligned), k=top_k).values, axis=1).numpy()
    elif zero_lag:
        z = tf.reduce_mean(per_step_agreement(aligned), axis=1).numpy()
    else:
        covariance = tf.reduce_mean(tf.stack([cross_covariance(aligned[:, i], aligned[:, j])
                                              for i, j in combinations(range(aligned.shape[1]), 2)]), axis=0)
        z = np.mean(covariance * _lag_weights(covariance.shape[1]), axis=1)
    return 1. - np.exp(-np.maximum(z, 0))


def cross_covariance(a, b):
    """
    Circular cross covariance of two sequences (batch, timesteps, channels), each channel demeaned,
    averaged over channels and centered at lag 0. Returns (batch, timesteps).
    """
    timesteps, channels = tf.shape(a)[1], tf.cast(tf.shape(a)[2], tf.float32)

    def spectrum(x):
        x = (x - tf.reduce_mean(x, axis=1, keepdims=True)) / tf.sqrt(channels)
        # complex128, since a less accurate FFT degrades the score.
        return tf.signal.fft(tf.cast(tf.transpose(x, perm=[0, 2, 1]), tf.complex128))

    c = tf.signal.ifft(spectrum(a) * tf.math.conj(spectrum(b)))
    c = tf.cast(tf.math.real(c), tf.float32)
    return tf.reduce_sum(tf.roll(c, shift=timesteps // 2, axis=2), axis=1)


def per_step_agreement(aligned):
    """
    Agreement at each latent step: for every pair of members the product of their representations (each
    channel demeaned over time), averaged over channels and pairs. Returns (batch, timesteps).
    """
    r = aligned - tf.reduce_mean(aligned, axis=2, keepdims=True)
    products = [tf.reduce_mean(r[:, i] * r[:, j], axis=-1) for i, j in combinations(range(aligned.shape[1]), 2)]
    return tf.reduce_mean(tf.stack(products), axis=0)


def _lag_weights(timesteps):
    t = np.linspace(-timesteps / 2., timesteps / 2., timesteps)[None]
    g = np.exp(-np.square(t) / (2 * LAG_SIGMA ** 2))
    return g / g.sum()
