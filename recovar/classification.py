import tensorflow as tf
import numpy as np
from itertools import combinations


def earthquake_score(representations):
    """
    Scores each waveform by how well the ensemble's aligned representations
    agree with each other around zero lag.

    Parameters
    ----------
    representations : tensor of shape (batch, n_members, timesteps, channels)
        Output of RepresentationLearningMultipleAutoencoder.aligned_representations.

    Returns
    -------
    np.ndarray of shape (batch,)
        Unnormalized earthquake probabilities in [0, 1).
    """
    n_members = representations.shape[1]

    covariances = [
        cross_covariance(representations[:, i], representations[:, j])
        for i, j in combinations(range(n_members), 2)
    ]
    fcov = tf.reduce_mean(tf.stack(covariances), axis=0)

    return eq_metric(fcov)


def cross_covariance(a, b):
    """
    Circular cross covariance between two multichannel signals of shape
    (batch, timesteps, channels), summed over channels and centered at zero lag.
    Returns a tensor of shape (batch, timesteps).
    """
    shape = tf.shape(a)
    timesteps = shape[1]
    channels = shape[2]

    # Demean each channel over time axes.
    a = a - tf.reduce_mean(a, axis=(1), keepdims=True)
    b = b - tf.reduce_mean(b, axis=(1), keepdims=True)

    a = a / tf.sqrt(tf.cast(channels, tf.float32))
    b = b / tf.sqrt(tf.cast(channels, tf.float32))

    # Swap channels and timesteps axis.
    a = tf.transpose(a, perm=[0, 2, 1])
    b = tf.transpose(b, perm=[0, 2, 1])

    # Cast to complex128 since fft with lower accuracy degrades performance.
    a = tf.cast(a, tf.complex128)
    b = tf.cast(b, tf.complex128)

    # Obtain frequency domain representation.
    aw = tf.signal.fft(a)
    bw = tf.signal.fft(b)

    # Get cross covariance in frequency domain(multiplication is applied)
    cw = aw * tf.math.conj(bw)

    # Obtain cross covariation function in time domain.
    c = tf.signal.ifft(cw)

    # Cast back to lower precision and then center the cross covariance function.
    c = tf.math.real(c)
    c = tf.cast(c, tf.float32)
    c = tf.roll(c, shift=(timesteps) // 2, axis=2)

    # Calculate mean cross variance by summing along channel.
    c = tf.reduce_sum(c, axis=1)

    return c


def gaussian_window(timesteps, sigma=1.25, axis=1):
    t = np.expand_dims(
        np.linspace(-timesteps/2., timesteps/2., timesteps), axis=0
    )
    g = np.exp(-np.power(t, 2.0) / (2 * np.power(sigma, 2.0)))
    return g / np.sum(g, axis=axis, keepdims=True)


def eq_metric(fcov):
    n_timesteps = np.shape(fcov)[1]
    g = gaussian_window(n_timesteps)
    z = np.maximum(np.mean(fcov * g, axis=1), 0)
    return (1. - np.exp(-z))
