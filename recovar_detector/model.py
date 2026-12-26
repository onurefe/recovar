"""
The RECOVAR detector.

Five autoencoders with the same architecture and different random weights learn to reconstruct the same
unlabeled windows. Each gets a convolutional alignment head that maps its latent sequence into a space the
members share. The heads are trained to make the members agree, which is only possible for what all of them
encode; the score of a window is how well they agree on it (agreement.py).
"""
from itertools import combinations

import h5py
import tensorflow as tf
from tensorflow import keras

from .agreement import agreement_score
from .autoencoder import ARCHITECTURES, LATENT_CHANNELS
from .config import BATCH_SIZE
from .layers import AddNoise, NormalizeStd
from .utils import demean, l2_distance, l2_normalize

N_MEMBERS = 5


class AlignmentHead(keras.layers.Layer):
    """
    A linear convolution over `kernel_size` latent steps (no bias, no activation), then batch normalization
    without scale or offset. kernel_size 1 is a pointwise convolution: the same linear map at every step.

    The gradient stops at the input, so the alignment loss trains the heads and never the encoders. The
    input is reflect-padded, so that the edges carry no padding artefact the members could agree on.
    """

    def __init__(self, kernel_size=1, channels=LATENT_CHANNELS, name="alignment_head"):
        super().__init__(name=name)
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("The alignment kernel must be a positive odd number of latent steps.")
        self.half = kernel_size // 2
        self.conv = keras.layers.Conv1D(channels, kernel_size, use_bias=False, kernel_initializer="glorot_normal")
        self.bn = keras.layers.BatchNormalization(center=False, scale=False)

    def call(self, f, training=False):
        f = tf.pad(tf.stop_gradient(f), [[0, 0], [self.half, self.half], [0, 0]], mode="REFLECT")
        return self.bn(self.conv(f), training=training)


class RecovarDetector(keras.Model):
    """
    detector.score(x) gives the earthquake score of each window. Training minimizes the losses the model
    adds itself (no labels): fit(x) works after compile(optimizer).

    architecture: a key of ARCHITECTURES; sets the window length (n_timesteps).
    n_channels: input channels (3: the components of one station; 9: three stations side by side). Every
        member encodes and reconstructs all of them.
    alignment_kernel: latent steps each alignment head spans (1: pointwise).
    alignment_top_k: None aligns the members by their correlation over the whole window, an average over the
        latent steps. An integer k aligns them by the mean of their k best-agreeing steps instead, so that
        a short, impulsive event counts as much as a long one.
    """

    def __init__(self, architecture="30s", n_channels=3, alignment_kernel=1, alignment_top_k=None,
                 input_noise_std=1e-6, name="recovar_detector"):
        super().__init__(name=name)
        block = ARCHITECTURES[architecture]
        self.n_timesteps, self.n_channels = block.N_TIMESTEPS, n_channels
        self.alignment_top_k = alignment_top_k
        self._config = dict(architecture=architecture, n_channels=n_channels, alignment_kernel=alignment_kernel,
                            alignment_top_k=alignment_top_k, input_noise_std=input_noise_std, name=name)

        self.normalize1 = NormalizeStd(name="normalize_1")
        self.add_noise = AddNoise(stddev=input_noise_std)
        self.normalize2 = NormalizeStd(name="normalize_2")
        self.autoencoders = [block(n_channels, name=f"autoencoder_block{i + 1}") for i in range(N_MEMBERS)]
        self.heads = [AlignmentHead(alignment_kernel, name=f"alignment_head{i + 1}") for i in range(N_MEMBERS)]

    def get_config(self):
        return dict(self._config)

    def call(self, inputs, training=False, recon_weights=None):
        """
        (aligned representations (batch, members, latent steps, channels),
         reconstructions (batch, members, timesteps, n_channels))

        recon_weights: per-sample weights (batch, timesteps) of the squared reconstruction error. They change
        only the training loss, never the outputs.
        """
        x = self._normalize(inputs)
        latents, reconstructions = zip(*[member(x, training=training) for member in self.autoencoders])
        aligned = [head(f, training=training) for head, f in zip(self.heads, latents)]
        self.add_loss(self._reconstruction_loss(x, reconstructions, recon_weights) + self._alignment_loss(aligned))
        return tf.stack(aligned, axis=1), tf.stack(reconstructions, axis=1)

    def score(self, x, zero_lag=False, top_k=None, batch_size=BATCH_SIZE):
        """Earthquake scores (n,) in [0, 1) of the windows x (n, n_timesteps, n_channels); see agreement_score."""
        return tf.concat([agreement_score(self.aligned_representations(x[i:i + batch_size]), zero_lag, top_k)
                          for i in range(0, len(x), batch_size)], axis=0).numpy()

    def aligned_representations(self, x):
        """The members' aligned latent sequences (batch, members, latent steps, channels)."""
        x = self._normalize(x)
        return tf.stack([head(member.encode(x)) for head, member in zip(self.heads, self.autoencoders)], axis=1)

    def _normalize(self, x):
        return self.normalize2(self.add_noise(self.normalize1(tf.cast(x, tf.float32))))

    def _reconstruction_loss(self, x, reconstructions, weights=None):
        """
        RMS distance between the input and each member's reconstruction, averaged over windows and members.
        With weights: sqrt(mean of w * error^2) per window (the same when w = 1).
        """
        if weights is None:
            distances = [tf.reduce_mean(l2_distance(x, y)) for y in reconstructions]
        else:
            w = tf.cast(weights, tf.float32)[:, :, None]
            distances = [tf.reduce_mean(tf.sqrt(tf.reduce_mean(w * tf.square(demean(x) - demean(y)), axis=[1, 2])))
                         for y in reconstructions]
        return tf.add_n(distances) / len(distances)

    def _alignment_loss(self, aligned):
        """
        Mean distance between every pair of members, each channel demeaned and scaled to unit RMS over time:
        the RMS difference over the window, or with alignment_top_k 1 minus the mean of the k largest
        per-step correlations.
        """
        z = [l2_normalize(demean(a, axis=1), axis=1) for a in aligned]
        if self.alignment_top_k is None:
            distances = [tf.reduce_mean(tf.sqrt(tf.reduce_mean(tf.square(a - b), axis=[1, 2])))
                         for a, b in combinations(z, 2)]
        else:
            distances = [1.0 - tf.reduce_mean(tf.math.top_k(tf.reduce_mean(a * b, axis=2), k=self.alignment_top_k).values)
                         for a, b in combinations(z, 2)]
        return tf.add_n(distances) / len(distances)

    def load_weights(self, filepath, *args, **kwargs):
        """
        Loads a checkpoint, building the model first if needed. Checkpoints from before the model had
        alignment heads (among them models/representation_cross_covariances.h5) are recognized and converted.
        """
        if not self.built:
            self(tf.zeros((1, self.n_timesteps, self.n_channels)))
        if str(filepath).endswith(".h5"):
            with h5py.File(filepath, "r") as f:
                if "linear_1" in "".join(_names(f["top_level_model_weights"], "weight_names")):
                    return self._load_original_layout(f)
        return super().load_weights(filepath, *args, **kwargs)

    def _load_original_layout(self, f):
        """
        The original layout: autoencoder_block<i>, one batch normalization per member (numbered arbitrarily, in
        member order), and the alignment maps linear_<i>, either a matrix W applied as W f at every step or
        already a convolution kernel (steps, in, out).
        """
        maps = [f["top_level_model_weights"][n][()] for n in _names(f["top_level_model_weights"], "weight_names")]
        norms = [n for n in _names(f, "layer_names") if n.startswith("batch_normalization")]
        for i, (member, head) in enumerate(zip(self.autoencoders, self.heads)):
            _assign(member, f[f"autoencoder_block{i + 1}"])
            _assign(head.bn, f[norms[i]])
            head.conv.kernel.assign(maps[i].T[None] if maps[i].ndim == 2 else maps[i])


def _names(group, attribute):
    return [n.decode() if isinstance(n, bytes) else n for n in group.attrs[attribute]]


def _assign(layer, group):
    variables = layer.trainable_weights + layer.non_trainable_weights
    names = _names(group, "weight_names")
    if len(variables) != len(names):
        raise ValueError(f"{layer.name} has {len(variables)} weights; the checkpoint has {len(names)}.")
    for variable, name in zip(variables, names):
        variable.assign(group[name][()])
