import tensorflow as tf
from tensorflow import keras
from itertools import combinations
from recovar.config import BATCH_SIZE
from recovar.layers import AddNoise, NormalizeStd
from recovar.utils import demean, l2_normalize, l2_distance
from recovar.layers import (Downsample,
                                     Upsample,
                                     UpsampleNoactivation,
                                     ResIdentity,
                                     Padding)

@tf.keras.utils.register_keras_serializable()
class AutoencoderBlock(keras.Model):
    N_TIMESTEPS = 3000
    N_CHANNELS = 3
    # Samples added on each side after the second downsampling, so that the three further
    # halvings divide evenly (750 -> 752); the decoder crops them again.
    MIDDLE_PAD = 1

    def __init__(self, name="autoencoder_block", *args, **kwargs):
        super(AutoencoderBlock, self).__init__(name=name, **kwargs)

    def get_config(self):
        config = super(AutoencoderBlock, self).get_config()
        return config

    def build(self, input_shape=None):  # Create the state of the layer (weights)
        self.inp = keras.layers.InputLayer(
            (self.N_TIMESTEPS, self.N_CHANNELS), batch_size=BATCH_SIZE
        )

        self.down1 = Downsample(8, 15, name="down_1")  # 3000 -> 1500
        self.down2 = Downsample(16, 13, name="down_2")  # 1500 -> 750
        self.pad1 = Padding([self.MIDDLE_PAD, self.MIDDLE_PAD])  # 750 -> 752
        self.down3 = Downsample(32, 11, name="down_3")  # 752 -> 376
        self.down4 = Downsample(64, 9, name="down_4")  # 376 -> 188
        self.down5 = Downsample(64, 7, name="down_5")  # 188 -> 94

        self.resid1 = ResIdentity(64, 5, name="resid_1")
        self.resid2 = ResIdentity(64, 5, name="resid_2")
        self.resid3 = ResIdentity(64, 5, name="resid_3")
        self.resid4 = ResIdentity(64, 5, name="resid_4")
        self.resid5 = ResIdentity(64, 5, name="resid_5")

        self.up1 = Upsample(32, 7, name="up_1")  # 94 -> 188
        self.up2 = Upsample(16, 9, name="up_2")  # 188 -> 376
        self.up3 = Upsample(8, 11, name="up_3")  # 376 -> 752
        self.crop1 = tf.keras.layers.Cropping1D(cropping=(self.MIDDLE_PAD, self.MIDDLE_PAD))  # 752 -> 750
        self.up4 = Upsample(4, 13, name="up_4")  # 750 -> 1500
        self.up5 = UpsampleNoactivation(3, 15, name="up_5")

    def _encoder(self, x, training):
        x = self.down1(x, training=training)
        x = self.down2(x, training=training)
        x = self.pad1(x)
        x = self.down3(x, training=training)
        x = self.down4(x, training=training)
        x = self.down5(x, training=training)

        x = self.resid1(x, training=training)
        x = self.resid2(x, training=training)
        x = self.resid3(x, training=training)
        x = self.resid4(x, training=training)
        x = self.resid5(x, training=training)

        return x

    def _decoder(self, x, training):
        x = self.up1(x, training=training)
        x = self.up2(x, training=training)
        x = self.up3(x, training=training)
        x = self.crop1(x)
        x = self.up4(x, training=training)
        x = self.up5(x, training=training)

        return x

    def call(self, inputs, training=False):
        x = self.inp(inputs)
        x = tf.cast(x, dtype=tf.float32)

        f = self._encoder(x, training=training)
        y = self._decoder(f, training=training)

        return f, y
    



@tf.keras.utils.register_keras_serializable()
class AutoencoderBlock60s(AutoencoderBlock):
    """
    AutoencoderBlock for 60 s windows at 100 Hz (6000 samples), with one more encoding and
    one more decoding stage than the 30 s block:

        encoder  6000 -> down_0 -> 3000 -> (the 30 s encoder) -> 94
        decoder  94 -> (up_1 ... up_4) -> 1500 -> up_4b -> 3000 -> up_5 -> 6000

    The latent sequence has 94 timesteps, as in the 30 s block, each ~0.64 s long. down_1
    now takes 8 channels instead of 3; every other layer has the 30 s block's name and
    shape, so transfer_weights can start a 60 s model from 30 s weights.
    """
    N_TIMESTEPS = 6000

    def __init__(self, name="autoencoder_block_60s", *args, **kwargs):
        super(AutoencoderBlock60s, self).__init__(name=name, **kwargs)

    def build(self, input_shape=None):
        super(AutoencoderBlock60s, self).build(input_shape)
        self.down0 = Downsample(8, 15, name="down_0")  # 6000 -> 3000
        self.up4b = Upsample(4, 15, name="up_4b")  # 1500 -> 3000

    def _encoder(self, x, training):
        x = self.down0(x, training=training)
        return super(AutoencoderBlock60s, self)._encoder(x, training)

    def _decoder(self, x, training):
        x = self.up1(x, training=training)
        x = self.up2(x, training=training)
        x = self.up3(x, training=training)
        x = self.crop1(x)
        x = self.up4(x, training=training)
        x = self.up4b(x, training=training)
        x = self.up5(x, training=training)

        return x


@tf.keras.utils.register_keras_serializable()
class AutoencoderBlock60sFiveStage(AutoencoderBlock):
    """
    AutoencoderBlock for 60 s windows at 100 Hz (6000 samples) with the 30 s block's five
    encoding stages, so the time axis is compressed as much as in the 30 s block:

        encoder  6000 -> 3000 -> 1500 -> (pad) 1504 -> 752 -> 376 -> 188
        decoder  188 -> 376 -> 752 -> 1504 -> (crop) 1500 -> 3000 -> 6000

    188 latent timesteps, each ~0.32 s long as in the 30 s block. The layers are the 30 s
    block's; only the middle padding differs.
    """
    N_TIMESTEPS = 6000
    MIDDLE_PAD = 2  # 1500 -> 1504

    def __init__(self, name="autoencoder_block_60s_five_stage", *args, **kwargs):
        super(AutoencoderBlock60sFiveStage, self).__init__(name=name, **kwargs)


@tf.keras.utils.register_keras_serializable()
class RepresentationLearningMultipleAutoencoder(keras.Model):
    N_TIMESTEPS = 3000
    N_CHANNELS = 3
    BLOCK = AutoencoderBlock

    def __init__(
        self,
        name="representation_learning_autoencoder_ensemble",
        input_noise_std=1e-6,
        eps=1e-27,
        *args,
        **kwargs
    ):
        super(RepresentationLearningMultipleAutoencoder, self).__init__(name=name, **kwargs)
        self.input_noise_std = input_noise_std
        self.eps = eps

    def get_config(self):
        config = super(RepresentationLearningMultipleAutoencoder, self).get_config()
        return config

    def build(self, input_shape=None):  # Create the state of the layer (weights)
        self.inp = keras.layers.InputLayer(
            (self.N_TIMESTEPS, self.N_CHANNELS), batch_size=BATCH_SIZE
        )

        self.normalize1 = NormalizeStd(name="normalize_1")
        self.add_noise = AddNoise(stddev=self.input_noise_std)
        self.normalize2 = NormalizeStd(name="normalize_2")

        self.autoencoder1 = self.BLOCK("autoencoder_block1")
        self.autoencoder2 = self.BLOCK("autoencoder_block2")
        self.autoencoder3 = self.BLOCK("autoencoder_block3")
        self.autoencoder4 = self.BLOCK("autoencoder_block4")
        self.autoencoder5 = self.BLOCK("autoencoder_block5")

        self.linear1 = tf.Variable(
            initial_value=tf.keras.initializers.GlorotNormal()(shape=(64, 64)),
            dtype=tf.float32,
            name="linear_1",
            trainable=True,
        )

        self.linear2 = tf.Variable(
            initial_value=tf.keras.initializers.GlorotNormal()(shape=(64, 64)),
            dtype=tf.float32,
            name="linear_2",
            trainable=True,
        )

        self.linear3 = tf.Variable(
            initial_value=tf.keras.initializers.GlorotNormal()(shape=(64, 64)),
            dtype=tf.float32,
            name="linear_3",
            trainable=True,
        )

        self.linear4 = tf.Variable(
            initial_value=tf.keras.initializers.GlorotNormal()(shape=(64, 64)),
            dtype=tf.float32,
            name="linear_4",
            trainable=True,
        )

        self.linear5 = tf.Variable(
            initial_value=tf.keras.initializers.GlorotNormal()(shape=(64, 64)),
            dtype=tf.float32,
            name="linear_5",
            trainable=True,
        )

        self.bn1 = tf.keras.layers.BatchNormalization(center=False, scale=False)
        self.bn2 = tf.keras.layers.BatchNormalization(center=False, scale=False)
        self.bn3 = tf.keras.layers.BatchNormalization(center=False, scale=False)
        self.bn4 = tf.keras.layers.BatchNormalization(center=False, scale=False)
        self.bn5 = tf.keras.layers.BatchNormalization(center=False, scale=False)

    def call(self, inputs, training=False):
        x = self.inp(inputs)
        x = tf.cast(x, dtype=tf.float32)

        x = self.normalize1(x)
        x = self.add_noise(x)
        x = self.normalize2(x)

        f1, y1 = self.autoencoder1(x, training=training)
        f2, y2 = self.autoencoder2(x, training=training)
        f3, y3 = self.autoencoder3(x, training=training)
        f4, y4 = self.autoencoder4(x, training=training)
        f5, y5 = self.autoencoder5(x, training=training)

        f1p = tf.transpose(
            tf.matmul(self.linear1, tf.stop_gradient(f1), transpose_b=True),
            perm=[0, 2, 1],
        )
        f2p = tf.transpose(
            tf.matmul(self.linear2, tf.stop_gradient(f2), transpose_b=True),
            perm=[0, 2, 1],
        )
        f3p = tf.transpose(
            tf.matmul(self.linear3, tf.stop_gradient(f3), transpose_b=True),
            perm=[0, 2, 1],
        )
        f4p = tf.transpose(
            tf.matmul(self.linear4, tf.stop_gradient(f4), transpose_b=True),
            perm=[0, 2, 1],
        )
        f5p = tf.transpose(
            tf.matmul(self.linear5, tf.stop_gradient(f5), transpose_b=True),
            perm=[0, 2, 1],
        )

        f1p = self.bn1(f1p, training=training)
        f2p = self.bn2(f2p, training=training)
        f3p = self.bn3(f3p, training=training)
        f4p = self.bn4(f4p, training=training)
        f5p = self.bn5(f5p, training=training)

        reconstruction_loss = self._get_reconstruction_loss(x, [y1, y2, y3, y4, y5])
        ensemble_distance_loss = self._get_ensemble_distance_loss(
            [f1p, f2p, f3p, f4p, f5p]
        )

        self.add_loss(reconstruction_loss + ensemble_distance_loss)

        return f1p, f2p, f3p, f4p, f5p, y1, y2, y3, y4, y5

    def aligned_representations(self, inputs):
        """
        Returns the aligned latent representations of the ensemble members,
        stacked into a tensor of shape (batch, n_members, timesteps, channels).
        """
        outputs = self(inputs, training=False)
        return tf.stack(outputs[:5], axis=1)

    def _get_ensemble_distance_loss(self, representations):
        """
        Mean distance between every pair of aligned representations.
        """
        pairs = list(combinations(representations, 2))
        distances = [
            tf.reduce_mean(self._l2_after_channel_normalizing(a, b), axis=0)
            for a, b in pairs
        ]

        return sum(distances) / len(pairs)

    def _get_reconstruction_loss(self, x, reconstructions):
        """
        Mean distance between the input and each member's reconstruction.
        """
        distances = [tf.reduce_mean(l2_distance(x, y), axis=0) for y in reconstructions]

        return sum(distances) / len(reconstructions)

    def _l2_after_channel_normalizing(self, x, y):
        x = demean(x, axis=1)
        y = demean(y, axis=1)

        x = l2_normalize(x, axis=1)
        y = l2_normalize(y, axis=1)

        distance = tf.sqrt(tf.reduce_mean(tf.square(x - y), axis=[1, 2]))

        return distance



@tf.keras.utils.register_keras_serializable()
class RepresentationLearningMultipleAutoencoder60s(RepresentationLearningMultipleAutoencoder):
    """
    The ensemble on 60 s windows at 100 Hz (6000 samples), with AutoencoderBlock60s members:
    94 latent timesteps of ~0.64 s each. Start it from a trained 30 s ensemble with
    transfer_weights.
    """
    N_TIMESTEPS = 6000
    BLOCK = AutoencoderBlock60s

    def __init__(self, name="representation_learning_autoencoder_ensemble_60s", *args, **kwargs):
        super(RepresentationLearningMultipleAutoencoder60s, self).__init__(name=name, **kwargs)


@tf.keras.utils.register_keras_serializable()
class RepresentationLearningMultipleAutoencoder60sFiveStage(RepresentationLearningMultipleAutoencoder):
    """
    The ensemble on 60 s windows at 100 Hz (6000 samples), with AutoencoderBlock60sFiveStage
    members: 188 latent timesteps of ~0.32 s each.
    """
    N_TIMESTEPS = 6000
    BLOCK = AutoencoderBlock60sFiveStage

    def __init__(self, name="representation_learning_autoencoder_ensemble_60s_five_stage", *args, **kwargs):
        super(RepresentationLearningMultipleAutoencoder60sFiveStage, self).__init__(name=name, **kwargs)


BLOCK_LAYERS = ["down1", "down2", "down3", "down4", "down5", "resid1", "resid2", "resid3", "resid4",
                "resid5", "up1", "up2", "up3", "up4", "up5"]


def transfer_weights(source, target):
    """
    Copies the weights of a built ensemble `source` (e.g. a trained 30 s one) into a built
    ensemble `target` (e.g. a 60 s one), layer by layer, wherever the layer exists in both and
    its weights have the same shapes: the autoencoder layers, the linear maps and the batch
    normalizations. Returns the names of the copied and of the skipped layers.
    """
    copied, skipped = [], []
    for i in range(1, 6):
        src, dst = getattr(source, f"autoencoder{i}"), getattr(target, f"autoencoder{i}")
        for name in BLOCK_LAYERS:
            sw, dw = getattr(src, name).get_weights(), getattr(dst, name).get_weights()
            if len(sw) == len(dw) and all(a.shape == b.shape for a, b in zip(sw, dw)):
                getattr(dst, name).set_weights(sw)
                copied.append(f"autoencoder{i}.{name}")
            else:
                skipped.append(f"autoencoder{i}.{name}")
        getattr(target, f"linear{i}").assign(getattr(source, f"linear{i}"))
        getattr(target, f"bn{i}").set_weights(getattr(source, f"bn{i}").get_weights())
        copied += [f"linear{i}", f"bn{i}"]
    return copied, skipped
