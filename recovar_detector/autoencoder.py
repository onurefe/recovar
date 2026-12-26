"""The convolutional autoencoder each ensemble member of the detector is."""
from tensorflow import keras

from .layers import Downsample, Padding, ResIdentity, Upsample, UpsampleNoactivation

LATENT_CHANNELS = 64


class AutoencoderBlock(keras.Model):
    """
    3000 samples (30 s at 100 Hz) -> 94 latent timesteps of 64 channels -> 3000 samples. The latent
    sequence keeps the time axis: each step is 32 samples long.
    """
    N_TIMESTEPS = 3000
    # Samples added on each side after the second downsampling, so that the three further
    # halvings divide evenly (750 -> 752); the decoder crops them again.
    MIDDLE_PAD = 1

    def __init__(self, n_channels=3, name="autoencoder_block"):
        """n_channels: input channels, all reconstructed (3: one station; 9: three stations)."""
        super().__init__(name=name)
        self.down1 = Downsample(8, 15, name="down_1")  # 3000 -> 1500
        self.down2 = Downsample(16, 13, name="down_2")  # 1500 -> 750
        self.pad1 = Padding([self.MIDDLE_PAD, self.MIDDLE_PAD])  # 750 -> 752
        self.down3 = Downsample(32, 11, name="down_3")  # 752 -> 376
        self.down4 = Downsample(64, 9, name="down_4")  # 376 -> 188
        self.down5 = Downsample(LATENT_CHANNELS, 7, name="down_5")  # 188 -> 94

        self.resid1 = ResIdentity(LATENT_CHANNELS, 5, name="resid_1")
        self.resid2 = ResIdentity(LATENT_CHANNELS, 5, name="resid_2")
        self.resid3 = ResIdentity(LATENT_CHANNELS, 5, name="resid_3")
        self.resid4 = ResIdentity(LATENT_CHANNELS, 5, name="resid_4")
        self.resid5 = ResIdentity(LATENT_CHANNELS, 5, name="resid_5")

        self.up1 = Upsample(32, 7, name="up_1")  # 94 -> 188
        self.up2 = Upsample(16, 9, name="up_2")  # 188 -> 376
        self.up3 = Upsample(8, 11, name="up_3")  # 376 -> 752
        self.crop1 = keras.layers.Cropping1D(cropping=(self.MIDDLE_PAD, self.MIDDLE_PAD))  # 752 -> 750
        self.up4 = Upsample(4, 13, name="up_4")  # 750 -> 1500
        self.up5 = UpsampleNoactivation(n_channels, 15, name="up_5")

    def encode(self, x, training=False):
        for layer in (self.down1, self.down2):
            x = layer(x, training=training)
        x = self.pad1(x)
        for layer in (self.down3, self.down4, self.down5,
                      self.resid1, self.resid2, self.resid3, self.resid4, self.resid5):
            x = layer(x, training=training)
        return x

    def decode(self, f, training=False):
        for layer in (self.up1, self.up2, self.up3):
            f = layer(f, training=training)
        f = self.crop1(f)
        for layer in (self.up4, self.up5):
            f = layer(f, training=training)
        return f

    def call(self, x, training=False):
        """(latent sequence, reconstruction)"""
        f = self.encode(x, training=training)
        return f, self.decode(f, training=training)


class AutoencoderBlock60s(AutoencoderBlock):
    """
    6000 samples (60 s at 100 Hz) with one more encoding and one more decoding stage:

        encoder  6000 -> down_0 -> 3000 -> (the 30 s encoder) -> 94
        decoder  94 -> (up_1 ... up_4) -> 1500 -> up_4b -> 3000 -> up_5 -> 6000

    94 latent timesteps, as in the 30 s block, each 64 samples long.
    """
    N_TIMESTEPS = 6000

    def __init__(self, n_channels=3, name="autoencoder_block_60s"):
        super().__init__(n_channels, name=name)
        self.down0 = Downsample(8, 15, name="down_0")  # 6000 -> 3000
        self.up4b = Upsample(4, 15, name="up_4b")  # 1500 -> 3000

    def encode(self, x, training=False):
        return super().encode(self.down0(x, training=training), training=training)

    def decode(self, f, training=False):
        for layer in (self.up1, self.up2, self.up3):
            f = layer(f, training=training)
        f = self.crop1(f)
        for layer in (self.up4, self.up4b, self.up5):
            f = layer(f, training=training)
        return f


class AutoencoderBlock60sFiveStage(AutoencoderBlock):
    """
    6000 samples (60 s at 100 Hz) through the 30 s block's five stages, so the time axis is compressed
    as much as there: 188 latent timesteps of 32 samples. Only the middle padding differs.

        encoder  6000 -> 3000 -> 1500 -> (pad) 1504 -> 752 -> 376 -> 188
        decoder  188 -> 376 -> 752 -> 1504 -> (crop) 1500 -> 3000 -> 6000
    """
    N_TIMESTEPS = 6000
    MIDDLE_PAD = 2  # 1500 -> 1504

    def __init__(self, n_channels=3, name="autoencoder_block_60s_five_stage"):
        super().__init__(n_channels, name=name)


# The names say the window at 100 Hz.
ARCHITECTURES = {"30s": AutoencoderBlock, "60s": AutoencoderBlock60s, "60s_five_stage": AutoencoderBlock60sFiveStage}
