import tensorflow as tf

@tf.keras.utils.register_keras_serializable()
class AddNoise(tf.keras.layers.Layer):
    def __init__(self, stddev, name="add_noise", *args, **kwargs):
        super(AddNoise, self).__init__(name=name, **kwargs)
        self.stddev = stddev

    def call(self, x):
        x = x + tf.random.normal(tf.shape(x), mean=0.0, stddev=self.stddev)
        return x


@tf.keras.utils.register_keras_serializable()
class NormalizeStd(tf.keras.layers.Layer):
    def __init__(self, axis=1, eps=1e-27, name="normalize_std", *args, **kwargs):
        super(NormalizeStd, self).__init__(name=name, **kwargs)
        self.axis = axis
        self.eps = eps

    def call(self, x):
        std = tf.math.reduce_std(x, axis=self.axis, keepdims=True)
        x = x / (self.eps + std)
        return x


@tf.keras.utils.register_keras_serializable()
class Padding(tf.keras.layers.Layer):
    def __init__(self, size=[0, 0], type="REFLECT", name="padding", *args, **kwargs):
        super(Padding, self).__init__(name=name, **kwargs)
        self.size = size
        self.type = type

    def call(self, x):
        return tf.pad(
            x,
            [
                [0, 0],
                self.size,
                [0, 0],
            ],
            mode="REFLECT",
        )


@tf.keras.utils.register_keras_serializable()
class Upsample(tf.keras.layers.Layer):
    def __init__(
        self, num_of_filters, filter_kernel_size, name="upsample", *args, **kwargs
    ):
        super(Upsample, self).__init__(name=name, **kwargs)
        self.up = tf.keras.layers.UpSampling1D(size=2)
        self.padding = Padding([filter_kernel_size // 2, filter_kernel_size // 2])
        self.conv = tf.keras.layers.Conv1D(
            num_of_filters, filter_kernel_size, padding="valid"
        )
        self.bn = tf.keras.layers.BatchNormalization(axis=-1)

    def call(self, input_tensor, training=False):
        x = self.up(input_tensor)
        x = self.padding(x)
        x = self.conv(x)
        x = self.bn(x, training=training)
        x = tf.nn.relu(x)

        return x


@tf.keras.utils.register_keras_serializable()
class UpsampleNoactivation(tf.keras.layers.Layer):
    def __init__(
        self,
        num_of_filters,
        filter_kernel_size,
        name="upsample_noactivation",
        *args,
        **kwargs
    ):
        super(UpsampleNoactivation, self).__init__(name=name, **kwargs)
        self.up = tf.keras.layers.UpSampling1D(size=2)
        self.padding = Padding([filter_kernel_size // 2, filter_kernel_size // 2])
        self.conv = tf.keras.layers.Conv1D(
            num_of_filters, filter_kernel_size, padding="valid"
        )
        self.bn = tf.keras.layers.BatchNormalization(axis=-1)

    def call(self, input_tensor, training=False):
        x = self.up(input_tensor)
        x = self.padding(x)
        x = self.conv(x)
        x = self.bn(x, training=training)

        return x


@tf.keras.utils.register_keras_serializable()
class Downsample(tf.keras.layers.Layer):
    def __init__(
        self, num_of_filters, filter_kernel_size, name="downsample", *args, **kwargs
    ):
        super(Downsample, self).__init__(name=name, **kwargs)
        self.padding = Padding([filter_kernel_size // 2, filter_kernel_size // 2])
        self.conv = tf.keras.layers.Conv1D(
            num_of_filters,
            filter_kernel_size,
            strides=2,
            padding="valid",
        )
        self.bn = tf.keras.layers.BatchNormalization(axis=-1)

    def call(self, x, training=False):
        x = self.padding(x)
        x = self.conv(x)
        x = self.bn(x, training=training)
        x = tf.nn.relu(x)

        return x


@tf.keras.utils.register_keras_serializable()
class ResIdentity(tf.keras.layers.Layer):
    def __init__(
        self, num_of_filters, filter_kernel_size, name="res_identity", *args, **kwargs
    ):
        super(ResIdentity, self).__init__(name=name, **kwargs)
        self.padding = Padding([filter_kernel_size // 2, filter_kernel_size // 2])
        self.conv1 = tf.keras.layers.Conv1D(
            num_of_filters,
            filter_kernel_size,
            padding="valid",
        )
        self.bn1 = tf.keras.layers.BatchNormalization(axis=-1)

        self.conv2 = tf.keras.layers.Conv1D(
            num_of_filters, filter_kernel_size, padding="valid"
        )
        self.bn2 = tf.keras.layers.BatchNormalization(axis=-1)

        self.filter_kernel_size = filter_kernel_size

    def call(self, x, training=False):
        # Skip value.
        x_skip = x

        # Layer 1
        x = self.padding(x)
        x = self.conv1(x)
        x = self.bn1(x, training=training)
        x = tf.nn.relu(x)

        # Layer 2
        x = self.padding(x)
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = tf.nn.relu(x)
        # Add Residue
        x = x + x_skip

        # Final nonlinearity
        x = tf.nn.relu(x)

        return x
