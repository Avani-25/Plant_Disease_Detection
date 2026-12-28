import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package="plant")
class Preprocess(tf.keras.layers.Layer):
    """Takes 0-1 RGB images and converts them to what each pretrained model expects."""
    def __init__(self, mode, **kwargs):
        super().__init__(**kwargs)
        self.mode = mode

    def call(self, x):
        x = x * 255.0
        if self.mode == "caffe":  # ResNet50 and VGG16: BGR, mean-subtracted
            x = tf.reverse(x, axis=[-1]) - tf.constant([103.939, 116.779, 123.68])
        return x  # EfficientNet rescales internally

    def get_config(self):
        return {**super().get_config(), "mode": self.mode}

