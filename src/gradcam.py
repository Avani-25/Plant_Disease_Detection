import numpy as np
import tensorflow as tf
import matplotlib
from PIL import Image

def predict_with_gradcam(model, image_01, class_index=None):
    """image_01: array of shape (224, 224, 3) with values 0-1."""
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    split = model.layers.index(base)
    x = tf.convert_to_tensor(image_01[None], dtype=tf.float32)
    for layer in model.layers[1:split]:          # preprocessing
        x = layer(x)

    with tf.GradientTape() as tape:
        features = base(x, training=False)
        tape.watch(features)
        y = features
        for layer in model.layers[split + 1:-1]:  # pooling, dropout
            y = layer(y, training=False)
        dense = model.layers[-1]
        logits = tf.matmul(y, dense.kernel) + dense.bias
        probs = tf.nn.softmax(logits)
        if class_index is None:
            class_index = int(tf.argmax(probs[0]))
        score = logits[:, class_index]

    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(features * weights[:, None, None, :], axis=-1))[0]
    cam = (cam / (tf.reduce_max(cam) + 1e-8)).numpy()
    return probs[0].numpy(), cam

def overlay(image_01, cam, alpha=0.4):
    cam = Image.fromarray(np.uint8(cam * 255)).resize((image_01.shape[1], image_01.shape[0]))
    heat = matplotlib.colormaps["jet"](np.array(cam) / 255.0)[..., :3]
    return np.clip((1 - alpha) * image_01 + alpha * heat, 0, 1)

    