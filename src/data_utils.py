from pathlib import Path
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
IMG_SIZE = 224
BATCH_SIZE = 32
SEED = 42

augmenter = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=SEED),
    tf.keras.layers.RandomRotation(0.1, seed=SEED),
    tf.keras.layers.RandomZoom(0.15, seed=SEED),
    tf.keras.layers.RandomBrightness(0.15, value_range=(0, 1), seed=SEED),
], name="augmentation")

def load_image(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return img / 255.0, label

def make_dataset(split, training=False):
    df = pd.read_csv(ROOT / "data" / f"{split}.csv")
    paths = [str(ROOT / p) for p in df["filepath"]]
    ds = tf.data.Dataset.from_tensor_slices((paths, df["label_id"].values))
    if training:
        ds = ds.shuffle(len(df), seed=SEED)
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE)
    if training:
        ds = ds.map(lambda x, y: (augmenter(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

