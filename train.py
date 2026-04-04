# --------------------------------------------------------------------- IMPORTS

import os
import uuid

# Prevent tensorflow imports from spitting out junk
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Disable GPU recognition, force CPU use:
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import mnist
from tensorflow.keras.losses import SparseCategoricalCrossentropy

# Limit logging level of tensorflow
tf.get_logger().setLevel("ERROR")

# --------------------------------------------------------------------- OPTIONS

EPOCHS = 8
BATCH_SIZE = 64
MODEL_COUNT = 256
BUFFER_SIZE = 65536
LEARNING_RATE = 0.001

# ----------------------------------------------------------------------- MODEL

model = models.Sequential(name='Classifier')

# Block 0
model.add(layers.Conv2D(16, kernel_size=3))
model.add(layers.BatchNormalization())
model.add(layers.ReLU())
model.add(layers.MaxPooling2D(pool_size=2))

# Block 1
model.add(layers.Conv2D(32, kernel_size=3))
model.add(layers.BatchNormalization())
model.add(layers.ReLU())
model.add(layers.MaxPooling2D(pool_size=2))

# Block 2
model.add(layers.Conv2D(64, kernel_size=3))
model.add(layers.BatchNormalization())
model.add(layers.ReLU())

# Classification
model.add(layers.Flatten())
model.add(layers.Dense(10))

# --------------------------------------------------------------------- DATASET

# Import, normalize and add a channel dimension
(x_train, y_train), (x_test, y_test) = mnist.load_data()
x_train = (x_train.astype("float32") / 255.0)[..., None]
x_test = (x_test.astype("float32") / 255.0)[..., None]

train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_ds = train_ds.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)

test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test))
test_ds = test_ds.batch(BATCH_SIZE)

# -------------------------------------------------------------------- TRAINING

for m in range(MODEL_COUNT):
    print(f"MODEL: {m + 1}")

    best_weights = None
    best_accuracy = 0.0
    loss_fn = SparseCategoricalCrossentropy(from_logits=True)
    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    for epoch in range(EPOCHS):
        print(f"- EPOCH: {epoch + 1}")

        print("--- Training the model...")

        for x, y in train_ds:
            with tf.GradientTape() as tape:
                logits = model(x)
                loss = loss_fn(y, logits)

            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

        print("--- Testing the model...")

        total = 0
        correct = 0
        for x, y in test_ds:
            preds = tf.cast(tf.argmax(model(x), axis=1), tf.uint8)
            correct += tf.reduce_sum(tf.cast(preds == y, tf.int32))
            total += y.shape[0]

        accuracy = correct.numpy() / total
        print(f"----- Accuracy: {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_weights = model.get_weights()

    if best_weights != None:
        model.set_weights(best_weights)
        model.save(f"models/{uuid.uuid4()}.keras")
