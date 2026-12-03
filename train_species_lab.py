import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix

# -------------------- Configuration --------------------
IMG_SIZE = 160
BATCH_SIZE = 32
FAST_LAB_MODE = True  # True = quick test; False = larger final dataset
BASE_EPOCHS = 5
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 3
SEED = 42

tf.keras.utils.set_random_seed(SEED)

# -------------------- Load dataset --------------------
if FAST_LAB_MODE:
    splits = ["train[:40%]", "train[40%:55%]", "train[55%:70%]"]
else:
    splits = ["train[:65%]", "train[65%:82.5%]", "train[82.5%:]"]

(ds_train, ds_val, ds_test), ds_info = tfds.load(
    "tf_flowers",
    split=splits,
    with_info=True,
    as_supervised=True,
)

class_names = ds_info.features["label"].names
num_classes = len(class_names)
print("Species:", class_names)

# -------------------- TODO 1: Class balance --------------------
counts = np.zeros(num_classes, dtype=np.int64)
for _, label in tfds.as_numpy(ds_train):
    counts[int(label)] += 1

print("\nClass counts in training split:")
for name, count in zip(class_names, counts):
    percentage = count / counts.sum() if counts.sum() else 0
    print(f"  {name:12s} {count:5d} ({percentage:.1%})")
print(f"  {'TOTAL':12s} {counts.sum():5d}\n")

# -------------------- Preprocessing and augmentation --------------------
def prep_base(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    return tf.cast(image, tf.float32), label


# TODO 2: Augmentation is applied only to training images.
data_augmentation = tf.keras.Sequential(
    [
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
    ],
    name="augmentation",
)


def prep_train(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = tf.cast(image, tf.float32)
    # TODO 3: Apply augmentation while training.
    image = data_augmentation(image, training=True)
    return image, label


AUTOTUNE = tf.data.AUTOTUNE

train_ds = (
    ds_train.map(prep_train, num_parallel_calls=AUTOTUNE)
    .shuffle(500, seed=SEED)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)
val_ds = (
    ds_val.map(prep_base, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)
test_ds = (
    ds_test.map(prep_base, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

# -------------------- Model 1: Baseline CNN --------------------
def build_baseline_cnn(input_shape, n_classes):
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)

    # TODO 4: Three Conv2D -> BatchNormalization -> MaxPooling blocks.
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(
            filters=filters,
            kernel_size=3,
            padding="same",
            activation="relu",
        )(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="baseline_cnn")


# -------------------- Model 2: MobileNetV2 transfer learning --------------------
def build_mobilenet_model(input_shape, n_classes):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape)
    # MobileNetV2 expects input values scaled to [-1, 1].
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="mobilenet_v2")
    return model, base_model


def most_confused_pair(cm, labels):
    """Return the largest off-diagonal confusion: true class, predicted class, count."""
    off_diagonal = cm.copy()
    np.fill_diagonal(off_diagonal, 0)

    if off_diagonal.size == 0 or off_diagonal.max() == 0:
        return None

    true_idx, predicted_idx = np.unravel_index(
        np.argmax(off_diagonal), off_diagonal.shape
    )
    return (
        labels[true_idx],
        labels[predicted_idx],
        int(off_diagonal[true_idx, predicted_idx]),
    )


def evaluate_on_test(model, dataset, labels):
    y_true, y_pred = [], []

    for images, batch_labels in dataset:
        probabilities = model.predict(images, verbose=0)
        y_true.extend(batch_labels.numpy().tolist())
        y_pred.extend(np.argmax(probabilities, axis=1).tolist())

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    print("\nConfusion matrix (rows = true, columns = predicted):")
    print(cm)
    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(labels))),
            target_names=labels,
            digits=3,
            zero_division=0,
        )
    )

    pair = most_confused_pair(cm, labels)
    if pair:
        true_name, predicted_name, count = pair
        print(
            f"Most confused pair: true '{true_name}' predicted as "
            f"'{predicted_name}' ({count} images)"
        )
    else:
        print("No misclassified examples in this test split.")

    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))
    print(f"Test accuracy: {accuracy:.2%}")
    return accuracy


# -------------------- Train baseline CNN --------------------
print("\n========== Training baseline CNN ==========")
start_time = time.time()

baseline_model = build_baseline_cnn((IMG_SIZE, IMG_SIZE, 3), num_classes)
baseline_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
baseline_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=BASE_EPOCHS,
    verbose=1,
)

baseline_time = time.time() - start_time
print(f"\n--- Baseline CNN ({baseline_time:.1f}s) ---")
baseline_test_acc = evaluate_on_test(baseline_model, test_ds, class_names)

# -------------------- Train MobileNetV2 head, then fine-tune --------------------
print("\n========== Training MobileNetV2 ==========")
start_time = time.time()

mobilenet_model, base_model = build_mobilenet_model(
    (IMG_SIZE, IMG_SIZE, 3), num_classes
)
mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
mobilenet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=HEAD_EPOCHS,
    verbose=1,
)

# TODO 6: Unfreeze the base model, but keep all except its last 25 layers frozen.
base_model.trainable = True
for layer in base_model.layers[:-25]:
    layer.trainable = False

# Keep BatchNormalization layers frozen for stable fine-tuning on a small dataset.
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

mobilenet_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
mobilenet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINETUNE_EPOCHS,
    verbose=1,
)

mobilenet_time = time.time() - start_time
print(f"\n--- MobileNetV2 ({mobilenet_time:.1f}s) ---")
mobilenet_test_acc = evaluate_on_test(mobilenet_model, test_ds, class_names)

# -------------------- Compare and save the best model --------------------
print("\n==================== SUMMARY ====================")
print(f"{'Metric':<22}{'Baseline CNN':>16}{'MobileNetV2 (FT)':>20}")
print(f"{'Training Time (s)':<22}{baseline_time:>16.1f}{mobilenet_time:>20.1f}")
print(
    f"{'Test Accuracy (%)':<22}{baseline_test_acc * 100:>16.2f}"
    f"{mobilenet_test_acc * 100:>20.2f}"
)
print("=================================================")

best_model = (
    mobilenet_model
    if mobilenet_test_acc >= baseline_test_acc
    else baseline_model
)

output_dir = Path(__file__).resolve().parent
model_path = output_dir / "best_plant_species_model.keras"
labels_path = output_dir / "species_labels.json"

best_model.save(model_path)
with open(labels_path, "w", encoding="utf-8") as file:
    json.dump(class_names, file, indent=2)

print(f"\nSaved best model ({best_model.name}) to: {model_path}")
print(f"Saved class labels to: {labels_path}")
