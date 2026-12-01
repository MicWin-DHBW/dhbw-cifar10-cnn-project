"""Train and evaluate the specified CIFAR-10 CNN, then save report artifacts."""

from __future__ import annotations

import json
import platform
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


SEED = 42
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
VALIDATION_IMAGES_PER_CLASS = 500
CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
EXPECTED_PARAMETERS = 167_562
ROOT = Path(__file__).resolve().parents[2]


def make_model() -> tf.keras.Model:
    """Build the exact layer sequence and hyperparameters from the assignment."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(32, 32, 3), name="input"),
            tf.keras.layers.Conv2D(
                32, (3, 3), strides=1, padding="valid", activation="relu", name="conv1"
            ),
            tf.keras.layers.MaxPooling2D((2, 2), strides=2, name="pool1"),
            tf.keras.layers.Conv2D(
                64, (3, 3), strides=1, padding="valid", activation="relu", name="conv2"
            ),
            tf.keras.layers.MaxPooling2D((2, 2), strides=2, name="pool2"),
            tf.keras.layers.Flatten(name="flatten"),
            tf.keras.layers.Dense(64, activation="relu", name="dense64"),
            tf.keras.layers.Dense(10, activation="softmax", name="classification"),
        ],
        name="cifar10_cnn",
    )
    if model.count_params() != EXPECTED_PARAMETERS:
        raise RuntimeError(
            f"Expected {EXPECTED_PARAMETERS} trainable parameters, "
            f"got {model.count_params()}."
        )
    return model


def stratified_split(
    labels: np.ndarray, validation_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic, class-balanced training and validation indices."""
    flattened_labels = np.asarray(labels).reshape(-1)
    rng = np.random.default_rng(seed)
    training_indices = []
    validation_indices = []

    for class_index in range(len(CLASS_NAMES)):
        class_indices = np.flatnonzero(flattened_labels == class_index)
        if class_indices.size <= validation_per_class:
            raise ValueError(
                f"Class {class_index} has {class_indices.size} examples; "
                f"more than {validation_per_class} are required."
            )
        shuffled = rng.permutation(class_indices)
        validation_indices.extend(shuffled[:validation_per_class])
        training_indices.extend(shuffled[validation_per_class:])

    return rng.permutation(training_indices), rng.permutation(validation_indices)


def save_class_examples(
    images: np.ndarray, labels: np.ndarray, plots_dir: Path
) -> None:
    labels = np.asarray(labels).reshape(-1)
    figure, axes = plt.subplots(2, 5, figsize=(12, 5))
    for class_index, axis in enumerate(axes.flat):
        examples = np.flatnonzero(labels == class_index)
        if examples.size == 0:
            raise ValueError(f"No training image found for {CLASS_NAMES[class_index]}.")
        axis.imshow(images[examples[0]])
        axis.set_title(CLASS_NAMES[class_index])
        axis.axis("off")
    figure.suptitle("CIFAR-10: ein Trainingsbild je Klasse")
    figure.tight_layout()
    figure.savefig(plots_dir / "cifar10_classes.png", dpi=160)
    plt.close(figure)


def save_training_curves(history: tf.keras.callbacks.History, plots_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history.history["loss"]) + 1)

    axes[0].plot(epochs, history.history["loss"], label="Training")
    axes[0].plot(epochs, history.history["val_loss"], label="Validierung")
    axes[0].set(title="Loss", xlabel="Epoche", ylabel="Sparse Categorical Cross-Entropy")
    axes[0].legend()

    axes[1].plot(epochs, history.history["accuracy"], label="Training")
    axes[1].plot(epochs, history.history["val_accuracy"], label="Validierung")
    axes[1].set(title="Accuracy", xlabel="Epoche", ylabel="Anteil korrekter Vorhersagen")
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(plots_dir / "training_curves.png", dpi=160)
    plt.close(figure)


def save_test_predictions(
    images: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    plots_dir: Path,
) -> None:
    true_labels = np.asarray(labels).reshape(-1)
    predicted_labels = np.argmax(probabilities, axis=1)
    correct = np.flatnonzero(predicted_labels == true_labels)[:4]
    incorrect = np.flatnonzero(predicted_labels != true_labels)[:4]
    columns = max(len(correct), len(incorrect), 1)
    figure, axes = plt.subplots(2, columns, figsize=(3 * columns, 6), squeeze=False)

    for row, indices in enumerate((correct, incorrect)):
        for column in range(columns):
            axis = axes[row, column]
            if column >= len(indices):
                axis.axis("off")
                continue
            index = indices[column]
            axis.imshow(images[index])
            confidence = float(np.max(probabilities[index]))
            axis.set_title(
                f"Wahr: {CLASS_NAMES[true_labels[index]]}\n"
                f"Vorhersage: {CLASS_NAMES[predicted_labels[index]]} "
                f"({confidence:.2f})"
            )
            axis.axis("off")

    axes[0, 0].set_ylabel("Korrekt", fontsize=11)
    axes[1, 0].set_ylabel("Falsch", fontsize=11)
    figure.suptitle("Testbeispiele nach der abschließenden Evaluation")
    figure.tight_layout()
    figure.savefig(plots_dir / "test_predictions.png", dpi=160)
    plt.close(figure)


def report_one_test_image(
    model: tf.keras.Model,
    images: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, object]:
    """Print intermediate tensor shapes and values for a concrete test image."""
    layer_names = (
        "conv1",
        "pool1",
        "conv2",
        "pool2",
        "flatten",
        "dense64",
        "classification",
    )
    trace_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(name).output for name in layer_names],
    )
    sample = images[:1]
    activations = trace_model(sample, training=False)

    print("\nForward-Pass eines Testbildes")
    print(f"Wahre Klasse: {CLASS_NAMES[int(np.asarray(labels).reshape(-1)[0])]}")
    print(f"Normalisierter RGB-Wert am Pixel [0, 0]: {sample[0, 0, 0].tolist()}")
    for name, activation in zip(layer_names, activations):
        values = activation.numpy()
        print(
            f"{name}: Shape {values.shape[1:]}, "
            f"Wertebereich [{values.min():.5f}, {values.max():.5f}]"
        )

    hidden = activations[-2]
    output_layer = model.get_layer("classification")
    logits = tf.linalg.matmul(hidden, output_layer.kernel) + output_layer.bias
    print(f"Logits: {logits.numpy()[0].round(4).tolist()}")
    print(f"Softmax: {probabilities[0].round(4).tolist()}")
    print(f"Vorhersage: {CLASS_NAMES[int(np.argmax(probabilities[0]))]}")

    return {
        "true_class": CLASS_NAMES[int(np.asarray(labels).reshape(-1)[0])],
        "predicted_class": CLASS_NAMES[int(np.argmax(probabilities[0]))],
        "logits": logits.numpy()[0].tolist(),
        "probabilities": probabilities[0].tolist(),
        "intermediate_shapes": {
            name: list(activation.shape[1:])
            for name, activation in zip(layer_names, activations)
        },
    }


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)

    plots_dir = ROOT / "results" / "plots"
    metrics_dir = ROOT / "results" / "metrics"
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    (x_train_raw, y_train), (x_test_raw, y_test) = (
        tf.keras.datasets.cifar10.load_data()
    )
    train_indices, validation_indices = stratified_split(
        y_train, VALIDATION_IMAGES_PER_CLASS, SEED
    )
    x_train = x_train_raw[train_indices].astype(np.float32) / 255.0
    y_train_split = y_train[train_indices].reshape(-1)
    x_validation = x_train_raw[validation_indices].astype(np.float32) / 255.0
    y_validation = y_train[validation_indices].reshape(-1)
    x_test = x_test_raw.astype(np.float32) / 255.0

    save_class_examples(x_train_raw, y_train, plots_dir)

    model = make_model()
    model.summary()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    history = model.fit(
        x_train,
        y_train_split,
        validation_data=(x_validation, y_validation),
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        shuffle=True,
        verbose=2,
    )
    save_training_curves(history, plots_dir)

    test_metrics = model.evaluate(x_test, y_test.reshape(-1), verbose=0, return_dict=True)
    probabilities = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    save_test_predictions(x_test_raw, y_test, probabilities, plots_dir)
    trace = report_one_test_image(model, x_test, y_test, probabilities)

    result = {
        "seed": SEED,
        "framework": "TensorFlow/Keras",
        "versions": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "data": {
            "official_training_images": int(len(y_train)),
            "training_images": int(len(train_indices)),
            "validation_images": int(len(validation_indices)),
            "test_images": int(len(y_test)),
            "validation_images_per_class": VALIDATION_IMAGES_PER_CLASS,
            "normalization": "float32 pixel / 255.0",
        },
        "training": {
            "optimizer": "Adam",
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
            "configured_epochs": EPOCHS,
            "completed_epochs": len(history.history["loss"]),
        },
        "model": {
            "trainable_parameters": int(model.count_params()),
            "input_shape_hwc": [32, 32, 3],
        },
        "test_metrics": {
            key: float(value) for key, value in test_metrics.items()
        },
        "forward_pass_example": trace,
    }
    metrics_path = metrics_dir / "experiment.json"
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nTestmetriken: {test_metrics}")
    print(f"Ergebnisprotokoll gespeichert: {metrics_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
