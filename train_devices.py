import csv
import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


root = Path(__file__).resolve().parent
data_dir = root / "dataset"
class_names = ["keyboard", "mouse"]
image_size = (96, 96)
batch_size = 16
epochs = 15


def load_photos(split, shuffle=False):
    photos = keras.utils.image_dataset_from_directory(
        data_dir / split,
        class_names=class_names,
        image_size=image_size,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=42,
    )
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return photos.with_options(options)


def main():
    keras.utils.set_random_seed(42)
    train_ds = load_photos("train", shuffle=True)
    val_ds = load_photos("val")

    model = keras.Sequential([
        keras.Input(shape=(*image_size, 3)),
        layers.Rescaling(1 / 255),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.06),
        layers.RandomZoom(0.15),
        # Три свёрточных блока выделяют признаки изображения.
        layers.Conv2D(24, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(48, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(len(class_names), activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=4, restore_best_weights=True
            )
        ],
        verbose=2,
    )

    model.save(root / "model.keras")
    (root / "classes.json").write_text(json.dumps(class_names) + "\n", encoding="utf-8")

    with (root / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        keys = ["loss", "val_loss", "accuracy", "val_accuracy"]
        writer.writerow(["epoch", *keys])
        for i in range(len(history.epoch)):
            writer.writerow([i + 1, *(history.history[key][i] for key in keys)])

    best_epoch = 1 + min(range(len(history.epoch)), key=history.history["val_loss"].__getitem__)
    print(f"Лучшая эпоха по val_loss: {best_epoch}")
    splits = [("test", "Тестовая выборка")]
    if (data_dir / "field").is_dir():
        splits.append(("field", "Собственная серия"))
    for split, label in splits:
        photos = load_photos(split)
        metrics = model.evaluate(photos, return_dict=True, verbose=0)
        print(f"{label} ({split}): accuracy = {metrics['accuracy']:.1%}, loss = {metrics['loss']:.4f}")


if __name__ == "__main__":
    main()
