"""
train_ann.py — Generates a synthetic labeled dataset and trains the ANN
classifier used by backend.py (saves tic_ann.h5).

Run this ONCE (or whenever you want to retrain with new data). It is
completely separate from backend.py, which just LOADS the saved model
and never retrains on its own.

Usage:
    python train_ann.py
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

rng = np.random.default_rng(42)

# Feature order MUST match classify_with_ann() in backend.py:
# [ear, mar, yaw/90, nose_x, nose_y]
FEATURE_NAMES = ["ear", "mar", "yaw_norm", "nose_x", "nose_y"]
CLASS_NAMES = ["Normal", "Drowsy", "Suspicious"]


def generate_synthetic_dataset(n_per_class=2000):
    """Creates a labeled synthetic dataset matching the feature ranges
    produced by run_feature_extraction() in backend.py:
        ear      ~ 0.10 - 0.45
        mar      ~ 0.15 - 0.90
        yaw_norm ~ -1.0 - 1.0   (yaw / 90)
        nose_x   ~ 0.0 - 1.0
        nose_y   ~ 0.0 - 1.0
    """
    X_list, y_list = [], []
    n = n_per_class

    # Class 0: Normal — steady blink/mouth ranges, centered gaze
    ear = rng.normal(0.30, 0.04, n).clip(0.10, 0.45)
    mar = rng.normal(0.30, 0.06, n).clip(0.15, 0.90)
    yaw = rng.normal(0.0, 0.08, n).clip(-1, 1)
    nx = rng.normal(0.5, 0.05, n).clip(0, 1)
    ny = rng.normal(0.5, 0.05, n).clip(0, 1)
    X_list.append(np.stack([ear, mar, yaw, nx, ny], axis=1))
    y_list.append(np.zeros(n, dtype=int))

    # Class 1: Drowsy — smaller EAR (heavier eyelids), frequent yawns
    ear = rng.normal(0.18, 0.03, n).clip(0.10, 0.45)
    mar = rng.normal(0.45, 0.15, n).clip(0.15, 0.90)
    yaw = rng.normal(0.0, 0.06, n).clip(-1, 1)
    nx = rng.normal(0.5, 0.05, n).clip(0, 1)
    ny = rng.normal(0.55, 0.05, n).clip(0, 1)
    X_list.append(np.stack([ear, mar, yaw, nx, ny], axis=1))
    y_list.append(np.ones(n, dtype=int))

    # Class 2: Suspicious — frequent head jerks / off-center gaze
    ear = rng.normal(0.28, 0.05, n).clip(0.10, 0.45)
    mar = rng.normal(0.30, 0.08, n).clip(0.15, 0.90)
    yaw = rng.normal(0.0, 0.35, n).clip(-1, 1)
    nx = rng.uniform(0.2, 0.8, n)
    ny = rng.uniform(0.2, 0.8, n)
    X_list.append(np.stack([ear, mar, yaw, nx, ny], axis=1))
    y_list.append(np.full(n, 2, dtype=int))

    X = np.concatenate(X_list, axis=0).astype(np.float32)
    y = np.concatenate(y_list, axis=0).astype(np.int32)

    # Shuffle
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def build_model():
    model = keras.Sequential([
        layers.Input(shape=(5,)),
        layers.Dense(16, activation="relu"),
        layers.Dense(8, activation="relu"),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    print("[train_ann] Generating synthetic dataset...")
    X, y = generate_synthetic_dataset()
    split = int(len(X) * 0.85)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    print(f"[train_ann] Train samples: {len(X_train)}  Val samples: {len(X_val)}")

    model = build_model()
    model.summary()

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=32,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"[train_ann] Validation accuracy: {val_acc:.3f}")

    model.save("tic_ann.h5")
    print("[train_ann] Saved trained model to tic_ann.h5")
    print(f"[train_ann] Class order: {CLASS_NAMES}")


if __name__ == "__main__":
    main()