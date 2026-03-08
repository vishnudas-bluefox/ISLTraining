#!/usr/bin/env python3
"""
Train a Dense Neural Network on ISL hand landmarks.

Usage:
    1. Download the Kaggle ISL dataset and extract it so that images live under
       dataset/<CLASS>/<image>.jpg   (e.g.  dataset/A/img001.jpg)
    2. Run:
           python train_model.py
       or specify a custom path:
           python train_model.py --dataset path/to/images

    The script extracts MediaPipe landmarks from every image, computes enriched
    features (angles, distances, ratios), trains a Keras Dense NN, and saves:
        isl_model.keras      - trained model
        label_classes.npy    - ordered class labels
"""

import os
import sys
import argparse
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision

from isl_features import extract_features, landmarks_to_numpy, FEATURE_DIM

BASE = os.path.dirname(os.path.abspath(__file__))
HAND_MODEL_PATH = os.path.join(BASE, "hand_landmarker.task")


def parse_args():
    p = argparse.ArgumentParser(description="Train ISL landmark classifier")
    p.add_argument("--dataset", default=os.path.join(BASE, "dataset"),
                   help="Root folder with sub-folders per class (default: ./dataset)")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--val-split", type=float, default=0.15)
    return p.parse_args()


def collect_image_paths(dataset_root):
    """Return list of (image_path, class_label) sorted by class."""
    samples = []
    if not os.path.isdir(dataset_root):
        print(f"ERROR: dataset folder not found: {dataset_root}")
        print("Download the ISL dataset from Kaggle and extract it into a 'dataset/' folder.")
        sys.exit(1)

    classes = sorted(os.listdir(dataset_root))
    classes = [c for c in classes if os.path.isdir(os.path.join(dataset_root, c))]
    if not classes:
        print(f"ERROR: no sub-folders found in {dataset_root}")
        sys.exit(1)

    print(f"Found {len(classes)} classes: {classes}")
    for cls in classes:
        cls_dir = os.path.join(dataset_root, cls)
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                samples.append((os.path.join(cls_dir, fname), cls))
    return samples, classes


def extract_all_features(samples, landmarker):
    """Run MediaPipe + feature extraction on every image. Returns X, y arrays."""
    features, labels = [], []
    skipped = 0
    total = len(samples)

    for i, (img_path, label) in enumerate(samples):
        if (i + 1) % 500 == 0 or i == 0:
            print(f"  Processing {i + 1}/{total} ...", flush=True)

        try:
            mp_img = mp.Image.create_from_file(img_path)
        except Exception:
            skipped += 1
            continue

        result = landmarker.detect(mp_img)
        if not result.hand_landmarks:
            skipped += 1
            continue

        lms_np = landmarks_to_numpy(result.hand_landmarks[0])
        feat = extract_features(lms_np)
        features.append(feat)
        labels.append(label)

    print(f"  Extracted {len(features)} samples, skipped {skipped} (no hand detected)")
    return np.array(features, dtype=np.float32), np.array(labels)


def build_model(num_classes):
    """Dense NN: 96 -> 256 -> 128 -> 64 -> num_classes."""
    import keras
    from keras import layers

    model = keras.Sequential([
        layers.Input(shape=(FEATURE_DIM,)),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    args = parse_args()

    if not os.path.exists(HAND_MODEL_PATH):
        print(f"ERROR: hand_landmarker.task not found at {HAND_MODEL_PATH}")
        sys.exit(1)

    print(f"Dataset     : {args.dataset}")
    print(f"Hand model  : {HAND_MODEL_PATH}")
    print()

    samples, class_names = collect_image_paths(args.dataset)
    print(f"Total images: {len(samples)}")
    print()

    options = _mp_vision.HandLandmarkerOptions(
        base_options=_mp_python.BaseOptions(
            model_asset_path=HAND_MODEL_PATH,
            delegate=_mp_python.BaseOptions.Delegate.CPU,
        ),
        running_mode=_mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
    )

    print("Extracting landmarks and features ...")
    with _mp_vision.HandLandmarker.create_from_options(options) as landmarker:
        X, y_str = extract_all_features(samples, landmarker)

    if len(X) == 0:
        print("ERROR: No landmarks could be extracted. Check your dataset images.")
        sys.exit(1)

    class_to_idx = {c: i for i, c in enumerate(class_names)}
    y = np.array([class_to_idx[s] for s in y_str], dtype=np.int32)

    print(f"\nFeature matrix: {X.shape}  (samples x features)")
    print(f"Classes: {len(class_names)}")

    # Shuffle
    perm = np.random.RandomState(42).permutation(len(X))
    X, y = X[perm], y[perm]

    # Train / val split
    split = int(len(X) * (1.0 - args.val_split))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    print(f"Train: {len(X_train)}   Val: {len(X_val)}")

    print("\nBuilding model ...")
    model = build_model(len(class_names))
    model.summary()

    import keras
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=10, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6
        ),
    ]

    print("\nTraining ...")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nFinal val accuracy: {val_acc:.4f}  val loss: {val_loss:.4f}")

    model_path = os.path.join(BASE, "isl_model.keras")
    classes_path = os.path.join(BASE, "label_classes.npy")

    model.save(model_path)
    np.save(classes_path, np.array(class_names))

    print(f"\nSaved model   : {model_path}")
    print(f"Saved classes : {classes_path}")
    print("Done. You can now run:  python isl_translation.py")


if __name__ == "__main__":
    main()
