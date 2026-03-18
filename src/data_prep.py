"""
data_prep.py — Download and prepare the FER-2013 dataset.

FER-2013 contains 35,887 grayscale 48x48 facial images across 7 emotions:
    0: Angry  1: Disgust  2: Fear  3: Happy
    4: Sad    5: Surprise  6: Neutral

Dataset source: https://www.kaggle.com/datasets/msambare/fer2013
Place the downloaded fer2013.csv in data/raw/ before running this script.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Constants ──────────────────────────────────────────────────────────────────
IMG_SIZE     = 48
NUM_CLASSES  = 7
BATCH_SIZE   = 64
SEED         = 42

EMOTION_LABELS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

DATA_DIR      = Path("data")
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# ── Load FER-2013 CSV ──────────────────────────────────────────────────────────

def load_fer2013(csv_path: str = "data/raw/fer2013.csv"):
    """
    Load FER-2013 CSV and return X (images) and y (labels).
    Each pixel row is a space-separated string of 2304 values (48x48).
    """
    print(f"[Data] Loading {csv_path}…")
    df = pd.read_csv(csv_path)

    X, y = [], []
    for _, row in df.iterrows():
        pixels = np.array(row["pixels"].split(), dtype=np.float32)
        img    = pixels.reshape(IMG_SIZE, IMG_SIZE, 1) / 255.0
        X.append(img)
        y.append(int(row["emotion"]))

    X = np.array(X)
    y = np.array(y)
    print(f"[Data] Loaded {len(X):,} images — shape: {X.shape}")
    return X, y


# ── Split ──────────────────────────────────────────────────────────────────────

def split_data(X, y):
    """Split into train (70%), validation (15%), test (15%)."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )
    print(f"[Data] Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Data Augmentation ─────────────────────────────────────────────────────────

def get_augmented_generator(X_train, y_train):
    """
    Apply data augmentation to training set:
    - Horizontal flip (faces are horizontally symmetric)
    - Rotation ±10 degrees
    - Width/height shift ±10%
    - Zoom ±10%
    """
    datagen = ImageDataGenerator(
        horizontal_flip=True,
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        fill_mode="nearest",
    )
    y_cat = tf.keras.utils.to_categorical(y_train, NUM_CLASSES)
    return datagen.flow(X_train, y_cat, batch_size=BATCH_SIZE, seed=SEED)


def get_val_generator(X_val, y_val):
    """No augmentation for validation — only rescaling (already done)."""
    datagen = ImageDataGenerator()
    y_cat   = tf.keras.utils.to_categorical(y_val, NUM_CLASSES)
    return datagen.flow(X_val, y_cat, batch_size=BATCH_SIZE, shuffle=False)


# ── Save / Load numpy arrays ───────────────────────────────────────────────────

def save_splits(X_train, X_val, X_test, y_train, y_val, y_test):
    np.save(PROCESSED_DIR / "X_train.npy", X_train)
    np.save(PROCESSED_DIR / "X_val.npy",   X_val)
    np.save(PROCESSED_DIR / "X_test.npy",  X_test)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "y_val.npy",   y_val)
    np.save(PROCESSED_DIR / "y_test.npy",  y_test)
    print(f"[Data] Splits saved to {PROCESSED_DIR}/")


def load_splits():
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    X_val   = np.load(PROCESSED_DIR / "X_val.npy")
    X_test  = np.load(PROCESSED_DIR / "X_test.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    y_val   = np.load(PROCESSED_DIR / "y_val.npy")
    y_test  = np.load(PROCESSED_DIR / "y_test.npy")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── Visualise class distribution ──────────────────────────────────────────────

def plot_class_distribution(y_train, y_val, y_test, save_path="screenshots/00_class_distribution.png"):
    os.makedirs("screenshots", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("FER-2013 Class Distribution", fontsize=14, fontweight="bold")
    colors = ["#E63946", "#457B9D", "#F4A261", "#2A9D8F", "#264653", "#E9C46A", "#A8DADC"]

    for ax, y, title in zip(axes, [y_train, y_val, y_test], ["Train", "Validation", "Test"]):
        labels  = [EMOTION_LABELS[i] for i in range(NUM_CLASSES)]
        counts  = [np.sum(y == i) for i in range(NUM_CLASSES)]
        bars    = ax.bar(labels, counts, color=colors, edgecolor="white", linewidth=1.2)
        ax.set_title(f"{title} Set ({len(y):,} samples)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=30)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar, count in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                    str(count), ha="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Data] Saved {save_path}")


# ── Sample grid ───────────────────────────────────────────────────────────────

def plot_sample_images(X, y, save_path="screenshots/01_sample_images.png", n=5):
    """Plot n sample images per emotion class."""
    os.makedirs("screenshots", exist_ok=True)
    fig, axes = plt.subplots(NUM_CLASSES, n, figsize=(n * 2, NUM_CLASSES * 2))
    fig.suptitle("Sample Images per Emotion Class", fontsize=14, fontweight="bold")

    for cls in range(NUM_CLASSES):
        indices = np.where(y == cls)[0][:n]
        for j, idx in enumerate(indices):
            axes[cls][j].imshow(X[idx].squeeze(), cmap="gray")
            axes[cls][j].axis("off")
            if j == 0:
                axes[cls][j].set_ylabel(EMOTION_LABELS[cls], fontsize=10,
                                        fontweight="bold", rotation=0,
                                        labelpad=50, va="center")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[Data] Saved {save_path}")


if __name__ == "__main__":
    csv_path = "data/raw/fer2013.csv"
    if not Path(csv_path).exists():
        print(f"[Data] ERROR: {csv_path} not found.")
        print("[Data] Download fer2013.csv from https://www.kaggle.com/datasets/msambare/fer2013")
        print("[Data] Place it in data/raw/ and re-run.")
    else:
        X, y = load_fer2013(csv_path)
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
        save_splits(X_train, X_val, X_test, y_train, y_val, y_test)
        plot_class_distribution(y_train, y_val, y_test)
        plot_sample_images(X_train, y_train)
        print("[Data] Preparation complete!")
