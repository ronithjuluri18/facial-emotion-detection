"""
train.py — Train the CNN emotion classifier.

Usage:
    python train.py                        # default settings
    python train.py --epochs 50 --lr 0.001
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

from src.data_prep import (
    load_splits, get_augmented_generator, get_val_generator,
    EMOTION_LABELS, NUM_CLASSES, BATCH_SIZE
)
from src.model import build_cnn, compile_model, get_callbacks

os.makedirs("models",      exist_ok=True)
os.makedirs("screenshots", exist_ok=True)


# ── Args ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",   type=int,   default=50)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--dropout",  type=float, default=0.4)
    p.add_argument("--batch",    type=int,   default=BATCH_SIZE)
    return p.parse_args()


# ── Plot training history ──────────────────────────────────────────────────────

def plot_history(history, save_path="screenshots/02_training_history.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CNN Training History", fontsize=14, fontweight="bold")

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train",      color="#2E86AB", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Validation", color="#E63946", linewidth=2)
    axes[0].set_title("Accuracy", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train",      color="#2E86AB", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Validation", color="#E63946", linewidth=2)
    axes[1].set_title("Loss", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


# ── Confusion matrix ───────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, save_path="screenshots/03_confusion_matrix.png"):
    labels = [EMOTION_LABELS[i] for i in range(NUM_CLASSES)]
    cm     = confusion_matrix(y_true, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                linewidths=0.5, ax=ax, cbar_kws={"label": "% of true class"})
    ax.set_title("Confusion Matrix (% per true class)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


# ── Per-class accuracy bar chart ──────────────────────────────────────────────

def plot_per_class_accuracy(y_true, y_pred, save_path="screenshots/04_per_class_accuracy.png"):
    labels   = [EMOTION_LABELS[i] for i in range(NUM_CLASSES)]
    per_cls  = []
    for cls in range(NUM_CLASSES):
        mask = y_true == cls
        acc  = np.mean(y_pred[mask] == cls) if mask.sum() > 0 else 0
        per_cls.append(acc * 100)

    colors = ["#E63946" if a < 60 else "#F4A261" if a < 75 else "#2A9D8F" for a in per_cls]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, per_cls, color=colors, edgecolor="white", linewidth=1.2)
    ax.axhline(y=np.mean(per_cls), color="black", linestyle="--",
               linewidth=1.5, label=f"Mean: {np.mean(per_cls):.1f}%")
    ax.set_title("Per-Class Accuracy", fontsize=14, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, per_cls):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Check data exists
    if not Path("data/processed/X_train.npy").exists():
        print("[Train] ERROR: Processed data not found.")
        print("[Train] Run: python src/data_prep.py first.")
        return

    # Load splits
    print("[Train] Loading data…")
    X_train, X_val, X_test, y_train, y_val, y_test = load_splits()

    # Generators
    train_gen = get_augmented_generator(X_train, y_train)
    val_gen   = get_val_generator(X_val, y_val)

    # Build model
    print("[Train] Building model…")
    model = build_cnn(dropout_rate=args.dropout)
    compile_model(model, learning_rate=args.lr)
    model.summary()

    # Train
    print(f"\n[Train] Training for up to {args.epochs} epochs…")
    steps_per_epoch  = len(X_train) // args.batch
    validation_steps = len(X_val)   // args.batch

    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        validation_data=val_gen,
        validation_steps=validation_steps,
        callbacks=get_callbacks(),
        verbose=1,
    )

    # Evaluate on test set
    print("\n[Train] Evaluating on test set…")
    y_test_cat = tf.keras.utils.to_categorical(y_test, NUM_CLASSES)
    test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
    print(f"\n  Test Accuracy : {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Test Loss     : {test_loss:.4f}")

    # Predictions
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred       = np.argmax(y_pred_probs, axis=1)

    # Classification report
    labels = [EMOTION_LABELS[i] for i in range(NUM_CLASSES)]
    report = classification_report(y_test, y_pred, target_names=labels)
    print("\nClassification Report:\n")
    print(report)

    # Save report to file
    with open("screenshots/classification_report.txt", "w") as f:
        f.write(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)\n")
        f.write(f"Test Loss:     {test_loss:.4f}\n\n")
        f.write(report)

    # Save charts
    plot_history(history)
    plot_confusion_matrix(y_test, y_pred)
    plot_per_class_accuracy(y_test, y_pred)

    # Save final model
    model.save("models/emotion_cnn_final.keras")
    print("\n[Train] Model saved → models/emotion_cnn_final.keras")
    print("[Train] All screenshots saved to screenshots/")


if __name__ == "__main__":
    main()
