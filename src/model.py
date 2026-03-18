"""
model.py — CNN architecture for facial emotion classification.

Architecture:
    4 × ConvBlock (Conv2D → BatchNorm → ReLU → MaxPool → Dropout)
    GlobalAveragePooling
    Dense(256) → Dropout → Dense(7, softmax)

Designed for 48x48 grayscale input, 7-class output.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers


NUM_CLASSES = 7
IMG_SIZE    = 48


def build_cnn(input_shape=(48, 48, 1), num_classes=NUM_CLASSES,
              dropout_rate=0.4, l2_reg=1e-4) -> tf.keras.Model:
    """
    Build and return the CNN model.

    Architecture summary:
        Block 1: 32 filters  — low-level features (edges, textures)
        Block 2: 64 filters  — mid-level features (facial parts)
        Block 3: 128 filters — high-level features (expressions)
        Block 4: 256 filters — abstract representations
        GAP + Dense(256) + Dense(7)

    Args:
        input_shape  : (H, W, C) — default (48, 48, 1) grayscale
        num_classes  : number of emotion classes — default 7
        dropout_rate : dropout probability after each block
        l2_reg       : L2 regularisation weight

    Returns:
        Compiled Keras model
    """
    reg = regularizers.l2(l2_reg)

    inputs = layers.Input(shape=input_shape)

    # ── Block 1 ───────────────────────────────────────────────────
    x = layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=reg)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)          # 0.20

    # ── Block 2 ───────────────────────────────────────────────────
    x = layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(dropout_rate * 0.75)(x)         # 0.30

    # ── Block 3 ───────────────────────────────────────────────────
    x = layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(dropout_rate)(x)                # 0.40

    # ── Block 4 ───────────────────────────────────────────────────
    x = layers.Conv2D(256, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2, 2)(x)
    x = layers.Dropout(dropout_rate)(x)                # 0.40

    # ── Classifier head ───────────────────────────────────────────
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate + 0.1)(x)          # 0.50
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="EmotionCNN")
    return model


def compile_model(model: tf.keras.Model,
                  learning_rate: float = 1e-3) -> tf.keras.Model:
    """Compile with Adam + categorical crossentropy."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_callbacks(model_path: str = "models/best_model.keras",
                  patience: int = 10) -> list:
    """
    Training callbacks:
        ModelCheckpoint  — save best val_accuracy
        EarlyStopping    — stop if val_accuracy stalls
        ReduceLROnPlateau — halve LR if val_loss stalls
    """
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
    ]


if __name__ == "__main__":
    model = build_cnn()
    compile_model(model)
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
