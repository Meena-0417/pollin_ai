"""
train_model.py — Pollin-AI Custom Model Trainer
================================================
Trains a binary/ternary pollination classifier using MobileNetV2 transfer learning.

Dataset expected at: ai_research/dataset/
    ├── pollinated/        ← images of pollinated flowers/fruits
    ├── not_pollinated/    ← images of unpollinated flowers
    └── uncertain/         ← ambiguous images (optional)

Output: backend/pollin_model.h5
"""

import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ── Config ──────────────────────────────────────────────────────────────────
DATASET_DIR  = os.path.join(os.path.dirname(__file__), 'dataset')
OUTPUT_MODEL = os.path.join(os.path.dirname(__file__), '..', 'backend', 'pollin_model.h5')
IMG_SIZE     = (224, 224)
BATCH_SIZE   = 32
EPOCHS       = 20
LEARNING_RATE = 0.0001

# ── Data Augmentation ────────────────────────────────────────────────────────
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_gen = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

num_classes = len(train_gen.class_indices)
print(f"Classes found: {train_gen.class_indices}")

# ── Build Model (Transfer Learning) ─────────────────────────────────────────
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze base layers initially

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ── Callbacks ────────────────────────────────────────────────────────────────
callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, verbose=1),
    tf.keras.callbacks.ModelCheckpoint(OUTPUT_MODEL, save_best_only=True, verbose=1)
]

# ── Train Phase 1: Frozen base ────────────────────────────────────────────────
print("\n── Phase 1: Training head layers ──")
model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS, callbacks=callbacks)

# ── Train Phase 2: Fine-tune top layers of base model ────────────────────────
print("\n── Phase 2: Fine-tuning top MobileNetV2 layers ──")
base_model.trainable = True
# Only unfreeze the last 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE / 10),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(train_gen, validation_data=val_gen, epochs=10, callbacks=callbacks)

print(f"\n✅ Model saved to: {os.path.abspath(OUTPUT_MODEL)}")
print(f"Class labels: {train_gen.class_indices}")
