# %% [markdown]
# # Insurance Claims – Vehicle Damage Classification
# 
# ##  Dataset Reference:
# Car Damage Dataset (Kaggle)
# https://www.kaggle.com/datasets/anujms/car-damage-detection
# 
# Classes:
# 
# - 0 - No Damage
# - 1 - Minor Damage
# - 2 - Major Damage

# %%
import os
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# %%
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
NUM_CLASSES = 2

DATA_DIR = "../claims_data"
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# %%
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATA_DIR}/training",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    f"{DATA_DIR}/validation",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# test_ds = tf.keras.preprocessing.image_dataset_from_directory(
#     f"{DATA_DIR}/testing",
#     image_size=IMG_SIZE,
#     batch_size=BATCH_SIZE,
#     shuffle=False
# )

# %%
# Data Augmentation (Fixed)
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
])

# %%
# Model Builder (Reusable)
def build_model(learning_rate, dropout_rate):
    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    model = models.Sequential([
        data_augmentation,
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(dropout_rate),
        layers.Dense(2, activation="softmax")
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# %%
# PHASE 1 — Learning Rate Tuning (Dropout Fixed)
# Why dropout is fixed here

# We fix dropout at 0.5 because:

# It is a safe, conservative regularization value

# Prevents overfitting while testing LR stability

#  Learning Rate Search Loop
learning_rates = [0.01,0.001, 0.0001, 0.00001]
fixed_dropout = 0.5

lr_results = []

for lr in learning_rates:
    print(f"\nTuning Learning Rate: {lr}")

    model = build_model(learning_rate=lr, dropout_rate=fixed_dropout)

    ckpt_path = f"{CHECKPOINT_DIR}/lr_{lr}.h5"

    callbacks = [
        ModelCheckpoint(
            ckpt_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    lr_results.append({
        "lr": lr,
        "best_val_acc": max(history.history["val_accuracy"]),
        "history": history
    })



# %%
# 7. Select Best Learning Rate
best_lr_run = max(lr_results, key=lambda x: x["best_val_acc"])
BEST_LR = best_lr_run["lr"]


print("\nBest Learning Rate Selected:", BEST_LR)



# %%
# 8. Plot LR Comparison (Decision Evidence)
for run in lr_results:
    plt.plot(run["history"].history["val_accuracy"], label=f"LR={run['lr']}")

plt.xlabel("Epochs")
plt.ylabel("Validation Accuracy")
plt.title("Learning Rate Comparison")
plt.legend()
plt.show()



# %%
# PHASE 2 — Dropout Tuning (Learning Rate Fixed)

# Now that convergence is stable, only regularization is tuned.
EPOCHS = 10

# 9. Dropout Search Loop
dropout_rates = [0.3, 0.5, 0.6]
dropout_results = []

for dr in dropout_rates:
    print(f"\nTuning Dropout Rate: {dr}")

    model = build_model(learning_rate=BEST_LR, dropout_rate=dr)

    ckpt_path = f"{CHECKPOINT_DIR}/dropout_{dr}_{EPOCHS:02d}.h5"

    callbacks = [
        ModelCheckpoint(
            ckpt_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        )
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    dropout_results.append({
        "dropout": dr,
        "best_val_acc": max(history.history["val_accuracy"]),
        "history": history
    })



# %%
for run in dropout_results:
    plt.plot(run["history"].history["val_accuracy"], label=f"LR={run['dropout']}")

plt.xlabel("Epochs")
plt.ylabel("Validation Accuracy")
plt.title("Dropout Rate Comparison")
plt.legend()
plt.show()



# %%
# 10. Select Best Dropout
best_dr_run = max(dropout_results, key=lambda x: x["best_val_acc"])
BEST_DROPOUT = best_dr_run["dropout"]

print("\nBest Dropout Selected:", BEST_DROPOUT)


# %%
# 11. Final Model Evaluation (Test Set)
# best_model_path = f"{CHECKPOINT_DIR}/dropout_{BEST_DROPOUT}_10.h5"
# best_model = tf.keras.models.load_model(best_model_path)

# test_loss, test_accuracy = best_model.evaluate(test_ds)
# print("\nFinal Test Accuracy:", test_accuracy)

# =========================================================
# Direct Model Testing
# Binary Classification: whole vs damage
# =========================================================

import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

# -----------------------------
# Configuration
# -----------------------------
MODEL_PATH = f"{CHECKPOINT_DIR}/dropout_{BEST_DROPOUT}_10.h5"  # Path to saved best model
IMAGE_PATH = "../claims_data/validation/01-whole/0001.jpg"          # Path to test image

IMAGE_SIZE = (224, 224)

CLASS_NAMES = ["whole", "damage"]

# -----------------------------
# Load Model
# -----------------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)
print("Best model loaded successfully.")

# -----------------------------
# Load & Display Image
# -----------------------------
if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(f"Image not found at {IMAGE_PATH}")

image = Image.open(IMAGE_PATH).convert("RGB")

plt.figure(figsize=(4, 4))
plt.imshow(image)
plt.axis("off")
plt.title("Input Image")
plt.show()

# -----------------------------
# Preprocess Image
# -----------------------------
image_resized = image.resize(IMAGE_SIZE)
image_array = np.array(image_resized) / 255.0
image_tensor = np.expand_dims(image_array, axis=0)

# -----------------------------
# Run Prediction
# -----------------------------
prediction = model.predict(image_tensor)

# -----------------------------
# Interpret Output
# -----------------------------
# Case 1: Sigmoid output (shape = [1,1])
if prediction.shape[-1] == 1:
    damage_probability = float(prediction[0][0])
    predicted_class = "damage" if damage_probability >= 0.5 else "whole"

# Case 2: Softmax output (shape = [1,2])
else:
    predicted_index = int(np.argmax(prediction))
    damage_probability = float(prediction[0][1])
    predicted_class = CLASS_NAMES[predicted_index]

# -----------------------------
# Display Result
# -----------------------------
print("Prediction Result")
print("-----------------")
print(f"Predicted Class    : {predicted_class}")
print(f"Damage Probability : {damage_probability:.4f}")



