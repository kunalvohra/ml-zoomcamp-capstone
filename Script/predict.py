import tensorflow as tf
import numpy as np
from PIL import Image
import io

from flask import Flask, request, jsonify

# -------------------------------------------------
# Configuration
# -------------------------------------------------
MODEL_PATH = "best_claim_damage_model.h5"
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ["whole", "damage"]

# -------------------------------------------------
# Load Model (once at startup)
# -------------------------------------------------
model = tf.keras.models.load_model(MODEL_PATH)

app = Flask("vehicle_damage_api")

print("Model loaded successfully.")

# -------------------------------------------------
# Image Preprocessing
# -------------------------------------------------
def preprocess_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMAGE_SIZE)
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# -------------------------------------------------
# Prediction Endpoint
# -------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    image_bytes = file.read()
    image_tensor = preprocess_image(image_bytes)

    predictions = model.predict(image_tensor)

    # ----- Case 1: Sigmoid output -----
    if predictions.shape[-1] == 1:
        damage_probability = float(predictions[0][0])
        predicted_class = "damage" if damage_probability >= 0.5 else "whole"

    # ----- Case 2: Softmax output -----
    else:
        predicted_index = int(np.argmax(predictions))
        damage_probability = float(predictions[0][1])
        predicted_class = CLASS_NAMES[predicted_index]

    result = {
        "predicted_class": predicted_class,
        "damage_probability": round(damage_probability, 4)
    }

    return jsonify(result)

# -------------------------------------------------
# Health Check (Recommended)
# -------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

# -------------------------------------------------
# Run Server
# -------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9696, debug=True)
