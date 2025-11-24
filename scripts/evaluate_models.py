import json
import pickle
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score

# Ensure static directory exists
import os
if not os.path.exists("static"):
    os.makedirs("static")

# Load dataset
with open("data/features.pkl", "rb") as f:
    X, y = pickle.load(f)

X = np.array(X).reshape(len(X), 128, 128, 1)  # Ensure correct shape for CNN models
y = np.array(y)

# Load models
models = {
    "LSTM": tf.keras.models.load_model("models/lstm_model.h5"),
    "1D-CNN": tf.keras.models.load_model("models/1dcnn_model.h5"),
    "2D-CNN": tf.keras.models.load_model("models/2dcnn_model.h5")
}

history_data = {}
accuracy_scores = {}

for model_name, model in models.items():
    y_pred = np.argmax(model.predict(X), axis=1)
    accuracy = accuracy_score(y, y_pred)
    accuracy_scores[model_name] = accuracy

    # Generate confusion matrix
    cm = confusion_matrix(y, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.savefig(f"static/confusion_matrix_{model_name}.png")
    plt.close()

    # Load training history
    history_file = f"models/{model_name}_history.json"
    if os.path.exists(history_file):
        with open(history_file, "r") as f:
            history = json.load(f)
            history_data[model_name] = history

            # Plot Training vs Validation Accuracy
            plt.figure(figsize=(8, 5))
            plt.plot(history["accuracy"], label="Testing Accuracy", marker="o")
            plt.plot(history["val_accuracy"], label="Validation Accuracy", marker="s")
            plt.xlabel("Epochs")
            plt.ylabel("Accuracy")
            plt.title(f"Validation vs Testing Accuracy - {model_name}")
            plt.legend()
            plt.savefig(f"static/validation_vs_testing_{model_name}.png")
            plt.close()

# Plot Model Performance Comparison
plt.figure(figsize=(8, 5))
for model_name, history in history_data.items():
    plt.plot(history["val_accuracy"], label=f"{model_name} Validation Accuracy", marker="s")

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.title("Model Comparison: Validation Accuracy")
plt.legend()
plt.savefig("static/model_comparison.png")
plt.show()

print("✅ Confusion Matrices, Validation vs Testing Accuracy, and Model Comparison Plots Saved!")
