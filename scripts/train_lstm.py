import pickle
import json
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Flatten
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Load dataset
with open("data/features.pkl", "rb") as f:
    X, y = pickle.load(f)

# ✅ Reshape X to 3D (batch_size, timesteps, features)
X = np.array(X).reshape(len(X), 128, 128)  # Remove the last dimension
y = to_categorical(y, num_classes=10)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Define LSTM Model (Input: 3D shape)
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(128, 128)),  # ✅ Corrected input shape
    Flatten(),
    Dense(64, activation="relu"),
    Dense(10, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))

# Save model
model.save("models/lstm_model.h5")

# Save training history
history_data = {
    "accuracy": history.history["accuracy"],
    "val_accuracy": history.history["val_accuracy"]
}

with open("models/LSTM_history.json", "w") as f:
    json.dump(history_data, f)

print("✅ LSTM Model Trained and History Saved!")
