import pickle
import json
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

# Load dataset
with open("data/features.pkl", "rb") as f:
    X, y = pickle.load(f)

# ✅ Reshape X to 4D (batch_size, height, width, channels)
X = np.array(X).reshape(len(X), 128, 128, 1)  # ✅ Add channel dimension for 2D-CNN
y = to_categorical(y, num_classes=10)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Define 2D-CNN Model
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(128, 128, 1)),  # ✅ Fixed input shape
    MaxPooling2D(pool_size=(2, 2)),
    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(pool_size=(2, 2)),
    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(10, activation="softmax")
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=20, validation_data=(X_test, y_test))

# Save model
model.save("models/2dcnn_model.h5")

# Save training history
history_data = {
    "accuracy": history.history["accuracy"],
    "val_accuracy": history.history["val_accuracy"]
}

with open("models/2D-CNN_history.json", "w") as f:
    json.dump(history_data, f)

print("✅ 2D-CNN Model Trained and History Saved!")
