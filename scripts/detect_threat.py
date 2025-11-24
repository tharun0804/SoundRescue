import librosa
import numpy as np
import tensorflow as tf
import json
import os
import smtplib
from email.message import EmailMessage
from telethon import TelegramClient
from dotenv import load_dotenv
import matplotlib.pyplot as plt
from geopy.geocoders import Nominatim

# Load environment variables (Email & Telegram credentials)
load_dotenv()

# Load trained models
models = {
    "LSTM": tf.keras.models.load_model("models/lstm_model.h5"),
    "1D-CNN": tf.keras.models.load_model("models/1dcnn_model.h5"),
    "2D-CNN": tf.keras.models.load_model("models/2dcnn_model.h5")
}

# Define labels (Ensure this matches the dataset!)
labels = ["Car Horn", "Children Playing", "Dog Bark", "Drilling", "Gunshot", "Siren", "Scream", "Air Conditioner", "Jackhammer", "Engine Idling"]

# Load recorded audio
file_path = "data/recorded_audio.wav"
signal, sr = librosa.load(file_path, sr=16000)

# Extract Mel-Spectrogram features
mel_spec = librosa.feature.melspectrogram(y=signal, sr=sr, n_fft=1024)
mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

# Ensure shape (128x128)
fixed_length = 128
if mel_spec_db.shape[1] < fixed_length:
    pad_width = fixed_length - mel_spec_db.shape[1]
    mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant')
else:
    mel_spec_db = mel_spec_db[:, :fixed_length]

# Prepare input for models
X_input = np.expand_dims(mel_spec_db, axis=[0, -1])

predictions = {}
confidence_scores = {}

# Get predictions from all models
for model_name, model in models.items():
    pred_probs = model.predict(X_input)[0]
    print(f"🔍 {model_name} Prediction Shape: {pred_probs.shape}")  # Debugging output

    pred_index = np.argmax(pred_probs)
    
    # ✅ Fix: Check if pred_index is within bounds
    if pred_index < len(labels):
        predictions[model_name] = labels[pred_index]
        confidence_scores[model_name] = pred_probs[pred_index]
    else:
        predictions[model_name] = "Unknown"
        confidence_scores[model_name] = 0.0
        print(f"⚠️ WARNING: {model_name} predicted an index ({pred_index}) out of range!")

# Select highest confidence prediction
final_model = max(confidence_scores, key=confidence_scores.get)
final_prediction = predictions[final_model]

# Check if the detected sound is a threat
threat_detected = final_prediction in ["Gunshot", "Siren", "Scream"]
threat_status = "Threat Detected" if threat_detected else "No Threat Detected"

# Save prediction results
with open("data/predictions.json", "w") as f:
    json.dump({"prediction": final_prediction, "threat_status": threat_status}, f)

# Generate model comparison plot
plt.figure(figsize=(8, 5))
plt.bar(confidence_scores.keys(), confidence_scores.values(), color='blue')
plt.xlabel("Models")
plt.ylabel("Confidence Score")
plt.title("Model Prediction Confidence Comparison")
plt.savefig("static/model_prediction_comparison.png")
plt.close()

print(f"✅ Final Prediction: {final_prediction} ({final_model})")

# If a threat is detected, send alerts
if threat_detected:
    print("🚨 Threat Detected! Sending Alerts...")

    def send_email_alert():
        email = os.getenv("EMAIL_USER")
        password = os.getenv("EMAIL_PASS")
        recipient = os.getenv("ALERT_RECEIVER")

        msg = EmailMessage()
        msg.set_content(f"🚨 Threat detected!\nDetected Sound: {final_prediction} by {final_model}")
        msg["Subject"] = "🚨 Urgent: Threat Detected!"
        msg["From"] = email
        msg["To"] = recipient

        try:
            server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
            server.login(email, password)
            server.send_message(msg)
            server.quit()
            print("📧 Email Alert Sent!")
        except Exception as e:
            print(f"❌ Email Alert Failed: {e}")

    def send_telegram_alert():
        api_id = os.getenv("TELEGRAM_API_ID")
        api_hash = os.getenv("TELEGRAM_API_HASH")
        bot_token = os.getenv("TELEGRAM_BOT_TOKEN")
        chat_id = os.getenv("TELEGRAM_CHAT_ID")

        try:
            client = TelegramClient("bot", api_id, api_hash)
            client.start(bot_token=bot_token)
            client.send_message(chat_id, f"🚨 Threat Detected!\nDetected Sound: {final_prediction} by {final_model}")
            client.send_file(chat_id, "data/recorded_audio.wav")
            print("💬 Telegram Alert Sent!")
        except Exception as e:
            print(f"❌ Telegram Alert Failed: {e}")

    send_email_alert()
    send_telegram_alert()

else:
    print("✅ No Threat Detected.")
