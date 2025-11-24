import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
import os

# Ensure the "static" folder exists
if not os.path.exists("static"):
    os.makedirs("static")

# Load recorded audio
file_path = "data/recorded_audio.wav"
signal, sr = librosa.load(file_path, sr=16000)

# ✅ Generate Mel-Spectrogram
mel_spec = librosa.feature.melspectrogram(y=signal, sr=sr, n_fft=1024)
mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

plt.figure(figsize=(8, 6))
librosa.display.specshow(mel_spec_db, sr=sr, x_axis="time", y_axis="mel", cmap="coolwarm")
plt.colorbar(format="%+2.0f dB")
plt.title("Mel-Spectrogram")
plt.savefig("static/mel_spectrogram.png")
plt.close()

# ✅ Generate Frequency vs Time Spectrogram
plt.figure(figsize=(8, 6))
plt.specgram(signal, Fs=sr, NFFT=1024, cmap="coolwarm", noverlap=512)
plt.xlabel("Time")
plt.ylabel("Hz")
plt.colorbar(label="dB")
plt.title("Spectrogram (Frequency vs Time)")
plt.savefig("static/frequency_vs_time.png")
plt.close()

print("✅ Mel-Spectrogram saved as static/mel_spectrogram.png")
print("✅ Frequency vs Time Spectrogram saved as static/frequency_vs_time.png")
