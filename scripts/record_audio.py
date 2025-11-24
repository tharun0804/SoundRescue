import sounddevice as sd
import numpy as np
import wave
import os


# Audio settings
fs = 16000  # Sample rate
duration = 10  # seconds
file_path = "data/recorded_audio.wav"

print("🎤 Recording for 10 seconds...")
audio = sd.rec(int(fs * duration), samplerate=fs, channels=1, dtype=np.int16)
sd.wait()  # Wait for recording to complete

# Save the recorded file
with wave.open(file_path, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(fs)
    wf.writeframes(audio.tobytes())

print(f"✅ Recording saved as {file_path}")
