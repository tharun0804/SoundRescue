import librosa
import librosa.display
import numpy as np
import pandas as pd
import os
import pickle

# Load UrbanSound8K metadata
metadata = pd.read_csv("data/UrbanSound8K/metadata/UrbanSound8K.csv")

# Paths
AUDIO_PATH = "data/UrbanSound8K/audio/"
OUTPUT_FILE = "data/features.pkl"

X, y = [], []

# Feature extraction
for index, row in metadata.iterrows():
    file_path = os.path.join(AUDIO_PATH, f"fold{row['fold']}", row['slice_file_name'])
    
    try:
        signal, sr = librosa.load(file_path, sr=16000)
        mel_spec = librosa.feature.melspectrogram(y=signal, sr=sr, n_fft=1024)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Ensure shape (128x128)
        fixed_length = 128
        if mel_spec_db.shape[1] < fixed_length:
            pad_width = fixed_length - mel_spec_db.shape[1]
            mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)), mode='constant')
        else:
            mel_spec_db = mel_spec_db[:, :fixed_length]

        X.append(mel_spec_db)
        y.append(row["classID"])

    except Exception as e:
        print(f"Error processing {file_path}: {e}")

# Save dataset
with open(OUTPUT_FILE, "wb") as f:
    pickle.dump((X, y), f)

print(f"✅ Dataset preprocessed & saved to {OUTPUT_FILE}")
