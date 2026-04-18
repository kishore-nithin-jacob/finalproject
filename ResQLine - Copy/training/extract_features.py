import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
METADATA_FILE = "data/metadata.csv"
OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(METADATA_FILE)

features = []
labels = []

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, sr=22050)

        # ------------------------
        # DATA AUGMENTATION
        # ------------------------

        # Add background noise
        noise = np.random.normal(0, 0.003, audio.shape[0])
        audio = audio + noise

        # Random pitch shift
        if np.random.rand() > 0.5:
            audio = librosa.effects.pitch_shift(
                audio, sr=sr,
                n_steps=np.random.randint(-2, 3)
            )

        # Random time stretch
        if np.random.rand() > 0.5:
            audio = librosa.effects.time_stretch(
                audio,
                rate=np.random.uniform(0.9, 1.1)
            )

        # ------------------------
        # MFCC Extraction
        # ------------------------
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=40
        )

        # Pad / truncate to 130
        if mfcc.shape[1] < 130:
            pad_width = 130 - mfcc.shape[1]
            mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)))
        else:
            mfcc = mfcc[:, :130]

        return mfcc

    except:
        return None




for _, row in tqdm(df.iterrows(), total=len(df)):
    feat = extract_features(row["file_path"])
    if feat is not None:
        features.append(feat)
        labels.append(row["emotion"])

features = np.array(features)
labels = np.array(labels)

np.save(os.path.join(OUTPUT_DIR, "features.npy"), features)
np.save(os.path.join(OUTPUT_DIR, "labels.npy"), labels)

print("Feature extraction complete.")
