import os
import pandas as pd

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
OUTPUT_FILE = os.path.join(BASE_DIR, "data", "metadata.csv")

data = []

# ------------------ TESS ------------------
tess_path = os.path.join(DATA_DIR, "TESS")

for root, _, files in os.walk(tess_path):
    for file in files:
        if file.endswith(".wav"):
            emotion = file.split("_")[-1].replace(".wav", "")
            file_path = os.path.join(root, file)
            data.append([file_path, emotion])

# ------------------ CREMA-D ------------------
crema_path = os.path.join(DATA_DIR, "CREMA-D")

emotion_map_crema = {
    "ANG": "angry",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad"
}

for root, _, files in os.walk(crema_path):
    for file in files:
        if file.endswith(".wav"):
            parts = file.split("_")
            emotion_code = parts[2]
            emotion = emotion_map_crema.get(emotion_code)
            if emotion:
                file_path = os.path.join(root, file)
                data.append([file_path, emotion])

# ------------------ RAVDESS ------------------
ravdess_path = os.path.join(DATA_DIR, "RAVDESS")

emotion_map_ravdess = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprise"
}

for root, _, files in os.walk(ravdess_path):
    for file in files:
        if file.endswith(".wav"):
            parts = file.split("-")
            emotion_code = parts[2]
            emotion = emotion_map_ravdess.get(emotion_code)
            if emotion:
                file_path = os.path.join(root, file)
                data.append([file_path, emotion])

df = pd.DataFrame(data, columns=["file_path", "emotion"])
df.to_csv(OUTPUT_FILE, index=False)

print("Metadata created successfully.")
