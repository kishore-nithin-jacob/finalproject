import torch
import numpy as np
import os

from resqline_ai.audio_utils import extract_features


class AudioEmotionAgent:

    def __init__(self):
        print("🎧 Loading Audio Emotion model...")

        from resqline_ai.models.model import EmotionModel

        BASE_DIR = os.path.dirname(os.path.dirname(__file__))
        MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pth")

        checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)

        num_classes = len(checkpoint["label_encoder"].classes_)

        self.model = EmotionModel(num_classes=num_classes)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.labels = list(checkpoint["label_encoder"].classes_)

        print("✅ Model loaded:", self.labels)

    # =========================================================
    # 🔥 REAL-TIME CHUNK ANALYSIS (IMPROVED)
    # =========================================================
    def analyze_chunk(self, audio_array):

        try:
            # 🔹 Extract features
            features = extract_features(audio_array)

            # 🔹 Validate shape
            if features.shape not in [(40, 130), (80, 130)]:
                print("⚠️ Invalid feature shape:", features.shape)
                return "neutral", 0.0

            # 🔹 Convert to tensor
            features = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

            # 🔹 Model inference
            with torch.no_grad():
                output = self.model(features)
                probs = torch.softmax(output, dim=1).cpu().numpy()[0]

            # 🔹 Prediction
            idx = int(np.argmax(probs))
            emotion = self.labels[idx]
            confidence = float(probs[idx])

            # =====================================================
            # 🔥 FIX: WRONG EMOTION CORRECTION (IMPORTANT)
            # =====================================================
            if emotion == "disgust" and confidence > 0.8:
                emotion = "fear"

            # =====================================================
            # 🔥 Confidence filtering
            # =====================================================
            if confidence < 0.5:
                return "neutral", confidence

            return emotion, confidence

        except Exception as e:
            print("❌ Audio Agent Error:", e)
            return "neutral", 0.0

    # =========================================================
    # 📂 FILE MODE
    # =========================================================
    def analyze(self, audio_path):
        import librosa

        try:
            audio, _ = librosa.load(audio_path, sr=16000)
            return self.analyze_chunk(audio)

        except Exception as e:
            print("❌ File analysis error:", e)
            return "neutral", 0.0