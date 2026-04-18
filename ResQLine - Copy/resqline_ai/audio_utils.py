import numpy as np
import librosa

def clean_audio(audio):
    """
    Lightweight cleaning for real-time audio
    """

    import numpy as np

    # 🔹 Remove DC offset
    audio = audio - np.mean(audio)

    # 🔹 Normalize
    max_val = np.max(np.abs(audio)) + 1e-6
    audio = audio / max_val

    return audio.astype(np.float32)

# =========================================================
# 🔥 OPTIONAL NOISE REDUCTION
# =========================================================
def reduce_noise(audio, sr=16000):
    try:
        import noisereduce as nr

        # 🔥 Skip silence (prevents crash)
        if np.mean(np.abs(audio)) < 1e-4:
            return audio

        reduced = nr.reduce_noise(y=audio, sr=sr)

        # 🔥 Fix NaN / Inf (CRITICAL)
        reduced = np.nan_to_num(reduced)

        return reduced

    except Exception as e:
        print("⚠️ Noise reduction skipped:", e)
        return audio


# =========================================================
# 🔥 AUDIO PREPROCESSING
# =========================================================
def preprocess_audio(audio, sr=16000):

    audio = audio.astype(np.float32)

    # 🔹 Remove DC offset
    audio = audio - np.mean(audio)

    # 🔹 Normalize
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val

    # 🔹 Pre-emphasis
    audio = librosa.effects.preemphasis(audio)

    # 🔹 Noise reduction
    audio = reduce_noise(audio, sr)

    return audio


# =========================================================
# 🔥 ADVANCED SPEECH FILTER (KEY UPGRADE)
# =========================================================
def speech_filter(audio, sr=16000):

    try:
        energy = np.mean(np.abs(audio))

        zcr = np.mean(librosa.feature.zero_crossing_rate(audio))

        flatness = np.mean(librosa.feature.spectral_flatness(y=audio))

        centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sr))

        rolloff = np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr))

        # -----------------------------
        # 🎯 RULES
        # -----------------------------
        is_loud = energy > 0.008

        is_voice_like = 0.01 < zcr < 0.2

        is_not_noise = flatness < 0.5

        # 🔥 STEP 4: STRONG MUSIC FILTER
        is_not_music = centroid < 3000 and rolloff < 4000

        return is_loud and is_voice_like and is_not_noise and is_not_music

    except:
        return False


# =========================================================
# 🔥 CHUNK BUFFER (SMART + FILTERED)
# =========================================================
class ChunkBuffer:
    def __init__(self, sr=16000, duration=2.0, overlap=0.5):
        self.sr = sr
        self.chunk_size = int(sr * duration)
        self.step_size = int(self.chunk_size * (1 - overlap))

        self.buffer = np.zeros(0, dtype=np.float32)

    def add(self, data):

        # 🔹 Convert to mono
        if len(data.shape) > 1:
            data = np.mean(data, axis=1)

        data = data.astype(np.float32).flatten()
        self.buffer = np.concatenate((self.buffer, data))

        if len(self.buffer) >= self.chunk_size:
            chunk = self.buffer[:self.chunk_size]
            self.buffer = self.buffer[self.step_size:]

            # 🔹 Preprocess
            chunk = preprocess_audio(chunk, self.sr)

            # 🔥 Speech filter (critical)
            if not speech_filter(chunk, self.sr):
                return None

            return chunk

        return None


# =========================================================
# 🔁 RESAMPLING
# =========================================================
def resample_audio(audio, orig_sr, target_sr=16000):

    if orig_sr == target_sr:
        return audio

    try:
        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)
    except Exception as e:
        print("❌ Resample error:", e)
        return audio


# =========================================================
# 🎯 FEATURE EXTRACTION (CNN SAFE)
# =========================================================
def extract_features(audio, sr=16000):

    try:
        audio = audio.astype(np.float32)

        # 🔹 MFCC
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)

        # 🔹 Delta (temporal features)
        delta = librosa.feature.delta(mfcc)

        # 🔹 Stack → (80, time)
        features = np.vstack([mfcc, delta])

        # 🔹 Fix shape (VERY IMPORTANT)
        if features.shape[1] < 130:
            pad_width = 130 - features.shape[1]
            features = np.pad(features, ((0, 0), (0, pad_width)), mode="constant")
        else:
            features = features[:, :130]

        return features  # (80, 130)

    except Exception as e:
        print("❌ Feature extraction error:", e)
        return np.zeros((80, 130))