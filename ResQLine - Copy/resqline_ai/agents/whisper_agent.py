import whisper
import numpy as np
import librosa


class WhisperAgent:

    def __init__(self):
        print("🔤 Loading Whisper model...")
        self.model = whisper.load_model("medium")  # best balance

    # =========================================================
    # 🔥 REAL-TIME CHUNK TRANSCRIPTION (PRODUCTION LEVEL)
    # =========================================================
    def transcribe_chunk(self, audio_array, source="mic"):

        try:
            # 🔹 Ensure float32
            audio_array = audio_array.astype(np.float32)

            # =====================================================
            # 🔥 SOURCE-AWARE BOOST (VERY IMPORTANT)
            # =====================================================
            if source == "system":
                audio_array = audio_array * 3.0   # stronger boost
            else:
                audio_array = audio_array * 1.8   # lighter boost

            # 🔹 Clip to prevent distortion
            audio_array = np.clip(audio_array, -1.0, 1.0)

            # =====================================================
            # 🔥 PRE-EMPHASIS (IMPROVES SPEECH CLARITY)
            # =====================================================
            audio_array = librosa.effects.preemphasis(audio_array)

            # =====================================================
            # 🔥 ENERGY CHECK (LESS AGGRESSIVE)
            # =====================================================
            energy = np.mean(np.abs(audio_array))
            if energy < 0.002:
                return ""

            # =====================================================
            # 🔥 WHISPER TRANSCRIPTION
            # =====================================================
            result = self.model.transcribe(
                audio_array,
                language="en",
                fp16=False,
                temperature=0.0,
                no_speech_threshold=0.6,
                logprob_threshold=-1.0
            )

            text = result["text"].strip()

            # =====================================================
            # 🔥 FILTER GARBAGE OUTPUT
            # =====================================================
            if len(text) < 3:
                return ""

            # remove weird repeated tokens
            if text.lower() in ["uh", "um", "hmm"]:
                return ""

            return text

        except Exception as e:
            print("❌ Whisper error:", e)
            return ""

    # =========================================================
    # 📂 FILE MODE
    # =========================================================
    def transcribe(self, audio_path):

        try:
            result = self.model.transcribe(
                audio_path,
                language="en",
                fp16=False,
                temperature=0.0
            )

            return result["text"].strip()

        except Exception as e:
            print("❌ Whisper file error:", e)
            return ""