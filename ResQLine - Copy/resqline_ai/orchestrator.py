from resqline_ai.agents.audio_agent import AudioEmotionAgent
from resqline_ai.agents.whisper_agent import WhisperAgent
from resqline_ai.agents.fusion_agent import FusionAgent
from resqline_ai.agents.alert_agent import AlertAgent
from resqline_ai.agents.sos_agent import SOSAgent

from collections import deque


class Orchestrator:

    def __init__(self):

        print("🚀 Initializing ResQLine...")

        self.audio_agent = AudioEmotionAgent()
        self.whisper_agent = WhisperAgent()
        self.fusion_agent = FusionAgent()
        self.alert_agent = AlertAgent()
        self.sos_agent = SOSAgent()

        # 🔥 Emotion smoothing memory
        self.mic_memory = deque(maxlen=5)
        self.sys_memory = deque(maxlen=5)

        # 🔥 Risk memory (for escalation)
        self.risk_memory = deque(maxlen=3)

        # 🔥 Prevent SOS spam
        self.last_sos = None

    # =========================================================
    # 🔥 EMOTION SMOOTHING
    # =========================================================
    def smooth(self, emotion, source):

        memory = self.mic_memory if source == "mic" else self.sys_memory
        memory.append(emotion)

        return max(set(memory), key=memory.count)

    # =========================================================
    # 🔥 SIMPLE TEXT ANALYSIS (REPLACES TRANSFORMERS)
    # =========================================================
    def simple_text_analysis(self, text):

        text = text.lower()

        danger_words = ["help", "danger", "emergency", "save", "police"]
        calm_words = ["okay", "fine", "no problem", "all good", "chill"]

        if any(w in text for w in danger_words):
            return "fear", 0.9

        if any(w in text for w in calm_words):
            return "calm", 0.2

        return "neutral", 0.3

    # =========================================================
    # 🔥 SINGLE STREAM PROCESSING
    # =========================================================
    def process_chunk(self, audio_chunk, source="system"):

        try:
            # -----------------------------
            # 1️⃣ AUDIO EMOTION
            # -----------------------------
            audio_emotion, audio_score = self.audio_agent.analyze_chunk(audio_chunk)
            audio_emotion = self.smooth(audio_emotion, source)

            # -----------------------------
            # 2️⃣ WHISPER (TRANSCRIPTION)
            # -----------------------------
            if source == "system":
                text = self.whisper_agent.transcribe_chunk(audio_chunk)
            else:
                text = self.whisper_agent.transcribe_chunk(audio_chunk) if audio_score > 0.3 else ""

            # -----------------------------
            # 3️⃣ TEXT ANALYSIS (LIGHTWEIGHT)
            # -----------------------------
            text_emotion, text_score = self.simple_text_analysis(text or "")

            # -----------------------------
            # 4️⃣ FUSION
            # -----------------------------
            fusion_score = self.fusion_agent.fuse(
                audio_emotion,
                audio_score,
                text_emotion,
                text_score,
                text
            )

            # =====================================================
            # 🔥 STRICT DECISION LOGIC
            # =====================================================
            if fusion_score > 0.9:
                risk = "CRITICAL RISK"
            elif fusion_score > 0.7:
                risk = "HIGH RISK"
            else:
                risk = "LOW RISK"

            # =====================================================
            # 🔥 EXTRA SAFETY (FALSE ALERT PREVENTION)
            # =====================================================
            danger_words = ["help", "danger", "emergency", "save", "police"]

            if risk == "CRITICAL RISK":
                if not text or not any(word in text.lower() for word in danger_words):
                    risk = "HIGH RISK"

            # -----------------------------
            # 🔥 ESCALATION MEMORY
            # -----------------------------
            self.risk_memory.append(risk)

            if self.risk_memory.count("HIGH RISK") >= 2:
                risk = "CRITICAL RISK"

            # -----------------------------
            # 🚨 ALERT
            # -----------------------------
            if risk in ["HIGH RISK", "CRITICAL RISK"]:
                self.alert_agent.trigger(risk)

            # -----------------------------
            # 🚨 SOS (STRICT CONTROL)
            # -----------------------------
            if (
                risk == "CRITICAL RISK"
                and self.last_sos != "CRITICAL RISK"
                and text
                and any(word in text.lower() for word in danger_words)
            ):
                message = f"""
🚨 EMERGENCY ALERT 🚨

CRITICAL RISK DETECTED

Source: {source.upper()}

Text:
{text}

Emotion:
{audio_emotion}

- ResQLine AI
"""
                self.sos_agent.send_sos(message)
                self.last_sos = "CRITICAL RISK"

            # -----------------------------
            # RETURN
            # -----------------------------
            return {
                "mode": "live",
                "source": source,
                "audio_emotion": audio_emotion,
                "audio_score": audio_score,
                "text": text,
                "text_emotion": text_emotion,
                "text_score": text_score,
                "fusion_score": fusion_score,
                "risk": risk
            }

        except Exception as e:
            print("❌ Orchestrator Error:", e)

            return {
                "mode": "live",
                "source": source,
                "audio_emotion": "neutral",
                "audio_score": 0.0,
                "text": "",
                "text_emotion": "neutral",
                "text_score": 0.0,
                "fusion_score": 0.0,
                "risk": "LOW RISK"
            }