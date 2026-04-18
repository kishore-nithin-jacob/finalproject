class FusionAgent:

    # =========================================================
    # 🔥 SINGLE STREAM (fallback)
    # =========================================================
    def fuse(self, audio_emotion, audio_score, text_emotion, text_score, text=""):

        # Simple fallback (used if dual not used)
        score = (audio_score * 0.7) + (text_score * 0.3)

        if audio_emotion in ["fear", "angry", "sad"]:
            score += 0.1

        return max(0.0, min(score, 1.0))

    # =========================================================
    # 🔥 DUAL STREAM (MAIN LOGIC)
    # =========================================================
    def fuse_dual(self, mic_result, sys_result):

        # -----------------------------
        # 🔥 PRIORITY WEIGHTS
        # -----------------------------
        MIC_WEIGHT = 0.3
        SYS_WEIGHT = 0.7

        # -----------------------------
        # 🔹 SAFE EXTRACTION
        # -----------------------------
        def extract(result):
            if not result:
                return "", "neutral", 0.0, 0.0
            return (
                result.get("text", "").lower(),
                result.get("audio_emotion", "neutral"),
                result.get("audio_score", 0.0),
                result.get("text_score", 0.0),
            )

        mic_text, mic_audio_emotion, mic_audio_score, mic_text_score = extract(mic_result)
        sys_text, sys_audio_emotion, sys_audio_score, sys_text_score = extract(sys_result)

        # -----------------------------
        # 🔥 TEXT SAFETY OVERRIDE
        # -----------------------------
        danger_phrases = [
            "help me", "i am in danger", "save me", "please help",
            "emergency", "call police", "i'm scared",
            "he is hurting me", "someone help"
        ]

        if any(p in sys_text for p in danger_phrases):
            return 0.99  # 🚨 CALLER CRITICAL

        if any(p in mic_text for p in danger_phrases):
            return 0.95  # 🚨 USER CRITICAL

        # -----------------------------
        # 🔥 FIX WRONG EMOTION
        # -----------------------------
        if sys_audio_emotion == "disgust" and sys_audio_score > 0.8:
            sys_audio_emotion = "fear"

        if mic_audio_emotion == "disgust" and mic_audio_score > 0.8:
            mic_audio_emotion = "fear"

        # -----------------------------
        # 🔹 BASE SCORES
        # -----------------------------
        sys_score = (sys_audio_score * 0.6) + (sys_text_score * 0.4)
        mic_score = (mic_audio_score * 0.6) + (mic_text_score * 0.4)

        # -----------------------------
        # 🔥 EMOTION BOOSTING
        # -----------------------------
        negative = ["fear", "angry", "sad"]

        if sys_audio_emotion in negative:
            sys_score += 0.15

        if mic_audio_emotion in negative:
            mic_score += 0.1

        # -----------------------------
        # 🔥 STRONG FEAR SIGNAL
        # -----------------------------
        if sys_audio_emotion == "fear" and sys_audio_score > 0.6:
            sys_score += 0.25

        if mic_audio_emotion == "fear" and mic_audio_score > 0.6:
            mic_score += 0.15

        # -----------------------------
        # 🔥 TEXT DOMINANCE
        # -----------------------------
        if sys_text_score > 0.75:
            sys_score += 0.2

        if mic_text_score > 0.75:
            mic_score += 0.1

        # -----------------------------
        # 🧘 CALM SUPPRESSION
        # -----------------------------
        calm_words = ["okay", "fine", "no problem", "all good", "chill"]

        if any(w in sys_text for w in calm_words):
            sys_score *= 0.6

        if any(w in mic_text for w in calm_words):
            mic_score *= 0.7

        # -----------------------------
        # 🔥 CONFIDENCE PENALTY
        # -----------------------------
        if sys_audio_score < 0.35:
            sys_score *= 0.8

        if mic_audio_score < 0.35:
            mic_score *= 0.85

        # -----------------------------
        # 🔥 FINAL WEIGHTED FUSION
        # -----------------------------
        final_score = (sys_score * SYS_WEIGHT) + (mic_score * MIC_WEIGHT)

        # -----------------------------
        # 🔒 CLAMP
        # -----------------------------
        final_score = max(0.0, min(final_score, 1.0))

        return final_score