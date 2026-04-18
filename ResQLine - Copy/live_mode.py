import sounddevice as sd
import numpy as np
import queue

from resqline_ai.orchestrator import Orchestrator
from resqline_ai.audio_utils import ChunkBuffer, resample_audio, clean_audio


# -----------------------------
# CONFIG
# -----------------------------
SAMPLE_RATE = 48000
MODEL_SAMPLE_RATE = 16000

MIC_INDEX = 24
SYS_INDEX = 17

MIC_VAD = 0.002


# -----------------------------
# INIT
# -----------------------------
mic_q = queue.Queue()
sys_q = queue.Queue()

system = Orchestrator()

mic_buffer = ChunkBuffer(sr=SAMPLE_RATE, duration=1.5, overlap=0.5)
sys_buffer = ChunkBuffer(sr=SAMPLE_RATE, duration=1.5, overlap=0.5)


# -----------------------------
# CALLBACKS
# -----------------------------
def mic_callback(indata, frames, time_info, status):
    if status:
        print("⚠️ MIC:", status)
    mic_q.put(indata.copy())


def sys_callback(indata, frames, time_info, status):
    if status:
        print("⚠️ SYS:", status)
    sys_q.put(indata.copy())


# -----------------------------
# MAIN LOOP
# -----------------------------
def process_audio_stream():

    print("\n🔥 ResQLine LIVE STARTED")
    print("🎤 YOU + 💻 CALLER\n")

    while True:

        if not mic_q.empty() or not sys_q.empty():

            mic_data = mic_q.get() if not mic_q.empty() else None
            sys_data = sys_q.get() if not sys_q.empty() else None

            mic_chunk = mic_buffer.add(mic_data) if mic_data is not None else None
            sys_chunk = sys_buffer.add(sys_data) if sys_data is not None else None

            # 🔥 Stereo → Mono safety
            if mic_chunk is not None and len(mic_chunk.shape) > 1:
                mic_chunk = np.mean(mic_chunk, axis=1)

            if sys_chunk is not None and len(sys_chunk.shape) > 1:
                sys_chunk = np.mean(sys_chunk, axis=1)

            if mic_chunk is None and sys_chunk is None:
                continue

            print("\n🎯 Processing...")

            mic_result = None
            sys_result = None

            # 🎤 MIC
            if mic_chunk is not None:
                if np.mean(np.abs(mic_chunk)) > MIC_VAD:

                    mic_16k = resample_audio(mic_chunk, SAMPLE_RATE, MODEL_SAMPLE_RATE)
                    mic_16k = clean_audio(mic_16k)

                    mic_result = system.process_chunk(mic_16k, source="mic")

            # 💻 SYSTEM
            if sys_chunk is not None:

                sys_16k = resample_audio(sys_chunk, SAMPLE_RATE, MODEL_SAMPLE_RATE)
                sys_16k = clean_audio(sys_16k)

                sys_result = system.process_chunk(sys_16k, source="system")

            # 🔥 FINAL FUSION
            final_score = system.fusion_agent.fuse_dual(mic_result, sys_result)

            if final_score > 0.9:
                final_risk = "CRITICAL RISK"
            elif final_score > 0.7:
                final_risk = "HIGH RISK"
            else:
                final_risk = "LOW RISK"

            # OUTPUT
            if mic_result:
                print("\n🎤 YOU:")
                print("📝", mic_result.get("text", ""))
                print("🎧", mic_result.get("audio_emotion", ""))
                print("📊", round(mic_result.get("audio_score", 0), 3))

            if sys_result:
                print("\n💻 CALLER:")
                print("📝", sys_result.get("text", ""))
                print("🎧", sys_result.get("audio_emotion", ""))
                print("📊", round(sys_result.get("audio_score", 0), 3))

            print("\n🧠 FINAL:")
            print("📊 Score:", round(final_score, 3))
            print("🚨 Risk:", final_risk)

            # ALERT
            if final_risk in ["HIGH RISK", "CRITICAL RISK"]:
                system.alert_agent.trigger(final_risk)

            # SOS
            danger_words = ["help", "danger", "emergency", "save", "police"]

            combined_text = (
                (mic_result.get("text", "") if mic_result else "") +
                " " +
                (sys_result.get("text", "") if sys_result else "")
            ).lower()

            if (
                final_risk == "CRITICAL RISK"
                and system.last_sos != "CRITICAL RISK"
                and any(word in combined_text for word in danger_words)
            ):
                system.sos_agent.send_sos(f"""
🚨 EMERGENCY ALERT 🚨

CRITICAL RISK DETECTED

Text:
{combined_text}
""")
                system.last_sos = "CRITICAL RISK"


# -----------------------------
# START STREAM (FINAL FIX)
# -----------------------------
def start_stream():
    try:
        print("🔌 Opening MIC stream...")

        # 🔥 MIC fallback
        try:
            mic_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=2,
                callback=mic_callback,
                device=MIC_INDEX,
                dtype='float32',
                latency='low'
            )
            print("✅ MIC stereo")

        except:
            print("⚠️ MIC stereo failed → mono")

            mic_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                callback=mic_callback,
                device=MIC_INDEX,
                dtype='float32',
                latency='low'
            )

        print("🔌 Opening SYSTEM stream...")

        # 🔥 SYSTEM fallback
        try:
            sys_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=2,
                callback=sys_callback,
                device=SYS_INDEX,
                dtype='float32',
                latency='low'
            )
            print("✅ SYSTEM stereo")

        except:
            print("⚠️ SYSTEM stereo failed → mono")

            sys_stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                callback=sys_callback,
                device=SYS_INDEX,
                dtype='float32',
                latency='low'
            )

        with mic_stream, sys_stream:
            process_audio_stream()

    except Exception as e:
        print("❌ Stream Error:", e)


# -----------------------------
# ENTRY
# -----------------------------
if __name__ == "__main__":
    print("🚀 Starting ResQLine...")
    start_stream()