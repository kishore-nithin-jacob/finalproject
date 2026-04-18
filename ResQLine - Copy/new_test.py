import sounddevice as sd
import numpy as np
from scipy.io.wavfile import write

# -------------------------
# Configuration
# -------------------------
duration = 5             # seconds
samplerate = 48000       # Hz
output_file = "voice_priority_mix.wav"

MIC_INDEX = 18           # Microphone WASAPI device
CABLE_INDEX = 17         # VB Cable WASAPI device

MIC_GAIN = 2.0           # Make voice louder
SYSTEM_GAIN = 1.0        # System audio gain

# -------------------------
# Buffers
# -------------------------
mic_buffer = []
cable_buffer = []

# -------------------------
# Callbacks
# -------------------------
def mic_callback(indata, frames, time, status):
    if status:
        print("Mic status:", status)
    mic_buffer.append(indata.copy())

def cable_callback(indata, frames, time, status):
    if status:
        print("Cable status:", status)
    cable_buffer.append(indata.copy())

# -------------------------
# Recording
# -------------------------
print("Recording system audio + mic...")

with sd.InputStream(samplerate=samplerate, device=MIC_INDEX, channels=2, callback=mic_callback):
    with sd.InputStream(samplerate=samplerate, device=CABLE_INDEX, channels=2, callback=cable_callback):
        sd.sleep(int(duration * 1000))  # record for `duration` seconds

# -------------------------
# Combine buffers
# -------------------------
mic_audio = np.concatenate(mic_buffer, axis=0)
cable_audio = np.concatenate(cable_buffer, axis=0)

# Match lengths
min_len = min(len(mic_audio), len(cable_audio))
mic_audio = mic_audio[:min_len]
cable_audio = cable_audio[:min_len]

# -------------------------
# Mix with priority to mic
# -------------------------
mixed = mic_audio * MIC_GAIN + cable_audio * SYSTEM_GAIN

# Normalize to avoid clipping
max_val = np.max(np.abs(mixed))
if max_val > 1.0:
    mixed = mixed / max_val

# -------------------------
# Save WAV file
# -------------------------
write(output_file, samplerate, np.int16(mixed * 32767))
print(f"Saved mixed audio to {output_file}")