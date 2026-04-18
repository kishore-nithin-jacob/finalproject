import sounddevice as sd

device = 17

print(sd.query_devices(device))

sd.check_input_settings(
    device=device,
    channels=2,
    samplerate=48000
)