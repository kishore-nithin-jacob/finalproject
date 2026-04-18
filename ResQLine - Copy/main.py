from resqline_ai.orchestrator import Orchestrator

if __name__ == "__main__":

    audio_file = "data/raw/RAVDESS/Actor_01/03-01-06-01-01-01-01.wav"

    system = Orchestrator()
    result = system.process(audio_file)

    print("\n--- MULTI AGENT RESULT ---")
    for key, value in result.items():
        print(f"{key}: {value}")
