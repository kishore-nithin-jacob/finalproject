from transformers import pipeline


class TextEmotionAgent:

    def __init__(self):
        print("Loading Text Emotion model...")
        self.classifier = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base"
        )

    def analyze(self, text):

        if not text:
            return "neutral", 0.0

        danger_keywords = [
            "help", "scared", "afraid",
            "kill", "die", "hurt",
            "follow", "following",
            "chasing", "attack"
        ]

        for word in danger_keywords:
            if word in text.lower():
                return "danger", 0.95

        result = self.classifier(text)[0]
        return result["label"], result["score"]

