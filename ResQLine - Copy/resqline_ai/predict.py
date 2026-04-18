import os
import torch
import torch.nn as nn
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pth")
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), "data", "processed")


# ----------------------------
# CNN MODEL (must match training)
# ----------------------------
class EmotionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)

        self._to_linear = None
        self._get_conv_output_shape()

        self.fc1 = nn.Linear(self._to_linear, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def _get_conv_output_shape(self):
        # Must match input shape (40,130)
        x = torch.zeros(1, 1, 40, 130)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        self._to_linear = x.numel()

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))

        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)

        return x


# ----------------------------
# Load checkpoint
# ----------------------------
checkpoint = torch.load(MODEL_PATH, weights_only=False)

le = checkpoint["label_encoder"]

model = EmotionModel(num_classes=len(le.classes_))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()


# ----------------------------
# Prediction function
# ----------------------------
def predict_from_features(feature_array):

    # feature_array should be shape (40,130)
    x = torch.tensor(feature_array, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        outputs = model(x)
        temperature = 3.0
        probs = torch.softmax(outputs / temperature, dim=1)
        confidence, predicted = torch.max(probs, 1)

    emotion_label = le.inverse_transform([predicted.item()])[0]

    return emotion_label, confidence.item()
