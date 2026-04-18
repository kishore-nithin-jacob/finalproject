import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = "data/processed"
MODEL_PATH = "resqline_ai/models/model.pth"

# ----------------------------
# Load Data
# ----------------------------
X = np.load(os.path.join(DATA_DIR, "features.npy"))
y = np.load(os.path.join(DATA_DIR, "labels.npy"))

X = np.array(X)

print("Feature shape:", X.shape)

# ----------------------------
# Encode Labels
# ----------------------------
le = LabelEncoder()
y = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

X_test = torch.tensor(X_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.long)

# ----------------------------
# Class Weights (important)
# ----------------------------
class_counts = np.bincount(y)
weights = 1.0 / torch.tensor(class_counts, dtype=torch.float32)
criterion = nn.CrossEntropyLoss(weight=weights)

# ----------------------------
# CNN Model
# ----------------------------
class EmotionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3)

        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.3)

        self._to_linear = None
        self._get_conv_output_shape()

        self.fc1 = nn.Linear(self._to_linear, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def _get_conv_output_shape(self):
        x = torch.zeros(1, 1, X.shape[1], X.shape[2])
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        self._to_linear = x.numel()

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))

        x = x.view(x.size(0), -1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)

        return x


model = EmotionModel(num_classes=len(le.classes_))
optimizer = optim.Adam(model.parameters(), lr=0.001)

# ----------------------------
# DataLoader (mini-batch)
# ----------------------------
train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# ----------------------------
# Training Loop
# ----------------------------
for epoch in range(50):
    total_loss = 0

    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Accuracy check
    with torch.no_grad():
        outputs = model(X_test)
        _, predicted = torch.max(outputs, 1)
        acc = (predicted == y_test).float().mean()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}, Test Acc: {acc:.3f}")

# ----------------------------
# Save Model
# ----------------------------
torch.save({
    "model_state_dict": model.state_dict(),
    "label_encoder": le
}, MODEL_PATH)

print("Model trained and saved.")
