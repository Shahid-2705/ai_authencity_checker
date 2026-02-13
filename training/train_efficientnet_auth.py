import sys, os
from tqdm import tqdm

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset

from core_models.efficientnet_auth_model import EfficientNetAuthModel

# ---------------- CONFIG ----------------
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-3
TRAIN_SPLIT = 0.9
MAX_SAMPLES = 60000
MODEL_PATH = "models/efficientnet_auth_model.pth"
# ---------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------- Transform --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------- Dataset --------
print("Loading Hugging Face dataset...")
dataset = load_dataset("Hemg/AI-Generated-vs-Real-Images-Datasets")["train"]
dataset = dataset.shuffle(seed=42)

if MAX_SAMPLES:
    dataset = dataset.select(range(MAX_SAMPLES))

samples = []
for s in dataset:
    img = s["image"].convert("RGB")
    label = float(s["label"])   # 1 = AI, 0 = Real
    samples.append((img, label))

split = int(len(samples) * TRAIN_SPLIT)
train_data = samples[:split]
val_data = samples[split:]

# -------- Dataset Wrapper --------
class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img, label = self.data[idx]
        img = transform(img)
        return img, torch.tensor(label, dtype=torch.float32)

train_loader = DataLoader(
    ImageDataset(train_data),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=4,
    pin_memory=True
)

val_loader = DataLoader(
    ImageDataset(val_data),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

# -------- Model --------
model = EfficientNetAuthModel().to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.model.classifier.parameters(), lr=LR)

# -------- Training --------
print("\nStarting EfficientNetV2 training...\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for imgs, labels in tqdm(train_loader):
        imgs = imgs.to(device)
        labels = labels.unsqueeze(1).to(device)

        preds = model(imgs)
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {total_loss:.4f}")

# -------- Save --------
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), MODEL_PATH)

print("\n✅ EfficientNetV2 authenticity model trained successfully.")
print("Saved to:", MODEL_PATH)
