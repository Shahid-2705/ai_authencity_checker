import sys
import os
from tqdm import tqdm

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset

from general_ai.clip_model import GeneralAIImageDetector
from pipeline.face_gate import face_present

# ================= CONFIG =================
BATCH_SIZE = 64
EPOCHS = 5
LR = 1e-3
TRAIN_SPLIT = 0.9
MAX_SAMPLES = 60000
CACHE_FILE = "data/general_ai_non_face_cache.pt"
TEMP_IMAGE = "temp_face_check.jpg"
# ========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------- CLIP normalization --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711)
    )
])

# -------- Load HF dataset --------
print("Loading Hugging Face dataset...")
dataset = load_dataset("Hemg/AI-Generated-vs-Real-Images-Datasets")["train"]
dataset = dataset.shuffle(seed=42)

if MAX_SAMPLES:
    dataset = dataset.select(range(MAX_SAMPLES))

# -------- FACE FILTERING (CACHED) --------
os.makedirs("data", exist_ok=True)

if os.path.exists(CACHE_FILE):
    print("Loading cached non-face dataset...")
    filtered_samples = torch.load(CACHE_FILE, weights_only=False)
else:
    print("Filtering out face images (first run only)...")
    filtered_samples = []

    for sample in tqdm(dataset):
        image = sample["image"]
        label = sample["label"]  # 0 = real, 1 = AI

        image_rgb = image.convert("RGB")
        image_rgb.save(TEMP_IMAGE)

        if not face_present(TEMP_IMAGE):
            filtered_samples.append((image_rgb, label))

    if os.path.exists(TEMP_IMAGE):
        os.remove(TEMP_IMAGE)

    torch.save(filtered_samples, CACHE_FILE)
    print("Face-filter cache saved.")

print(f"Remaining non-face samples: {len(filtered_samples)}")

# -------- Train / Validation split --------
split_idx = int(len(filtered_samples) * TRAIN_SPLIT)
train_data = filtered_samples[:split_idx]
val_data = filtered_samples[split_idx:]

print(f"Train samples: {len(train_data)}")
print(f"Val samples  : {len(val_data)}")

# -------- Dataset wrapper --------
class HFImageDataset(torch.utils.data.Dataset):
    def __init__(self, data, transform):
        self.data = data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image, label = self.data[idx]
        image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float32)

train_loader = DataLoader(
    HFImageDataset(train_data, transform),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,      # ✅ WINDOWS SAFE
    pin_memory=False
)

val_loader = DataLoader(
    HFImageDataset(val_data, transform),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,      # ✅ WINDOWS SAFE
    pin_memory=False
)

# -------- Model --------
model = GeneralAIImageDetector(device).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

# -------- TRAINING --------
print("\nStarting training...\n")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for images, labels in tqdm(train_loader):
        images = images.to(device)
        labels = labels.unsqueeze(1).to(device)

        preds = model(images)
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---- Validation ----
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.unsqueeze(1).to(device)

            preds = model(images)
            loss = criterion(preds, labels)
            val_loss += loss.item()

            predicted = (preds > 0.5).float()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    val_loss /= len(val_loader)
    val_acc = correct / total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )

# -------- SAVE MODEL --------
os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/general_ai_model.pth")

print("\n✅ General AI image detector trained successfully.")
print("Saved to: models/general_ai_model.pth")
