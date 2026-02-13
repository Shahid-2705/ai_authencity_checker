import sys, os
from tqdm import tqdm

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from core_models.face_deepfake_model import FaceDeepfakeModel

# ---------------- CONFIG ----------------
DATA_DIR = "data/image"     # expects data/image/real , data/image/fake
BATCH_SIZE = 32
EPOCHS = 10
LR = 3e-4
MODEL_PATH = "models/image_face_model.pth"
# ---------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------- Transforms --------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -------- Dataset --------
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

# -------- Model --------
model = FaceDeepfakeModel().to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR)

# -------- Training --------
print("\nTraining Face Deepfake Model...\n")

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for imgs, labels in tqdm(loader):
        imgs = imgs.to(device)
        labels = (1-labels).float().unsqueeze(1).to(device)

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

print("\n✅ Face Deepfake Model trained successfully.")
print("Saved to:", MODEL_PATH)
