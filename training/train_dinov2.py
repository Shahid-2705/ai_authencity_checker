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

from general_ai.dinov2_model import DINOv2ImageDetector

# ================= CONFIG =================
BATCH_SIZE = 32
EPOCHS = 5
LR = 3e-4
TRAIN_SPLIT = 0.9
MAX_SAMPLES = 60000
# ========================================


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # -------- ImageNet normalization --------
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    # -------- Load dataset --------
    print("Loading Hugging Face dataset...")
    dataset = load_dataset(
        "Hemg/AI-Generated-vs-Real-Images-Datasets",
        split="train"
    ).shuffle(seed=42)

    if MAX_SAMPLES:
        dataset = dataset.select(range(MAX_SAMPLES))

    # -------- Train / Val split --------
    split_idx = int(len(dataset) * TRAIN_SPLIT)
    train_ds = dataset.select(range(split_idx))
    val_ds = dataset.select(range(split_idx, len(dataset)))

    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples  : {len(val_ds)}")

    # -------- Dataset wrapper --------
    class ImageDataset(torch.utils.data.Dataset):
        def __init__(self, hf_ds):
            self.ds = hf_ds

        def __len__(self):
            return len(self.ds)

        def __getitem__(self, idx):
            img = self.ds[idx]["image"].convert("RGB")
            label = self.ds[idx]["label"]  # 0=real, 1=AI
            return transform(img), torch.tensor(label, dtype=torch.float32)

    train_loader = DataLoader(
        ImageDataset(train_ds),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,   # Windows safe
        pin_memory=True
    )

    val_loader = DataLoader(
        ImageDataset(val_ds),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # -------- Class weighting --------
    labels = [sample["label"] for sample in train_ds]
    real_count = labels.count(0)
    ai_count = labels.count(1)

    pos_weight = torch.tensor(real_count / ai_count).to(device)
    print(f"Class balance → Real: {real_count}, AI: {ai_count}")
    print(f"Using pos_weight = {pos_weight.item():.2f}")

    # -------- Model --------
    model = DINOv2ImageDetector().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        model.classifier.parameters(),
        lr=LR
    )

    # -------- Training --------
    print("\nStarting DINOv2 retraining...\n")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0

        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            imgs = imgs.to(device)
            labels = labels.to(device)          # [B]

            logits = model.forward_logits(imgs) # [B]
            loss = criterion(logits, labels)    # ✅ MATCHED SHAPES

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # -------- Validation --------
        model.eval()
        correct, total = 0, 0

        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.to(device)      # [B]

                logits = model.forward_logits(imgs)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.4).float()

                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"| Loss: {avg_loss:.4f} "
            f"| Val Acc: {val_acc:.4f}"
        )

    # -------- Save --------
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), "models/dinov2_model.pth")

    print("\n✅ DINOv2 retraining complete.")
    print("Saved to: models/dinov2_model.pth")


if __name__ == "__main__":
    main()
