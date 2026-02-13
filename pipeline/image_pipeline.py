import sys, os
sys.path.insert(0, os.path.abspath(".."))

import torch
from torchvision import transforms

from utils.image_utils import load_rgb_image
from utils.explainability import explain_risk
from pipeline.face_gate import face_present
from core_models.face_deepfake_model import FaceDeepfakeModel
from core_models.dinov2_auth_model import DINOv2AuthModel
from core_models.efficientnet_auth_model import EfficientNetAuthModel

IMAGE_PATH = "test.jpg"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load models
face_model = FaceDeepfakeModel().to(device)
face_model.load_state_dict(torch.load("models/image_face_model.pth"))
face_model.eval()

dino = DINOv2AuthModel().to(device)
dino.load_state_dict(torch.load("models/dinov2_auth_model.pth"))
dino.eval()

eff = EfficientNetAuthModel().to(device)
eff.load_state_dict(torch.load("models/efficientnet_auth_model.pth"))
eff.eval()

image = load_rgb_image(IMAGE_PATH)
tensor = transform(image).unsqueeze(0).to(device)

with torch.no_grad():
    dino_prob = dino(tensor).item()
    eff_prob = eff(tensor).item()

    face_prob = 0.0
    if face_present(IMAGE_PATH):
        real_prob = face_model(tensor).item()
        face_prob = 1.0 - real_prob

final_risk = max(face_prob, dino_prob, eff_prob)

print("\n=== IMAGE AUTHENTICITY RESULT ===")
print("face_detected        :", face_present(IMAGE_PATH))
print("face_fake_prob       :", round(face_prob, 4))
print("dino_auth_prob       :", round(dino_prob, 4))
print("efficientnet_prob    :", round(eff_prob, 4))
print("final_risk_score     :", round(final_risk, 4))
print("verdict              :", explain_risk(final_risk))
