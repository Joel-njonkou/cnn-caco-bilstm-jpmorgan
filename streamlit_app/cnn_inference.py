"""Inférence CNN cacao — EfficientNet-B0 uniquement (checkpoint sélectionné).

Le modèle déployé est celui sauvegardé dans artifacts/cnn_cacao.pt :
architecture EfficientNet-B0, tête à 3 classes, probabilités calibrées par
température (logits / T avant le softmax, T lu dans le checkpoint).
Le prétraitement reproduit celui de l'entraînement : image redimensionnée
à 256 px (BICUBIC, orientation EXIF corrigée), puis Resize 224, ToTensor,
Normalize(ImageNet).
"""
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = ROOT / "artifacts" / "cnn_cacao.pt"

CLASS_NAMES = ["Black Pod Rot", "Healthy", "Pod Borer"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224
CACHE_SIZE = 256


def load_model():
    """Charge EfficientNet-B0 déployé. Retourne (modèle en évaluation, métadonnées)."""
    obj = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    meta = {
        "temperature": float(obj.get("temperature", 1.0)),
        "sick_threshold": float(obj.get("sick_threshold", 0.4888)),
        "class_names": obj.get("class_names", CLASS_NAMES),
        "mean": obj.get("mean", MEAN),
        "std": obj.get("std", STD),
        "calibrated": "temperature" in obj,
        "path": str(CHECKPOINT),
    }
    model = models.get_model("efficientnet_b0", weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(meta["class_names"]))
    model.load_state_dict(obj["state_dict"])
    model.eval()
    return model, meta


def load_resized(src, size=CACHE_SIZE):
    """Comme à l'entraînement : corrige l'EXIF, en RGB, redimensionne en size x size (BICUBIC)."""
    if isinstance(src, Image.Image):
        img = src
    else:
        if isinstance(src, (bytes, bytearray)):
            src = BytesIO(bytes(src))
        img = Image.open(src)
        try:
            img.draft("RGB", (size * 2, size * 2))
        except Exception:
            pass
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)


def predict_cnn(model, meta, src):
    """Prédit les probabilités calibrées. Retourne (probas numpy, index prédit, image 256px)."""
    img256 = load_resized(src, CACHE_SIZE)
    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(meta["mean"], meta["std"]),
    ])
    x = tf(img256).unsqueeze(0)
    with torch.no_grad():
        logits = model(x).float().numpy()[0]
    temp = float(meta.get("temperature", 1.0)) or 1.0
    z = logits / temp
    z = z - z.max()
    e = np.exp(z)
    probs = e / e.sum()
    return probs, int(probs.argmax()), img256

