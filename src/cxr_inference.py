"""Frozen NIH Platt ensemble and disease-specific DenseNet Grad-CAM."""
import base64
import io
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision.transforms import functional as F

if __package__:
    from .constants import DISEASES
    from .models import SUPPORTED_MODELS, build_model
else:
    from constants import DISEASES
    from models import SUPPORTED_MODELS, build_model

ROOT = Path(__file__).resolve().parents[1]


def image_tensor(image):
    rgb = image.convert("L").resize((224, 224), Image.Resampling.BILINEAR).convert("RGB")
    return F.normalize(F.to_tensor(rgb), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class FrozenEnsemble:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.members = []
        self.lock = threading.RLock()
        for name in SUPPORTED_MODELS:
            path = ROOT / "checkpoints/final" / name / "gamma_0/final_off/final_model.pth"
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if ck["diseases"] != DISEASES or ck["model_name"] != name or ck["use_clahe"]:
                raise ValueError(f"Incompatible checkpoint {path}")
            model = build_model(name, pretrained=False)
            model.load_state_dict(ck["model_state_dict"])
            params = pd.read_csv(ROOT / "reports/calibration" / name / "platt_parameters.csv")
            params = params.set_index("Disease").loc[DISEASES]
            slope, intercept = torch.tensor(params[["Slope", "Intercept"]].values.T,
                                             dtype=torch.float32, device=device)
            self.members.append((model.eval().to(device), slope, intercept))

    @torch.inference_mode()
    def predict(self, batch):
        with self.lock:
            x = batch.to(self.device)
            return torch.stack([(m(x) * a + b).sigmoid() for m, a, b in self.members]).mean(0).cpu()

    @torch.inference_mode(False)
    @torch.enable_grad()
    def explain(self, image, disease=None):
        x = image_tensor(image).unsqueeze(0)
        scores = self.predict(x)[0]
        index = DISEASES.index(disease) if disease is not None else int(scores.argmax())
        return self._overlay(image, x, scores, index)

    @torch.inference_mode(False)
    @torch.enable_grad()
    def explain_positives(self, image, criterion="YoudenJ"):
        """Return every finding strictly above its frozen OOF threshold, in label order."""
        table = pd.read_csv(ROOT / "reports/operating_points/thresholds_oof.csv")
        selected = table[(table.Model == "soft_voting_ensemble") & (table.Criterion == criterion)]
        if len(selected) != len(DISEASES) or set(selected.Disease) != set(DISEASES):
            raise ValueError(f"Missing or duplicate thresholds for {criterion}")
        thresholds = selected.set_index("Disease").loc[DISEASES, "Threshold"]
        if not thresholds.between(0, 1).all():
            raise ValueError("Invalid probability thresholds")
        x = image_tensor(image).unsqueeze(0)
        scores = self.predict(x)[0]
        return [dict(self._overlay(image, x, scores, i), threshold=t, criterion=criterion)
                for i, t in enumerate(thresholds) if float(scores[i]) > t]

    def _overlay(self, image, x, scores, index):
        model = self.members[0][0]
        layer = [m for m in model.features.modules() if isinstance(m, nn.Conv2d)][-1]
        activations = []
        with self.lock:
            hook = layer.register_forward_hook(lambda module, args, output: activations.append(output))
            try:
                score = model(x.to(self.device))[0, index]
                gradient, = torch.autograd.grad(score, activations[0])
                cam = (gradient.mean((2, 3), keepdim=True) * activations[0]).sum(1).relu()
            finally:
                hook.remove()
        cam = cam.detach()[0].cpu().numpy()
        cam /= max(float(cam.max()), 1e-12)
        heat = Image.fromarray(np.uint8(255 * cam)).resize(image.size, Image.Resampling.BILINEAR)
        overlay = Image.composite(Image.new("RGB", image.size, "red"), image.convert("RGB"),
                                  heat.point(lambda p: int(p * 0.6)))
        encoded = io.BytesIO()
        overlay.save(encoded, "PNG")
        return {"disease": DISEASES[index], "probability": float(scores[index]),
                "cam_model": "densenet121", "mime_type": "image/png",
                "overlay_base64": base64.b64encode(encoded.getvalue()).decode("ascii")}
