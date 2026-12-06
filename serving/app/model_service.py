"""모델 추상화 계층.

- DummyModel    : 개발/테스트용 가짜 모델
- EnsembleModel : DenseNet121 + EfficientNet-B0, 모델별 Platt 보정 후 soft voting
                  (AI 팀 evaluate_test.py 와 동일한 추론 규칙)

인터페이스: version, thresholds, predict(image), gradcam(image, disease)
"""
import base64
import hashlib
import io
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Protocol, Tuple

import numpy as np
from PIL import Image

from . import config
from .calibration import load_platt, load_thresholds, platt_probs, soft_vote
from .utils import overlay_heatmap, to_base64_png

logger = logging.getLogger("cxr")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODEL_NAMES = ("densenet121", "efficientnet_b0")


class ModelService(Protocol):
    version: str
    thresholds: Dict[str, float]

    def predict(self, image: Image.Image) -> Dict[str, float]: ...
    def gradcam(self, image: Image.Image, disease: str) -> Image.Image: ...
    def predict_and_explain(self, image: Image.Image) -> Tuple[Dict[str, float], str]: ...  # (확률, data URI)


class DummyModel:
    """이미지 해시 기반 결정적 랜덤 확률. 실제 모델 없이 API/대시보드 개발용."""

    version = config.MODEL_VERSION
    thresholds = {d: config.DETECT_THRESHOLD for d in config.DISEASES}

    def predict(self, image: Image.Image) -> Dict[str, float]:
        seed = int(hashlib.md5(image.tobytes()[:4096]).hexdigest(), 16) % (2**32)
        rng = np.random.default_rng(seed)
        probs = rng.beta(0.6, 2.0, size=len(config.DISEASES))
        return {d: round(float(p), 4) for d, p in zip(config.DISEASES, probs)}

    def gradcam(self, image: Image.Image, disease: str) -> Image.Image:
        yy, xx = np.mgrid[0:224, 0:224]
        heat = np.exp(-(((yy - 123) ** 2 + (xx - 134) ** 2) / (2 * 40**2)))
        return overlay_heatmap(image, heat)

    def predict_and_explain(self, image: Image.Image):
        probs = self.predict(image)
        return probs, to_base64_png(self.gradcam(image, max(probs, key=probs.get)))


def _build_net(name: str):
    """torchvision 구조만 생성 (가중치 다운로드 없음). AI 팀 src/models.py 와 동일 구조."""
    import torch.nn as nn
    from torchvision.models import densenet121, efficientnet_b0

    n = len(config.DISEASES)
    if name == "densenet121":
        net = densenet121(weights=None)
        net.classifier = nn.Linear(net.classifier.in_features, n)
    elif name == "efficientnet_b0":
        net = efficientnet_b0(weights=None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, n)
    else:
        raise ValueError(name)
    return net


class EnsembleModel:
    def __init__(self, artifact_dir=None, device=None, criterion=None, use_tta=None):
        import torch

        self.torch = torch
        artifact_dir = artifact_dir or config.ARTIFACT_DIR
        device = device or config.DEVICE
        self.use_tta = config.USE_TTA if use_tta is None else use_tta
        self.version = config.MODEL_VERSION
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.nets, self.platt = {}, {}
        for name in MODEL_NAMES:
            path = os.path.join(artifact_dir, name, "final_model.pth")
            # 신뢰할 수 있는 팀 내부 체크포인트만 로드할 것 (pickle 기반)
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            if ckpt.get("model_name") != name:
                raise ValueError(f"체크포인트 모델명 불일치: {path}")
            if ckpt.get("diseases") != config.DISEASES:
                raise ValueError(f"체크포인트 질환 순서 불일치: {path}")
            net = _build_net(name)
            net.load_state_dict(ckpt["model_state_dict"], strict=True)
            self.nets[name] = net.to(self.device).eval()
            self.platt[name] = load_platt(
                os.path.join(artifact_dir, "calibration", name, "calibration_parameters.json"),
                config.DISEASES,
            )

        if config.TORCH_THREADS > 0:
            torch.set_num_threads(config.TORCH_THREADS)

        self.thresholds = load_thresholds(
            os.path.join(artifact_dir, "thresholds_oof.csv"),
            config.DISEASES,
            model="soft_voting_ensemble",
            criterion=criterion or config.THRESHOLD_CRITERION,
        )
        # 웜업: 첫 요청이 느려지는 것을 방지
        self._run(Image.new("L", (224, 224), 128), cam_for="top1")

    # 학습과 동일: grayscale -> 224x224 -> RGB 3채널 -> ImageNet 정규화 (CLAHE/augmentation 없음)
    def _preprocess(self, image: Image.Image):
        gray = image.convert("L")
        if gray.size != (224, 224):
            gray = gray.resize((224, 224), Image.LANCZOS)
        arr = np.asarray(gray, dtype=np.float32) / 255.0
        x = np.stack([arr, arr, arr], axis=0)
        x = (x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]
        return self.torch.from_numpy(x).unsqueeze(0).to(self.device)

    def _run(self, image: Image.Image, cam_for=None):
        """앙상블 추론 1회. cam_for="top1" 또는 질환명이면 같은 forward의 feature map으로 CAM도 계산.

        DenseNet121은 (마지막 conv -> ReLU -> 평균풀링 -> Linear) 구조라서
        마지막 conv 기준 Grad-CAM = classifier 가중치 x feature map 합 과 동일하다
        (역전파 불필요, 추가 forward 불필요).
        """
        torch = self.torch
        x = self._preprocess(image)
        dn, en = self.nets["densenet121"], self.nets["efficientnet_b0"]
        with torch.inference_mode():
            act = torch.relu(dn.features(x))                       # (1,1024,7,7)
            logits = {
                "densenet121": dn.classifier(act.mean(dim=(2, 3)))[0],
                "efficientnet_b0": en(x)[0],
            }
            by_model = {}
            for n in MODEL_NAMES:
                slopes, intercepts = self.platt[n]
                by_model[n] = platt_probs(logits[n].float().cpu().numpy(), slopes, intercepts)
            if self.use_tta:
                xf = torch.flip(x, dims=[3])
                for n in MODEL_NAMES:
                    slopes, intercepts = self.platt[n]
                    pf = platt_probs(self.nets[n](xf)[0].float().cpu().numpy(), slopes, intercepts)
                    by_model[n] = 0.5 * (by_model[n] + pf)
            probs = soft_vote([by_model[n] for n in MODEL_NAMES])

            cam = None
            if cam_for is not None:
                idx = int(np.argmax(probs)) if cam_for == "top1" else config.DISEASES.index(cam_for)
                w = dn.classifier.weight[idx]                       # (1024,)
                cam_t = torch.relu((w[:, None, None] * act[0]).sum(dim=0))
                cam = cam_t.float().cpu().numpy()
                cam = cam / cam.max() if cam.max() > 0 else cam
        return probs, cam

    def predict(self, image: Image.Image) -> Dict[str, float]:
        probs, _ = self._run(image)
        return {d: round(float(p), 6) for d, p in zip(config.DISEASES, probs)}

    def gradcam(self, image: Image.Image, disease: str) -> Image.Image:
        """임시 Grad-CAM (DenseNet121 마지막 conv). TODO: 담당자 모듈로 교체."""
        _, cam = self._run(image, cam_for=disease)
        return overlay_heatmap(image, cam)

    def predict_and_explain(self, image: Image.Image):
        """확률 + Top-1 질환 Grad-CAM을 forward 1회로 계산 (API가 사용)."""
        probs, cam = self._run(image, cam_for="top1")
        result = {d: round(float(p), 6) for d, p in zip(config.DISEASES, probs)}
        return result, to_base64_png(overlay_heatmap(image, cam))


class FrozenModel:
    """AI 파트 `cxr_inference.FrozenEnsemble` 래퍼 (공식 Grad-CAM 포함).

    AI 레포의 src/(cxr_inference, constants, models)와 checkpoints/, reports/ 를
    AICORE_DIR(기본값: AI 레포 루트)에 같은 구조로 있으면 동작한다.
    """

    def __init__(self, aicore_dir=None, device=None, criterion=None):
        import torch

        self.torch = torch
        root = Path(aicore_dir or config.AICORE_DIR).resolve()
        src = str(root / "src")
        if src not in sys.path:
            sys.path.insert(0, src)
        import cxr_inference

        if Path(cxr_inference.__file__).resolve().parents[1] != root:
            raise RuntimeError(f"cxr_inference 위치가 예상과 다릅니다: {cxr_inference.__file__}")
        if list(cxr_inference.DISEASES) != config.DISEASES:
            raise RuntimeError("AI 모듈과 API의 질환 순서가 다릅니다.")

        device = device or config.DEVICE
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if config.TORCH_THREADS > 0:
            torch.set_num_threads(config.TORCH_THREADS)

        self.cx = cxr_inference
        self.ens = cxr_inference.FrozenEnsemble(device=device)
        dn = self.ens.members[0][0]
        self._cam_channels = [m for m in dn.features.modules() if isinstance(m, torch.nn.Conv2d)][-1].out_channels
        self.version = config.MODEL_VERSION
        self.thresholds = load_thresholds(
            str(root / "reports/operating_points/thresholds_oof.csv"),
            config.DISEASES,
            model="soft_voting_ensemble",
            criterion=criterion or config.THRESHOLD_CRITERION,
        )
        self.predict_and_explain(Image.new("RGB", (224, 224), (128, 128, 128)))  # 웜업

    def _probs(self, scores) -> Dict[str, float]:
        return {d: round(float(p), 6) for d, p in zip(config.DISEASES, scores)}

    def predict(self, image: Image.Image) -> Dict[str, float]:
        x = self.cx.image_tensor(image).unsqueeze(0)
        return self._probs(self.ens.predict(x)[0])

    def gradcam(self, image: Image.Image, disease: str) -> Image.Image:
        item = self.ens.explain(self._view(image), disease)
        return Image.open(io.BytesIO(base64.b64decode(item["overlay_base64"])))

    def _view(self, image: Image.Image) -> Image.Image:
        """히트맵 합성용 축소본 (확률 계산에는 원본 사용). PNG 인코딩/응답 크기 절감."""
        view = image.copy()
        view.thumbnail((config.HEATMAP_MAX_SIDE, config.HEATMAP_MAX_SIDE), Image.BILINEAR)
        return view

    def predict_and_explain(self, image: Image.Image):
        """확률 14개 + Top-1 질환 Grad-CAM."""
        if config.GRADCAM_IMPL == "official":
            return self._predict_and_explain_official(image)
        return self._predict_and_explain_fast(image)

    def _predict_and_explain_official(self, image: Image.Image):
        """AI 모듈의 _overlay 를 그대로 사용 (DenseNet을 기울기 추적 모드로 한 번 더 계산해 느림)."""
        torch = self.torch
        x = self.cx.image_tensor(image).unsqueeze(0)
        scores = self.ens.predict(x)[0]
        index = int(scores.argmax())
        with torch.inference_mode(False), torch.enable_grad():
            item = self.ens._overlay(self._view(image), x, scores, index)
        return self._probs(scores), "data:image/png;base64," + item["overlay_base64"]

    def _predict_and_explain_fast(self, image: Image.Image):
        """_overlay 와 수학적으로 같은 결과를 DenseNet forward 1회로 계산한다.

        _overlay 는 DenseNet 마지막 Conv2d(denseblock4 마지막 레이어, 32채널) 출력에 대한 Grad-CAM이다.
        이 출력은 denseblock4 출력(concat)의 마지막 32채널과 같으므로,
          1) norm5 이전까지는 기울기 추적 없이 계산하고
          2) norm5 -> ReLU -> 풀링 -> classifier 꼬리만 추적 모드로 계산해
          3) 마지막 32채널의 기울기를 얻는다.
        확률(logit -> Platt -> 평균)도 같은 forward에서 얻는다. tests/test_frozen_smoke.py 가 official 과의 일치를 검증한다.
        """
        torch = self.torch
        F = torch.nn.functional
        t0 = time.perf_counter()
        x = self.cx.image_tensor(image).unsqueeze(0).to(self.ens.device)
        (dn, ds, di), (en, es, ei) = self.ens.members[0], self.ens.members[1]
        n = self._cam_channels
        with self.ens.lock:
            with torch.no_grad():
                h = dn.features[:-1](x)               # denseblock4 출력 (norm5 이전)
                le = en(x)[0]
            t1 = time.perf_counter()
            ht = h.detach().requires_grad_(True)
            with torch.enable_grad():
                feat = dn.features[-1](ht)            # norm5
                ld = dn.classifier(F.adaptive_avg_pool2d(torch.relu(feat), 1).flatten(1))[0]
                scores = torch.stack([(ld.detach() * ds + di).sigmoid(), (le * es + ei).sigmoid()]).mean(0).cpu()
                index = int(scores.argmax())
                grad, = torch.autograd.grad(ld[index], ht)
        cam = (grad[:, -n:].mean((2, 3), keepdim=True) * h[:, -n:]).sum(1).relu()
        cam = cam.detach()[0].cpu().numpy()
        cam /= max(float(cam.max()), 1e-12)
        t2 = time.perf_counter()

        view = self._view(image)
        heat = Image.fromarray(np.uint8(255 * cam)).resize(view.size, Image.Resampling.BILINEAR)
        overlay = Image.composite(Image.new("RGB", view.size, "red"), view.convert("RGB"),
                                  heat.point(lambda p: int(p * 0.6)))
        buf = io.BytesIO()
        overlay.save(buf, "PNG", compress_level=1)
        uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        t3 = time.perf_counter()
        logger.info("frozen timing ms: forward=%d cam=%d overlay+png=%d",
                    (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)
        return self._probs(scores), uri

def load_model() -> ModelService:
    if config.MODEL_BACKEND == "dummy":
        return DummyModel()
    if config.MODEL_BACKEND == "ensemble":
        return EnsembleModel()
    if config.MODEL_BACKEND == "frozen":
        return FrozenModel()
    raise ValueError(f"Unknown MODEL_BACKEND={config.MODEL_BACKEND}")
