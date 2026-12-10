"""환경 변수 기반 설정. 하드코딩 대신 이 모듈만 참조한다."""
import os
from pathlib import Path

DISEASES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
    "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
    "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]  # AI 팀 src/constants.py 와 동일 순서 (확인 완료)

MODEL_VERSION = os.getenv("MODEL_VERSION", "v0.0.1-dummy")
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "dummy")  # dummy | ensemble | frozen
ARTIFACT_DIR = os.getenv("ARTIFACT_DIR", "artifacts")
DEVICE = os.getenv("DEVICE", "auto")  # auto | cpu | cuda
THRESHOLD_CRITERION = os.getenv("THRESHOLD_CRITERION", "YoudenJ")  # YoudenJ | Sensitivity90 | Specificity90
USE_TTA = os.getenv("USE_TTA", "false").lower() == "true"
DETECT_THRESHOLD = float(os.getenv("DETECT_THRESHOLD", "0.5"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg"}
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "0"))  # 0 = torch 기본값
AICORE_DIR = os.getenv("AICORE_DIR", str(Path(__file__).resolve().parents[2]))        # AI 파트 코드/보정/체크포인트 (MODEL_BACKEND=frozen)
HEATMAP_MAX_SIDE = int(os.getenv("HEATMAP_MAX_SIDE", "512"))  # 히트맵 이미지 최대 변 길이(px)
GRADCAM_IMPL = os.getenv("GRADCAM_IMPL", "fast")  # fast | official (AI 모듈 _overlay 그대로)
