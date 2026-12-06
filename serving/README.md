# CXR-CAD Serving

흉부 X-ray 이미지를 업로드하면 14개 질환의 확률, 탐지 질환, Grad-CAM 히트맵을 반환하는 추론 API와 웹 대시보드입니다.
AI 파트의 모델(DenseNet121 + EfficientNet-B0 앙상블, Platt 보정)을 이 레포의 `src/`, `checkpoints/`, `reports/`에서 그대로 읽어 사용합니다.

![대시보드 화면 1](docs/dashboard_top.png)
![대시보드 화면 2](docs/dashboard_result.png)

> 샘플 이미지 출처: Kaggle "NIH Chest X-ray 14 (224x224 resized)" (khanfashee)의 이미지 1장. 원본은 NIH ChestX-ray14 (NIH Clinical Center). https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized

## 구성

```
serving/
├── app/          FastAPI 추론 API (모델 로딩, 보정, Grad-CAM)
├── dashboard/    Streamlit 대시보드
├── tests/        pytest (API, 보정, Grad-CAM 일치 테스트)
├── docs/         README용 캡처
├── Dockerfile, Dockerfile.dashboard, docker-compose.yml
└── .env.example  환경 변수 예시
```

## 실행 방법

Docker Desktop이 켜져 있어야 합니다. 첫 빌드는 PyTorch를 받느라 몇 분 걸립니다.

```bash
cd serving
docker compose up --build
```

- API 문서(Swagger): http://localhost:8000/docs
- 대시보드: http://localhost:8501

모델 가중치는 이미지에 포함되므로 별도 다운로드가 필요 없습니다. 종료는 `Ctrl+C` 후 `docker compose down`입니다.

## API

| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/health` | 서버 상태, 모델 로드 여부, 모델 버전 |
| POST | `/predict` | 이미지 1장 업로드 후 예측 결과 반환 |

`POST /predict`는 `multipart/form-data`의 `file` 필드로 PNG 또는 JPEG(최대 10MB)를 받습니다.
잘못된 이미지 데이터에는 400, PNG/JPEG 이외의 Content-Type에는 415,
최대 업로드 용량(10MB)을 초과한 경우에는 413을 반환합니다.

```bash
curl -X POST -F "file=@sample.png;type=image/png" http://localhost:8000/predict
```

응답 필드:

| 필드 | 설명 |
|---|---|
| `predictions` | 14개 질환별 확률 (0~1) |
| `detected_diseases` | 질환별 임계값(기본 YoudenJ)을 넘은 질환 목록 |
| `top1_disease`, `top1_probability` | 확률이 가장 높은 질환과 그 확률 |
| `gradcam_heatmap` | Top-1 질환의 Grad-CAM 합성 이미지 (`data:image/png;base64,...`) |
| `inference_time_ms` | 서버 내부 추론 시간 |

## 추론 시간

| 항목 | 내용 |
|---|---|
| 환경 | Docker Desktop(WSL2), CPU 추론, 앙상블 + Grad-CAM 포함 |
| 입력 | 1024×1024 PNG, `/predict` 요청 전체 소요 시간(업로드 포함) |
| 결과 | 25회 평균 약 190ms (172~251ms) |
| 비고 | 담당자 Grad-CAM 구현을 그대로 쓰면 657~950ms였고, DenseNet 중복 계산을 제거해 단축 |

빠른 구현은 담당자 구현과 수학적으로 같은 결과를 내며, 이는 `tests/test_frozen_smoke.py`가 확인합니다(확률 오차 1e-4 이내, 히트맵 픽셀 차이 3 이하).
담당자 구현 그대로 쓰려면 `GRADCAM_IMPL=official`로 실행합니다(느림).

## 설정

`.env.example`을 참고하세요. 주요 환경 변수는 다음과 같습니다.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `MODEL_BACKEND` | `frozen` (compose) | `frozen` 실제 모델, `dummy` 가짜 모델(개발용) |
| `THRESHOLD_CRITERION` | `YoudenJ` | 탐지 임계값 기준 (`YoudenJ`, `Sensitivity90`, `Specificity90`) |
| `GRADCAM_IMPL` | `fast` | `fast` 또는 `official` |
| `HEATMAP_MAX_SIDE` | `512` | 히트맵 이미지 최대 변 길이(px) |
| `DEVICE` | `auto` | `auto`, `cpu`, `cuda` |

## 테스트

모델 가중치가 있는 이 레포에서 실행합니다.

```bash
cd serving
pip install -r requirements.txt -r requirements-model.txt -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest tests -v
```

## 한계점

- 연구용 데모이며 의료기기가 아닙니다. 실제 진단에 사용할 수 없습니다.
- 대시보드의 히트맵은 확률이 가장 높은 질환(Top-1) 기준입니다. 질환별 임계값으로 판정한 "탐지 질환"과 다를 수 있습니다.
- 입력은 정면(PA/AP) 흉부 X-ray를 전제로 하며, 이미지는 224×224로 줄여 모델에 입력합니다.
- CPU 추론 기준 측정이며, GPU 환경 속도는 측정하지 않았습니다.
- 요청은 이미지 1장씩 처리하며, 업로드 용량은 10MB로 제한됩니다.
