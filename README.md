# 흉부 X-ray 다중 질환 판독 보조 시스템 (CXR-CAD)

NIH ChestX-ray14의 정면 흉부 X-ray 한 장에서 14개 질환의 확률을 각각 예측하는 다중 라벨 분류 프로젝트입니다. ImageNet으로 사전 학습한 DenseNet-121과 EfficientNet-B0의 예측 확률을 보정한 뒤 평균하여 최종 점수를 계산합니다.

> 교육·연구용 프로토타입입니다. 실제 임상 진단, 환자 분류 또는 치료 결정에 사용할 수 없습니다.

| 확인할 내용 | 결과 또는 문서 |
|---|---|
| 학습 실험과 NIH 공식 Test 성능 | [실험 리포트](docs/experiment_report.md) · [테스트 성능표](reports/test_evaluation/test_summary.csv) |
| Grad-CAM, 오류 사례 및 API 연동 | [영상 관찰 기록과 API 호출 예제](docs/validation_analysis.md) · [28건의 재추론 비교표](reports/validation/error_case_replay.csv) |
| 성별·연령·촬영 방향별 성능 | [하위집단 요약](reports/validation/subgroups.csv) · [질환별 표본 수와 AUROC](reports/validation/subgroup_diseases.csv) |
| 외부 검증 | [CheXpert 평가 코드](src/evaluate_chexpert.py) · [평가 기준과 Domain Shift 분석 계획](docs/validation_analysis.md). 실제 외부 성능은 코호트 확보 후 측정합니다. |
| 추론 API 및 대시보드 실행 | [Serving 실행 가이드](serving/README.md) |

## 데이터와 모델

NIH ChestX-ray14는 환자 30,805명의 정면 영상 112,120장과 영상 단위 질환 라벨을 제공합니다. 이 프로젝트는 224 × 224 PNG, NIH 메타데이터 CSV, 공식 Train/Val 및 Test 목록을 사용합니다. 공식 Test는 고정하고, Train/Val 내부에서 환자 ID 기준 5-Fold GroupKFold로 검증합니다. 원본 영상은 별도로 준비합니다. [데이터 배치와 라벨 정의](docs/data_description.md)

- **입력과 학습** — 회색조 영상을 RGB 3채널 텐서로 변환하고 ImageNet 통계로 정규화합니다. 각 모델은 로짓 14개를 출력합니다. 직접 구현한 Focal Loss에서 `gamma=0`을 선택해 질환별 가중치를 적용한 BCEWithLogits로 학습했습니다. CLAHE는 교차검증으로 비교했으며 최종 학습에는 CLAHE와 데이터 증강을 끈 설정을 사용했습니다.
- **확률 보정과 앙상블** — 각 영상을 해당 환자로 학습하지 않은 폴드 모델로 예측해 얻은 OOF 로짓에 질환별 Platt Scaling을 적합했습니다. 두 모델의 보정 확률을 산술평균하는 Soft Voting을 사용하며 최종 추론에서는 좌우 반전 TTA를 끕니다.
- **판정 임계값** — OOF 예측에서 질환별·용도별 임계값을 선택한 뒤 공식 Test에 적용했습니다. 아래의 90% 조건은 OOF에서 임계값을 선택한 기준입니다.

## NIH 공식 Test 결과

공식 Test 25,596장에서 질환별 지표를 계산한 뒤 14개 질환에 같은 가중치를 주어 평균했습니다.

| 모델과 보정 방법 | AUROC | AUPRC (평균 정밀도) | 질환별 평균 ECE |
|---|---:|---:|---:|
| DenseNet-121 + Platt | 0.8044 | 0.2699 | 0.0120 |
| EfficientNet-B0 + Platt | 0.7878 | 0.2448 | 0.0119 |
| **Soft Voting 앙상블 + Platt** | **0.8083** | **0.2744** | **0.0120** |

| 앙상블의 OOF 임계값 선택 기준 | Test 민감도 | 특이도 | 양성예측도 | 음성예측도 | F1 |
|---|---:|---:|---:|---:|---:|
| Youden’s J 최대 | 0.8316 | 0.6206 | 0.1442 | 0.9757 | 0.2340 |
| 민감도 ≥ 0.90 | 0.9442 | 0.3856 | 0.1084 | 0.9857 | 0.1863 |
| 특이도 ≥ 0.90 | 0.6309 | 0.8141 | 0.1944 | 0.9617 | 0.2774 |

질환별 유병률과 판정 성능에는 차이가 있습니다. 위 수치는 NIH 라벨 기준 연구 벤치마크입니다. [질환별 판정 결과](reports/operating_points/test_operating_points.csv)

### 용도별 운영점 선택

스크리닝에서는 놓치는 양성을 줄이기 위해 OOF 민감도 90% 이상을 만족하는 가장 높은 임계값을 선택합니다. 공식 Test에서 민감도는 0.9442, 특이도는 0.3856이므로 양성을 폭넓게 포착하는 대신 후속 판독 건수가 늘어납니다. 확진 보조에서는 위양성으로 인한 불필요한 추가 검사를 줄이기 위해 OOF 특이도 90% 이상을 만족하는 가장 낮은 임계값을 선택합니다. Test에서 특이도는 0.8141, 민감도는 0.6309이므로 음성 판정만으로 질환을 배제하기 어렵습니다. 양쪽 오류를 동일하게 고려할 때는 Youden’s J를 비교 기준으로 사용합니다. 모든 수치는 질환별 지표의 평균이며 90% 조건은 OOF에서 정했습니다.

### 예측 확률 보정 확인

`python src/plot_reliability.py`로 공식 Test 14개 질환의 보정 전·Temperature·Platt 곡선을 생성합니다. 가로축은 구간별 평균 예측 확률, 세로축은 실제 양성 비율입니다. 대각선 위쪽은 과소 예측, 아래쪽은 과대 예측을 뜻합니다. 구간별 표본 수가 적으면 점의 변동이 커질 수 있습니다. [Reliability Diagram](reports/validation/reliability.png) · [15개 등간격 구간별 표본 수와 좌표](reports/validation/reliability_bins.csv)

## 실행 환경

아래 명령은 저장소 루트에서 실행합니다. 원 실험은 Python 3.12와 CUDA 12.4용 PyTorch를 사용했으며 패키지 버전은 `requirements.txt`에 고정되어 있습니다.

```bash
uv venv .venv --python 3.12
uv pip install -r requirements.txt
```

분석 명령을 실행할 때 Linux에서는 `source .venv/bin/activate`, Windows PowerShell에서는 `.\.venv\Scripts\Activate.ps1`로 환경을 활성화합니다. 전체 학습을 재현하려면 NIH 영상과 메타데이터·목록 파일을 `data/`에 배치하고 저장소의 분할 목록을 사용합니다. 데이터 검사부터 최종 평가까지의 명령은 [재현 가이드](docs/reproduction_guide.md)에 있습니다.

## 팀원용 실행 순서와 결과 확인

**기존 결과를 검토할 때**는 첫 화면의 성능표와 분석 리포트부터 열면 됩니다. **담당 분석을 다시 실행할 때**는 위 환경을 활성화하고 아래 표에서 보유한 입력에 맞는 단계부터 시작합니다. `data/`는 Git 추적 대상에서 제외되므로 새로 복제한 환경에는 결합 CSV와 사례 영상이 별도로 필요합니다.

| 순서 | 필요한 입력과 실행 명령 | 실행 후 확인할 결과 |
|---|---|---|
| 1. NIH 데이터 검사·분할 | 전체 `data/images-224/`, `Data_Entry_2017.csv`, 공식 Train/Val·Test 목록을 준비하고 `python src/quality_check.py`, `python src/brightness_check.py`를 차례로 실행합니다. 분할 목록을 재생성할 때만 `python src/prepare_data.py`를 실행합니다. | [데이터 품질](reports/data_quality/data_quality_report.txt)과 [폴드별 환자 중복 검사](reports/groupkfold/fold_integrity_report.csv)를 확인합니다. |
| 2. 학습·보정 | 처음부터 학습할 때는 [재현 가이드 4–7절](docs/reproduction_guide.md)의 모델별 5-fold 학습 → 최종 학습 → OOF 추출 → 보정 명령을 따릅니다. 저장된 OOF로 보정만 다시 수행할 때는 `python src/fit_calibrators.py --models densenet121 efficientnet_b0`를 실행합니다. | [감마별 비교](reports/cross_validation/gamma_comparison.csv), `checkpoints/final/`의 가중치 2개, `reports/calibration/`의 모델별 보정값을 확인합니다. 최종 가중치와 집계 OOF는 저장소에 있고 OOF 재추출용 폴드 가중치는 개별 학습으로 생성합니다. |
| 3. NIH 내부 평가·운영점 | 전체 Test 영상과 NIH 메타데이터·목록이 있으면 `python src/evaluate_test.py --models densenet121 efficientnet_b0`로 추론합니다. 저장소의 공개 예측으로 운영점과 질환별 지표만 재생성하려면 `python src/operating_points.py`, `python src/analyze_disease_metrics.py`를 순서대로 실행합니다. | [Test 지표](reports/test_evaluation/test_summary.csv)의 앙상블 Platt 행과 [고정 임계값의 Test 결과](reports/operating_points/test_operating_points.csv)를 확인합니다. |
| 4. 오류 사례·하위집단·확률 보정 | 팀의 `data/test_predictions_with_metadata.csv`를 배치한 뒤 `python src/analyze_test_groups.py`, `python src/plot_reliability.py`를 실행합니다. | [선정 사례 28건](reports/validation/error_cases.csv), [하위집단별 격차](reports/validation/subgroup_gaps.csv), [질환별 보정 곡선](reports/validation/reliability.png)을 확인합니다. |
| 5. Grad-CAM | 사례표에 있는 PNG를 준비해 `python src/render_error_cases.py --image-dir data/nih_review_images`를 실행합니다. 분석 모듈을 서비스에서 호출하는 방법은 다음 절에 있습니다. | `data/cam_review/`의 FP·FN 대조 이미지와 `replay.csv`를 열어 원본·오버레이·재추론 결과를 대조합니다. |
| 6. 외부 평가 | CheXpert 공식 검증 영상 및 라벨 확보 후 아래 **외부 검증** 절의 명령을 실행합니다. | `reports/validation/`에 생성되는 `chexpert_diseases.csv`, `chexpert_macro.csv`, `domain_shift.md`를 함께 검토합니다. 현재 실제 외부 성능은 미측정입니다. |

### 팀 기여 범위와 통합 상태

모델 학습·보정·운영점 실험 결과를 바탕으로 **검증·XAI 담당자는** Grad-CAM 및 오류 사례 분석, 하위집단 분석, 보정 곡선, 외부 평가 코드와 인계 문서를 작성했습니다. 패키지별 완료 범위와 후속 작업은 [담당 작업 인계 현황](docs/validation_analysis.md#담당-작업-인계-현황)에 있습니다. 최종 제출 시 팀원이 각자의 이름과 실제 기여 범위를 확인해 개인별 기여 요약을 완성해야 합니다.

이 저장소에는 학습·평가 코드뿐 아니라 실제 모델을 이용한 추론 API와 웹 대시보드도 통합되어 있습니다. `serving/`에 FastAPI 기반 추론 API와 Streamlit 대시보드를 구현했으며, 기존 DenseNet121과 EfficientNet-B0 앙상블, Platt 보정 파라미터 및 OOF 기반 질환별 판정 임계값을 그대로 사용합니다. 실행 방법, API 명세 및 환경 변수는 [Serving 실행 가이드](serving/README.md)를 참고합니다.

| 협업 지점 | 팀 통합 및 구현 내용 |
|---|---|
| API·대시보드 | `serving/app/`에 FastAPI 추론 API를 구현했습니다. `GET /health`, `POST /predict`를 제공하며, 14개 질환별 예측 확률, 질환별 임계값에 따른 탐지 결과, Top-1 질환의 Grad-CAM 히트맵을 반환합니다. `serving/dashboard/`의 Streamlit 대시보드에서 이미지 업로드와 결과 확인이 가능합니다. |
| 배포·테스트 | API와 대시보드의 Dockerfile 및 Docker Compose 설정을 추가했습니다. `serving/tests/`에는 API, Calibration, 실제 체크포인트 추론 및 Grad-CAM 일치 여부를 확인하는 pytest 테스트가 포함되어 있습니다. |
| 데이터 분할 | 현재 성능표는 NIH 공식 분할 기준입니다. 명세의 환자 단위 85:15 표준안과 분할 구성이 다르므로 제출 시 사용한 분할과 환자 중복 검사 결과를 함께 명시합니다. |

## 설명 가능 AI 및 오류 분석

**1. 오류 사례 선정.** 메타데이터를 결합한 `data/test_predictions_with_metadata.csv`를 준비합니다. 다음 명령은 공식 Test 예측과 이미지 ID·환자 ID·라벨·앙상블 확률을 대조한 뒤 오류 사례와 하위집단 결과표를 함께 생성합니다.

```bash
python src/analyze_test_groups.py --csv data/test_predictions_with_metadata.csv
```

질환별 OOF Youden’s J 임계값을 적용해 각 질환에서 확률이 가장 높은 위양성(FP)과 가장 낮은 위음성(FN)을 하나씩 선정합니다. 선정 결과는 FP 14건과 FN 14건입니다. 전체 오류 건수와 선정 사례를 각각 확인할 수 있습니다. [오류 건수](reports/validation/error_counts.csv) · [사례별 이미지 ID·라벨·확률·임계값](reports/validation/error_cases.csv)

**2. Grad-CAM 생성.** 사례표의 이미지 ID와 일치하는 224 × 224 PNG를 한 폴더에 준비합니다. 저장된 사례표를 그대로 사용하는 경우에는 아래 명령부터 실행할 수 있습니다.

```bash
python src/render_error_cases.py --image-dir data/nih_review_images
```

기본 출력 폴더는 `data/cam_review/`입니다. 개별 오버레이 PNG, 원본과 오버레이를 나란히 배치한 `FP_review.jpg`와 `FN_review.jpg`, 저장 확률과 재추론 확률을 비교하는 `replay.csv`가 생성됩니다. 오류 사례 검토에서는 28건 모두 재추론 판정이 일치했으며 확률의 절대 차이는 중앙값 0.0283, 최댓값 0.4078이었습니다. 검토한 위음성 중에는 어깨 위 배경이나 횡격막 아래에 강한 반응이 나타난 영상이 있었습니다. 사례별 관찰과 라벨 해석의 한계는 [오류 분석 리포트](docs/validation_analysis.md)에 기록했습니다.

**3. API 연동.** 실제 추론 API는 `serving/app/main.py`의 FastAPI 서버에서 제공합니다. 서버 시작 시 `serving/app/model_service.py`의 `FrozenModel`이 `src/cxr_inference.py`의 `FrozenEnsemble`을 로드합니다. `POST /predict`는 PNG/JPEG 이미지를 받아 14개 질환별 예측 확률, OOF 기반 질환별 임계값에 따른 탐지 목록, Top-1 질환 및 Grad-CAM 히트맵을 반환합니다. `GET /health`로 서버와 모델 로딩 상태를 확인할 수 있으며, `/docs`에서 API 명세와 직접 호출을 테스트할 수 있습니다. 자세한 실행 방법은 [Serving README](serving/README.md)를 참고합니다.

양성 질환 전체를 시각화할 때는 `engine.explain_positives(image, criterion="YoudenJ")`를 호출합니다. `criterion`에는 `Sensitivity90` 또는 `Specificity90`도 지정할 수 있습니다. 각 항목에는 해당 질환 오버레이와 실제 적용 임계값이 들어가며, 양성이 없으면 빈 목록을 반환합니다. 이 경로는 XAI 명세에 따라 **확률 > 임계값**을 사용합니다. 기존 운영점 평가와 오류 사례표의 경계 규칙은 **확률 ≥ 임계값**입니다.

## 하위집단 성능 분석 (Subgroup Analysis)

위의 `analyze_test_groups.py` 명령 한 번으로 계산합니다. 필요한 입력은 예측·메타데이터 CSV이며 영상 재추론은 필요하지 않습니다. 공식 Test와 일치한 25,596장에서 성별, 연령대, 촬영 방향별로 질환 AUROC와 공통 14개 질환 평균을 계산했습니다. 연령 비교에는 0~120세만 포함해 4장을 제외했습니다.

| 비교 축 | 그룹별 평균 AUROC |
|---|---|
| 성별 | 여성 0.8078 · 남성 0.8078 |
| 연령 | 0–39세 0.7694 · 40–59세 0.8079 · 60세 이상 0.7952 |
| 촬영 방향 | PA 0.8024 · AP 0.7843 |

그룹 간 평균 AUROC의 절대 차이는 모두 0.10 미만이었습니다. 질환별로는 Hernia의 연령 격차가 이 기준을 넘었습니다. 0–39세는 8,290장 중 양성이 1장이어서 그 한 장의 점수 순위가 AUROC 0.3109를 결정합니다. 격차를 해석할 때는 표본 수를 함께 확인합니다. [그룹별 격차표](reports/validation/subgroup_gaps.csv) · [질환별 양성·음성 수](reports/validation/subgroup_diseases.csv)

## 외부 검증 (External Validation)

**현재 상태는 평가 코드와 합성 입력 검증 완료, 실제 CheXpert 성능 미측정입니다.** CheXpert-v1.0-small의 공식 `valid.csv`와 해당 영상을 확보한 뒤 실행합니다. `--image-root`는 CSV의 `Path` 값을 이어 붙였을 때 실제 영상 파일에 도달하는 상위 폴더입니다. [CheXpert 공식 배포처](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays)

```bash
python src/evaluate_chexpert.py --csv data/external/CheXpert-v1.0-small/valid.csv --image-root data/external
```

NIH에서 고정한 모델과 보정값으로 정면 영상만 추론합니다. 공통 소견은 Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion이며 NIH의 Effusion은 CheXpert의 Pleural Effusion에 대응합니다. 소견별로 불확실·결측 라벨을 제외하고 비교 가능한 동일 질환 집합에서 평균을 구합니다. 이 5개 소견의 **NIH 내부 기준**은 AUROC 0.8122, AUPRC 0.2956입니다.

실행하면 `reports/validation/chexpert_diseases.csv`에 소견별 표본 수·유병률·성능이, `chexpert_macro.csv`에 평균 성능과 **외부 − 내부** 차이가 기록됩니다. 촬영 조건, 환자군·유병률, 라벨 정의의 차이는 이 결과를 바탕으로 검토합니다. [외부 평가 구현](src/evaluate_chexpert.py) · [Domain Shift 검토 항목](docs/validation_analysis.md)

## 저장소 구성

| 경로 | 내용 |
|---|---|
| `configs/train_config.json`, `requirements.txt` | 학습 설정과 실행 의존성 |
| `data/` | 로컬 영상, 메타데이터, 분석 입력. Git 추적 제외 |
| `src/`, `scripts/` | 전처리·학습·보정·평가 코드와 보조 스크립트 |
| `splits/`, `checkpoints/final/` | 16열 분할 목록과 두 모델의 최종 가중치 |
| `reports/cross_validation/`, `reports/calibration/`, `reports/oof/` | 폴드별 실험 비교, 보정 파라미터, 압축 OOF 예측 |
| `reports/test_evaluation/`, `reports/operating_points/`, `reports/disease_level_analysis/` | 공식 Test 예측·지표, 임계값, 질환별 분석 |
| `reports/validation/`, `docs/` | 오류·하위집단 분석 결과표, 실험 보고서와 재현 문서 |
| `serving/` | FastAPI 추론 API, Streamlit 대시보드, Docker 설정, 테스트 코드 및 실행 가이드 |

## 데이터 출처와 인용

NIH Clinical Center가 제공한 영상을 사용했습니다. 224 × 224 리사이즈본을 사용할 때는 파일명과 NIH 메타데이터가 일치하는지 확인합니다. 데이터 이용 시 NIH의 출처 표기 지침을 따릅니다. [NIH 원본 배포처](https://nihcc.app.box.com/v/ChestXray-NIHCC) · [Kaggle 리사이즈 데이터](https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized)

원 논문은 ChestX-ray8을 소개했으며 이후 데이터셋이 14개 질환으로 확장되어 ChestX-ray14로 불립니다.

Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 3462–3471. [논문 DOI](https://doi.org/10.1109/CVPR.2017.369)
