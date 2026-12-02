# CXR-CAD 설명 가능 AI와 검증 리포트

## 담당 작업 인계 현황

2026-12-01 기준, NIH 분석은 실제 Test 예측과 사례 영상으로 검증했다. 외부 검증은 평가 코드와 합성 입력을 사용한 실행 검증까지 마쳤다. 아래 상태는 이 저장소에서 확인할 수 있는 산출물을 기준으로 한다.

| WBS | 구현 및 검증한 부분 | 남은 작업 또는 인계 사항 |
|---|---|---|
| 1.1 Grad-CAM | DenseNet-121의 마지막 합성곱 계층으로 Top-1, 지정 질환, 임계값을 넘긴 모든 질환의 원본 크기 오버레이를 생성한다. 실제 영상에서 양성 질환 6개의 PNG를 확인했다. | 표시 확률은 앙상블 값이므로 화면에는 CAM 생성 모델명도 함께 표시한다. |
| 1.2 오류 분석 | FP 14건·FN 14건을 재추론했다. 아래 사례표에 FP 5건과 FN 6건을 해석했고 폐 밖 활성화 5건 이상을 확인했다. | 주변 구조 의존과 라벨 오류는 가능한 설명이다. 마스킹 전후 점수 변화는 후속 검증 항목이다. |
| 1.3 API 인계 | 호출 예제, 대상 질환, 확률, 모델명, Base64 PNG 형식을 제공한다. | FastAPI 담당자가 실제 요청·응답에 연결하고 대시보드 표시와 장당 500ms 기준을 확인해야 한다. |
| 2.1 메타데이터 결합 검증 | 팀에서 제공한 결합 CSV 25,596행을 공개 예측과 대조해 ID, 라벨, 예측값을 검증했다. | 결합 CSV는 로컬 입력이므로 새 작업 환경에는 별도 배치한다. |
| 2.2 하위집단 분석 | 성별·연령·PA/AP별 평균 및 질환별 AUROC, 표본 수, 절대 격차 0.10 이상인 사례를 분석했다. | Hernia의 연령 격차는 아래 양성 표본 수와 함께 해석한다. |
| 3.1 외부 코호트 | CheXpert 정면 영상, 공통 5개 소견, 불확실·결측 제외 규칙을 정의했다. | 공식 검증 영상과 `valid.csv` 확보가 남았다. |
| 3.2 외부 추론 | 고정 모델의 배치 추론, 동일 소견 기준 내부·외부 지표 및 차이 계산을 구현하고 합성 입력으로 검증했다. | 실제 CheXpert AUROC·AUPRC와 내부 대비 변화량은 미측정이다. |
| 3.3 Domain Shift | 실제 평가 시 촬영 방향, 유병률, 라벨 처리에 따른 차이를 집계해 보고서를 생성하도록 구현했다. | 외부 결과를 바탕으로 가설별 근거와 한계를 해석해야 한다. |

추가로 NIH Test의 보정 전·Temperature·Platt 예측에 대해 14개 질환별 Reliability Diagram을 생성했다. 15개 구간에서 다시 계산한 42개 ECE와 기존 값의 최대 절대 차이는 3.2×10⁻¹² 미만이었다. 스크리닝·확진 보조 운영점의 선택 근거와 Test 결과는 README에 정리했다. [보정 그래프](../reports/validation/reliability.png) · [구간별 통계](../reports/validation/reliability_bins.csv) · [운영점 선택 근거](../README.md#용도별-운영점-선택)

NIH 결과는 Test 영상 단위이며, 기준 모델은 DenseNet-121과 EfficientNet-B0의 질환별 Platt 확률을 평균한 앙상블이다. TTA와 CLAHE는 끈다.

## 1.1–1.3 Grad-CAM, 오류 검토 및 API 인계

질환별 OOF Youden J 기준에서 확률이 임계값 이상이면 양성으로 판정한다. 각 질환에서 가장 높은 확률의 위양성 1장과 가장 낮은 확률의 위음성 1장을 골랐다. 이 극단 사례 표본은 전체 오류 양상의 빈도를 추정하기에 적합하지 않다. 전체 건수와 28개 사례의 ID·라벨·점수·임계값은 [오류 집계](../reports/validation/error_counts.csv)와 [사례표](../reports/validation/error_cases.csv)에 있다.

공개 NIH 미러의 동일 ID 224×224 PNG 28장을 사용했다. 파일별 주소는 `https://nih-chest-x-rays.s3.us-east-2.amazonaws.com/images_224x224/<Image Index>`이다. CPU 재추론에서 28장 모두 선택 질환의 양성·음성 판정이 기존과 일치했다. 저장 확률과 재추론 확률의 절대 차이는 중앙값 0.0283, 최댓값 0.4078이다. 전처리본의 픽셀 및 원래 추론 환경과의 일치는 확인되지 않았다. 아래 관찰은 이 미러 영상에 모델을 다시 적용한 결과다. 원 영상 제공자는 NIH Clinical Center이며 원 논문과 출처는 [README](../README.md)에 있다.

|유형|질환 · 영상 ID|원본과 오버레이에서 관찰한 내용|
|---|---|---|
|FP|Atelectasis · 00012741_018|화면 오른쪽 아래 폐와 횡격막 인접부에 넓은 반응이 있다. 국소 병변 경계와의 일치는 영상 라벨로 판단하기 어렵다.|
|FP|Cardiomegaly · 00000211_028|심장 음영과 인접 폐에 반응한다. 심장 부위 활성화만으로 심비대 라벨의 진위를 확인하기 어렵다.|
|FP|Effusion · 00017151_011|양쪽 폐 기저부와 그 아래까지 강조된다. 광범위한 하부 음영에 반응했을 가능성이 있다.|
|FP|Infiltration · 00017972_044|화면 왼쪽 상·중부 흉곽에 넓게 반응하고 선형 물체도 보인다. 기기 의존 여부는 기기 영역을 가린 재평가가 필요하다.|
|FP|Mass · 00006948_000|화면 왼쪽 중상부 음영과 반응이 겹친다. NIH 영상 단위 라벨만으로 국소 소견의 정답을 정하기 어렵다.|
|FN|Atelectasis · 00013150_005|주된 반응이 화면 왼쪽 위, 어깨 위 배경으로 벗어난다.|
|FN|Effusion · 00004931_017|강한 반응이 하단 횡격막 아래로 치우친다.|
|FN|Mass · 00010610_006|화면 맨 아래 중앙의 상복부에 국소 반응이 나타난다.|
|FN|Pneumonia · 00019275_002|반응이 상단 목·쇄골 주변에 걸치고 폐 내부에는 약하다.|
|FN|Pneumothorax · 00014525_016|반응이 화면 오른쪽 하단의 횡격막 아래로 집중된다.|
|FN|Infiltration · 00009431_003|화면 오른쪽 위 폐에도 반응하지만 왼쪽 바깥 팔·흉벽에도 강한 반응이 나타난다.|

폐 밖 활성화가 반복된 위음성은 촬영 경계나 주변 구조에 대한 의존을 검토할 후보다. 표의 위치는 육안 관찰이며, 기기·뼈·문자가 모델 오류를 일으켰는지 확인하려면 해당 영역을 가린 뒤 점수 변화를 비교해야 한다. NIH 자동 추출 라벨의 오류 가능성도 남는다. 위음성 CAM은 낮은 점수에서 남은 양의 활성화를 이미지별로 정규화하므로 서로 다른 영상 간 색의 진하기를 확률로 해석할 수 없다. 좌우 반전은 실제 해부학적 방향을 바꾸므로 본 결과에서는 사용하지 않았다.

API 담당자는 프로세스당 모델을 한 번 로드한 뒤 PIL 이미지를 전달한다. 기본 대상은 앙상블 Top-1이며 인자로 질환명을 지정하면 임계값을 넘긴 각 질환과 놓친 질환도 설명할 수 있다. 반환하는 확률은 앙상블 점수이며, CAM은 DenseNet-121 마지막 Conv2d의 해당 질환 logit에 대한 기울기로 계산한다.

```python
from PIL import Image
from src.cxr_inference import FrozenEnsemble

engine = FrozenEnsemble(device="cpu")
with Image.open("data/nih_review_images/00012741_018.png") as image:
    result = engine.explain(image)
    positives = engine.explain_positives(image, criterion="YoudenJ")
    # result contains disease, probability, cam_model, mime_type and overlay_base64
```

```bash
python src/analyze_test_groups.py
python src/render_error_cases.py --image-dir data/nih_review_images
```

개별 PNG, FP/FN 원본 대조표, 재추론 확률은 로컬 `data/cam_review/`에 생성된다.

## 2.1–2.2 결합 검증 및 하위집단

제공된 CSV의 이미지 ID 유일성과 공식 공개 예측 파일과의 ID 집합 일치를 검증했다. 환자 ID·14개 라벨은 정확히 일치했고 선택 앙상블 확률은 절대 허용 오차 0.000001 이내에서 일치했다. 전체 25,596장이다. 성별과 촬영 방향은 모든 행에서 사용 가능했다. 연령은 제공된 연 단위 열을 사용하고 유효 범위를 0–120세로 설정했다. 4장은 연령 비교에서 제외했다.

[그룹별 결과](../reports/validation/subgroups.csv) · [질환별 양성·음성 수와 AUROC](../reports/validation/subgroup_diseases.csv) · [격차표](../reports/validation/subgroup_gaps.csv)

14개 공통 질환 평균은 여성 0.8078, 남성 0.8078, PA 0.8024, AP 0.7843이었다. 0–39세는 0.7694, 40–59세는 0.8079, 60세 이상은 0.7952였다. 평균 격차는 모두 절대값 0.10 미만이다. 질환별로는 Hernia에서만 기준을 넘었다. 0–39세 8,290장 중 양성이 1장뿐이어서 그 한 장의 점수 순위로 AUROC 0.3109가 결정된다. 40–59세는 양성 29장, AUROC 0.9467, 60세 이상은 양성 56장, AUROC 0.9048이다. 이 자료로 연령 자체의 효과를 분리하기는 어렵다. 반복 촬영된 환자는 여러 연령·촬영 그룹에 등장할 수 있다.

## 3.1–3.3 CheXpert 평가 기준 및 Domain Shift 검토

외부 코호트는 CheXpert v1.0-small의 공식 valid.csv에 포함된 정면 영상으로 정했다. 모델·보정은 NIH 값을 고정한다. 공통 평가 소견은 Atelectasis, Cardiomegaly, Consolidation, Edema, Effusion이며 마지막 항목은 Pleural Effusion에 대응한다. 다른 NIH 소견은 이번 비교에서 제외한다. 각 소견에서 0·1만 평가하고 불확실 라벨과 결측은 개별 제외한다. 내부와 외부에 모두 양성·음성이 있는 동일 소견 집합으로 평균을 낸다. 경로 누락이나 중복은 실행 오류로 보고한다.

```bash
python src/evaluate_chexpert.py --csv data/external/CheXpert-v1.0-small/valid.csv --image-root data/external
```

다섯 소견의 NIH 기준은 AUROC 0.8122, AUPRC 0.2956이다. 외부 코호트 확보 후 생성되는 chexpert_diseases.csv와 chexpert_macro.csv에는 외부−내부 차이가 기록된다. 합성 입력으로 정면 필터링, 불확실 라벨 제외, 체크포인트 추론, 동일 소견 평균 계산을 검증했다. 실제 외부 영상·라벨이 없어 외부 지표는 미측정이다. [Stanford 공식 배포처](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays)

|검토할 차이|현재 근거와 외부 검증 시 확인할 내용|
|---|---|
|촬영 방향·촬영 조건|NIH 내부에서도 PA와 AP의 평균 AUROC 차이는 0.0181이다. 외부 코호트의 AP/PA 구성과 방향별 결과를 확인한다. 장비 정보가 없으면 장비 효과를 별도로 추정하기 어렵다.|
|환자 구성·유병률|NIH의 연령별 Hernia 양성 수처럼 소견별 표본 구성이 크게 다를 수 있다. 공통 5개 소견의 내부·외부 유병률과 양성 수를 AUPRC 변화와 함께 검토한다.|
|라벨 정의·판독 방식|NIH는 판독문에서 자동 추출한 라벨을 사용하고 CheXpert는 불확실성 라벨과 전문가 판독 평가 자료를 제공한다. 실제 평가 파일의 소견별 제외 수와 Effusion 매핑이 비교 가능한 범위를 기록한다. [CheXpert 연구 설명](https://stanfordmlgroup.github.io/competitions/chexpert/)|

같은 외부 평가 명령은 결과 폴더에 `domain_shift.md`도 생성한다. 보고서는 실제 추론 점수를 사용해 AP/PA별 내부·외부 AUROC, 소견별 유병률과 평균 정밀도 변화, 불확실·결측 라벨로 제외한 건수를 제시한다. 방향별 NIH 기준에는 저장소의 `reports/validation/subgroup_diseases.csv`를 사용한다. 실제 CheXpert 파일 확보 전에는 외부 점수와 격차 원인에 대한 실증적 결론을 유보한다.
