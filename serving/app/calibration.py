"""보정(Platt)·임계값 로딩. numpy/표준 라이브러리만 사용 (torch 불필요 → 단위 테스트 용이).

AI 팀 evaluate_test.py / operating_points.py 와 동일한 규칙:
  prob = sigmoid(logit * slope + intercept)   (모델별, 질환별 Platt)
  ensemble = 두 모델 Platt 확률의 산술 평균
"""
import csv
import json
from typing import Dict, List, Sequence, Tuple

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def platt_probs(logits: np.ndarray, slopes: np.ndarray, intercepts: np.ndarray) -> np.ndarray:
    return sigmoid(np.asarray(logits, dtype=np.float64) * slopes + intercepts)


def soft_vote(prob_list: Sequence[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack(prob_list, axis=0), axis=0)


def load_platt(path: str, diseases: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("diseases") != diseases:
        raise ValueError(f"질환 순서 불일치: {path}")
    platt = data["per_disease_platt"]
    slopes = np.array([platt[d]["slope"] for d in diseases], dtype=np.float64)
    intercepts = np.array([platt[d]["intercept"] for d in diseases], dtype=np.float64)
    return slopes, intercepts


def load_thresholds(path: str, diseases: List[str], model: str = "soft_voting_ensemble",
                    criterion: str = "YoudenJ") -> Dict[str, float]:
    """thresholds_oof.csv에서 (Model, Criterion)에 해당하는 질환별 임계값을 읽는다."""
    out: Dict[str, float] = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["Model"] == model and row["Criterion"] == criterion:
                out[row["Disease"]] = float(row["Threshold"])
    missing = [d for d in diseases if d not in out]
    if missing:
        raise ValueError(f"임계값 누락 (model={model}, criterion={criterion}): {missing}")
    return {d: out[d] for d in diseases}
