import json

import numpy as np
import pytest

from app import config
from app.calibration import load_platt, load_thresholds, platt_probs, sigmoid, soft_vote


def test_platt_matches_formula():
    logits = np.array([0.0, 2.0])
    p = platt_probs(logits, np.array([0.5, 0.5]), np.array([-1.0, -1.0]))
    assert p[0] == pytest.approx(sigmoid(-1.0))
    assert p[1] == pytest.approx(sigmoid(0.0))  # 2*0.5-1 = 0 -> 0.5


def test_soft_vote_is_mean():
    a, b = np.array([0.2, 0.8]), np.array([0.4, 0.6])
    assert soft_vote([a, b]) == pytest.approx([0.3, 0.7])


def test_load_platt_and_order_check(tmp_path):
    d = config.DISEASES
    data = {"diseases": d, "per_disease_platt": {x: {"slope": 0.5, "intercept": -2.0} for x in d}}
    path = tmp_path / "c.json"
    path.write_text(json.dumps(data))
    s, i = load_platt(str(path), d)
    assert s.shape == (14,) and i[0] == -2.0
    data["diseases"] = list(reversed(d))  # 질환 순서가 다르면 거부
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_platt(str(path), d)


def test_load_thresholds_filters_model_and_criterion(tmp_path):
    rows = ["Model,Disease,Criterion,Threshold"]
    for d in config.DISEASES:
        rows.append(f"soft_voting_ensemble,{d},YoudenJ,0.1")
        rows.append(f"soft_voting_ensemble,{d},Sensitivity90,0.05")
        rows.append(f"densenet121,{d},YoudenJ,0.9")
    path = tmp_path / "t.csv"
    path.write_text("\n".join(rows))
    th = load_thresholds(str(path), config.DISEASES, criterion="Sensitivity90")
    assert set(th) == set(config.DISEASES) and all(v == 0.05 for v in th.values())
    with pytest.raises(ValueError):
        load_thresholds(str(path), config.DISEASES, criterion="Nope")
