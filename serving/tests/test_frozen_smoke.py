"""AI 레포의 실제 모델(체크포인트)이 있는 PC에서만 실행되는 연동 점검. 없으면 자동으로 건너뛴다."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image  # noqa: E402

from app import config  # noqa: E402

CKPT = Path(config.AICORE_DIR) / "checkpoints/final/densenet121/gamma_0/final_off/final_model.pth"
pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="AI 레포 체크포인트 없음")


def test_frozen_predict_and_explain():
    from app.model_service import FrozenModel

    model = FrozenModel()
    arr = (np.random.default_rng(0).random((512, 512)) * 255).astype("uint8")
    probs, heatmap = model.predict_and_explain(Image.fromarray(arr).convert("RGB"))
    assert set(probs) == set(config.DISEASES)
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    assert heatmap.startswith("data:image/png;base64,")
    assert set(model.thresholds) == set(config.DISEASES)


def test_fast_matches_official():
    """빠른 구현이 AI 모듈(_overlay) 결과와 같은지 확인 (확률 오차 1e-4, 히트맵 픽셀 차이 3 이하)."""
    import base64
    import io

    from app.model_service import FrozenModel

    model = FrozenModel()
    arr = (np.random.default_rng(1).random((512, 512)) * 255).astype("uint8")
    img = Image.fromarray(arr).convert("RGB")
    p_fast, uri_fast = model._predict_and_explain_fast(img)
    p_off, uri_off = model._predict_and_explain_official(img)
    assert max(abs(p_fast[d] - p_off[d]) for d in config.DISEASES) < 1e-4

    def decode(uri):
        return np.asarray(Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1]))).convert("RGB"), dtype=int)

    assert np.abs(decode(uri_fast) - decode(uri_off)).max() <= 3
