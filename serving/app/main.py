import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, File, HTTPException, UploadFile

from . import config
from .model_service import load_model
from .schemas import ErrorResponse, HealthResponse, PredictResponse
from .utils import InvalidImageError, decode_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cxr")
state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["model"] = load_model()
    yield
    state["model"] = None


app = FastAPI(
    title="CXR-CAD API",
    description="흉부 X-ray 14개 질환 탐지 (교육용, 임상 진단 불가)",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health():
    model = state["model"]
    return HealthResponse(
        status="healthy" if model else "unhealthy",
        model_loaded=model is not None,
        model_version=model.version if model else "none",
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={400: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
               415: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def predict(file: UploadFile = File(...)):
    model = state["model"]
    if model is None:
        raise HTTPException(503, "모델이 로드되지 않았습니다.")
    if file.content_type not in config.ALLOWED_CONTENT_TYPES:
        raise HTTPException(415, f"지원하지 않는 Content-Type: {file.content_type}. PNG/JPEG만 가능합니다.")

    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"파일이 너무 큽니다 (최대 {config.MAX_UPLOAD_MB}MB).")

    start = time.perf_counter()
    try:
        img = decode_image(data)
    except InvalidImageError as e:
        raise HTTPException(400, str(e))

    t_decode = time.perf_counter()
    probs, heatmap = model.predict_and_explain(img)
    t_infer = time.perf_counter()
    top1 = max(probs, key=probs.get)
    detected = [d for d, p in probs.items() if p >= model.thresholds[d]]
    t_end = time.perf_counter()
    logger.info("timing ms: decode=%d infer(+cam+png)=%d post=%d total=%d",
                (t_decode - start) * 1000, (t_infer - t_decode) * 1000,
                (t_end - t_infer) * 1000, (t_end - start) * 1000)

    return PredictResponse(
        predictions=probs,
        detected_diseases=detected,
        top1_disease=top1,
        top1_probability=probs[top1],
        gradcam_heatmap=heatmap,
        inference_time_ms=int((t_end - start) * 1000),
    )
