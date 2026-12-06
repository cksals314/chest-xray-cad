from typing import Dict, List
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(examples=["healthy"])
    model_loaded: bool
    model_version: str
    timestamp: str


class PredictResponse(BaseModel):
    predictions: Dict[str, float] = Field(description="14개 질환별 확률 (0~1)")
    detected_diseases: List[str] = Field(description="threshold 이상인 질환")
    top1_disease: str
    top1_probability: float
    gradcam_heatmap: str = Field(description="data:image/png;base64,... 형식")
    inference_time_ms: int


class ErrorResponse(BaseModel):
    detail: str
