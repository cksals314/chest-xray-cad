FROM python:3.10-slim

WORKDIR /srv
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY serving/requirements.txt serving/requirements-model.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
 && pip install --no-cache-dir -r requirements-model.txt --extra-index-url https://download.pytorch.org/whl/cpu

COPY serving/app ./app

# AI 레포의 추론 코드/보정/임계값/가중치 중 실행에 필요한 파일만 포함한다.
COPY src/cxr_inference.py src/constants.py src/models.py /srv/repo/src/
COPY reports/operating_points/thresholds_oof.csv /srv/repo/reports/operating_points/
COPY reports/calibration/densenet121/platt_parameters.csv /srv/repo/reports/calibration/densenet121/
COPY reports/calibration/efficientnet_b0/platt_parameters.csv /srv/repo/reports/calibration/efficientnet_b0/
COPY checkpoints/final/densenet121/gamma_0/final_off/final_model.pth /srv/repo/checkpoints/final/densenet121/gamma_0/final_off/
COPY checkpoints/final/efficientnet_b0/gamma_0/final_off/final_model.pth /srv/repo/checkpoints/final/efficientnet_b0/gamma_0/final_off/

ENV AICORE_DIR=/srv/repo MODEL_BACKEND=frozen DEVICE=auto

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=90s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
