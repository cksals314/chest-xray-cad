"""Review a chest X-ray and its model scores from the CXR-CAD API."""

import base64
import io
import json
import os
from html import escape
from pathlib import Path
from string import Template

import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
ASSETS = Path(__file__).parent


def api_status() -> tuple[str, str]:
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        response.raise_for_status()
        health = response.json()
    except (requests.RequestException, ValueError):
        return "offline", "API offline"
    if not health.get("model_loaded"):
        return "offline", "Model unavailable"
    return "online", f"API online · Model {health['model_version']}"


def request_prediction(uploaded):
    try:
        response = requests.post(
            f"{API_URL}/predict",
            files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
            timeout=30,
        )
    except requests.RequestException:
        st.error("Cannot reach the API. Check the connection and try again.")
        return None
    try:
        body = response.json()
    except ValueError:
        st.error(f"The API response was not valid JSON (HTTP {response.status_code}).")
        return None
    if response.status_code != 200:
        st.error(
            f"Prediction failed (HTTP {response.status_code}): {body.get('detail', 'Unknown error')}"
        )
        return None
    return body


def preview_uri(uploaded) -> tuple[str, tuple[int, int]]:
    """Limit browser memory use and strip metadata from the displayed image."""
    with Image.open(io.BytesIO(uploaded.getvalue())) as image:
        image.thumbnail((2048, 2048))
        preview = image.convert("RGB")
        preview.info.clear()
        output = io.BytesIO()
        preview.save(output, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
    return uri, preview.size


def score_row(name: str, score: float, detected: bool) -> str:
    badge = '<span class="tag">Detected</span>' if detected else ""
    return f"""
    <div class="score-row">
      <span>{escape(name)}</span>{badge}
      <meter min="0" max="1" value="{score}" aria-label="{escape(name)}"></meter>
      <strong title="{score:.4f}">{score:.1%}</strong>
    </div>"""


def show_result(uploaded, result):
    scores = sorted(result["predictions"].items(), key=lambda item: item[1], reverse=True)
    detected = result["detected_diseases"]
    rows = "".join(score_row(name, float(score), name in detected) for name, score in scores)
    findings = ", ".join(escape(name) for name, _ in scores if name in detected)
    report = {
        key: result[key]
        for key in (
            "predictions",
            "detected_diseases",
            "top1_disease",
            "top1_probability",
            "inference_time_ms",
        )
    }
    original, size = preview_uri(uploaded)
    heatmap = result.get("gradcam_heatmap") or ""
    has_overlay = heatmap.startswith("data:image/png;base64,")
    template = Template((ASSETS / "viewer.html").read_text(encoding="utf-8"))
    st.html(
        template.substitute(
            original=original,
            image_aspect=size[0] / size[1],
            original_hidden=" hidden" if has_overlay else "",
            original_active="false" if has_overlay else "true",
            overlay_layer=(
                f'<img class="overlay" src="{escape(heatmap)}" alt="Grad-CAM overlay">'
                if has_overlay
                else ""
            ),
            overlay_active="true" if has_overlay else "false",
            overlay_disabled="" if has_overlay else " disabled",
            overlay_description=(
                f"{escape(result['top1_disease'])} · Highest score"
                if has_overlay
                else "Overlay unavailable"
            ),
            caption="Grad-CAM overlay" if has_overlay else "Original X-ray",
            highest=escape(result["top1_disease"]),
            probability=f"{result['top1_probability']:.1%}",
            findings=findings or "No findings met their detection thresholds.",
            count=len(detected),
            total=len(scores),
            rows=rows,
            elapsed=int(result["inference_time_ms"]),
            report=base64.b64encode(json.dumps(report, indent=2).encode()).decode("ascii"),
        )
    )
    # Only the bundled viewer controls run as JavaScript. API data stays in sanitized HTML.
    script = (ASSETS / "viewer.js").read_text(encoding="utf-8")
    st.html(f"<script>{script}</script>", unsafe_allow_javascript=True)


def reset_upload():
    st.session_state.scan_id += 1


def main():
    st.set_page_config(page_title="CXR-CAD | Chest X-ray Review", layout="wide")
    st.html(ASSETS / "dashboard.css")
    status, message = api_status()
    st.html(f"""
        <header class="toolbar">
          <strong class="brand"><i></i>CXR-CAD</strong>
          <span class="active-page">X-rays</span>
          <details class="help"><summary>How it works</summary>
            <div>Upload a frontal PA or AP chest X-ray. The model scores 14 findings independently.
            Grad-CAM highlights areas that influenced the highest-scoring prediction.
            It does not outline lesions. For education only. Not for clinical diagnosis.</div>
          </details>
          <span class="status {status}">{escape(message)}</span>
        </header>
        <h1 class="page-title">Chest X-ray review</h1>
    """)
    st.session_state.setdefault("scan_id", 0)
    reset = st.empty()
    uploaded = st.file_uploader(
        "Upload a chest X-ray",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
        key=f"scan_{st.session_state.scan_id}",
    )
    if uploaded is not None:
        reset.button("New X-ray", icon=":material/arrow_back:", on_click=reset_upload)
        with st.spinner("Analyzing the X-ray…"):
            result = request_prediction(uploaded)
        if result is not None:
            show_result(uploaded, result)


if __name__ == "__main__":
    main()
