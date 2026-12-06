"""Streamlit 대시보드. 모델(.pth)을 직접 로드하지 않고 API와 HTTP로만 통신한다."""
import base64
import io
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="CXR-CAD 판독 보조", layout="wide")
st.title("흉부 X-ray 판독 보조 대시보드")
st.caption("⚠️ 교육용 시스템입니다. 실제 임상 진단에 사용할 수 없으며, 최종 판단은 의료 전문가가 합니다.")


def decode_b64_image(data_uri: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(data_uri.split(",", 1)[1])))


with st.sidebar:
    st.write(f"API: `{API_URL}`")
    try:
        h = requests.get(f"{API_URL}/health", timeout=3).json()
        if h["model_loaded"]:
            st.success(f"서버 정상 · 모델 {h['model_version']}")
        else:
            st.error("모델 미로드")
    except requests.RequestException:
        st.error("API 서버에 연결할 수 없습니다.")

uploaded = st.file_uploader("흉부 X-ray 업로드 (PNG/JPEG)", type=["png", "jpg", "jpeg"])

if uploaded:
    with st.spinner("분석 중..."):
        try:
            resp = requests.post(
                f"{API_URL}/predict",
                files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                timeout=30,
            )
        except requests.RequestException as e:
            st.error(f"API 요청 실패: {e}")
            st.stop()

    if resp.status_code != 200:
        st.error(f"오류 ({resp.status_code}): {resp.json().get('detail', resp.text)}")
        st.stop()

    r = resp.json()
    left, right = st.columns(2)
    left.subheader("원본")
    left.image(Image.open(uploaded), use_container_width=True)
    right.subheader(f"Grad-CAM ({r['top1_disease']})")
    right.image(decode_b64_image(r["gradcam_heatmap"]), use_container_width=True)

    st.subheader("탐지 결과")
    if r["detected_diseases"]:
        st.markdown(" ".join(f":red-background[**{d}**]" for d in r["detected_diseases"]))
    else:
        st.info("임계값 이상으로 탐지된 질환이 없습니다.")
    st.caption(f"Top-1: {r['top1_disease']} ({r['top1_probability']:.3f}) · 추론 {r['inference_time_ms']}ms")

    df = pd.DataFrame({
        "disease": list(r["predictions"]),
        "prob": list(r["predictions"].values())
    })

    # API의 실제 질환별 임계값 판정 결과 사용
    detected = set(r["detected_diseases"])
    df["detected"] = df["disease"].isin(detected)

    df["color"] = df["detected"].map({
        True: "#e53935",
        False: "#9e9e9e",
    })

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("prob:Q", scale=alt.Scale(domain=[0, 1]), title="확률"),
            y=alt.Y("disease:N", sort="-x", title=None),
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=["disease", alt.Tooltip("prob:Q", format=".3f")],
        )
        .properties(height=400)
    )

    st.altair_chart(chart, use_container_width=True)
    st.caption("빨강: 질환별 임계값 이상 · 회색: 임계값 미만")
