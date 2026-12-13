"""Streamlit page: the ~20 s narrated project overview (made by scripts/make_demo_video.py)."""
from pathlib import Path

import streamlit as st

VIDEO = Path(__file__).resolve().parents[1] / "assets" / "demo.mp4"

st.set_page_config(page_title="Video demo · Flood mapping", page_icon="🎬", layout="wide")
st.title("Video demo")
st.caption("A 20-second overview of the project, with English narration. Turn your sound on.")

if VIDEO.exists():
    left, _ = st.columns([3, 1])
    with left:
        st.video(str(VIDEO))
    with st.expander("Transcript"):
        st.markdown(
            "1. This project maps floods from space with deep learning.\n"
            "2. Floods bring clouds, but Sentinel-1 radar sees straight through them.\n"
            "3. A U-Net trained on real flood events marks every water pixel.\n"
            "4. Trained with simulated clouds, it stays accurate when the optical image is hidden.\n"
            "5. Here it maps fifty-two square kilometres of water in Nepal.")
    st.markdown("Try it yourself in the **streamlit app** page: pick a chip, add clouds, and compare the models.")
else:
    st.warning("Video not found. Make it with: python scripts/make_demo_video.py")
