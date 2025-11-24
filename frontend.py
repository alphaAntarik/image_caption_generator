
import os
import io
import json
from typing import Optional
from flask import Flask, request, jsonify
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing.text import tokenizer_from_json



HOST = "31.97.203.43"
# HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", 5005))
DEBUG = bool(os.environ.get("DEBUG", False))



import requests
import streamlit as st
from PIL import Image

BACKEND_URL = f"http://{HOST}:{PORT}/generate"

st.set_page_config(page_title="Image Captioning", layout="centered")
st.title("🖼️ Image Captioning")

st.markdown("Upload an image and the backend will return a generated caption.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"], accept_multiple_files=False)

if uploaded is not None:
    st.image(uploaded, use_container_width=True, caption="Uploaded image")

    st.write("Sending image to backend...")
    files = {"image": (uploaded.name, uploaded.getvalue(), uploaded.type)}
    try:
        res = requests.post(BACKEND_URL, files=files, timeout=60)
    except Exception as e:
        st.error(f"Failed to connect to backend: {e}")
        st.stop()

    if res.status_code != 200:
        st.error(f"Backend error ({res.status_code}): {res.text}")
    else:
        data = res.json()
        caption = data.get("caption")
        if caption is None:
            st.error(f"No caption returned. Response: {data}")
        else:
            st.success("Caption received:")
            st.markdown(f"**{caption}**")
else:
    st.info("Upload an image to generate a caption.")


