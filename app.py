import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# Load model dan nama kelas
model = tf.keras.models.load_model('model/model_cnn.keras')
with open('model/class_names.json') as f:
    class_names = json.load(f)

st.set_page_config(page_title="Deteksi Penyakit Cabai", page_icon="🌶️", layout="centered")
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }

    .stApp {
        background-color: #F4F7F1;
    }

    h1 {
        color: #3D6B4F;
        font-weight: 700;
        font-size: 2.4rem;
    }

    p, .stMarkdown {
        color: #4A5D4E;
    }

    /* Kotak upload file */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #E8F0E3;
        border: 2px dashed #A8C9A1;
        border-radius: 16px;
    }

    /* Tombol browse files */
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #7CAE7A;
        color: white;
        border-radius: 8px;
        border: none;
    }

    /* Kotak hasil sukses (Healthy) */
    div[data-testid="stAlertContainer"] {
        border-radius: 14px;
        border-left: 6px solid #6BA368;
        padding: 1rem 1.2rem;
    }

    /* Progress bar */
    .stProgress > div > div > div > div {
        background-color: #7CAE7A;
    }

    /* Expander "Tentang Model" */
    [data-testid="stExpander"] {
        background-color: #EEF3EA;
        border-radius: 12px;
        border: 1px solid #D3E4CE;
    }

    /* Gambar upload biar ada rounded corner */
    [data-testid="stImage"] img {
        border-radius: 14px;
    }
</style>
""", unsafe_allow_html=True)
st.markdown('<h1>🌶️ Sistem Deteksi Penyakit <span style="color:#7CAE7A;">Tanaman Cabai</span></h1>', unsafe_allow_html=True)
st.write("Upload foto cabai untuk mendeteksi apakah sehat atau terindikasi penyakit.")

uploaded_file = st.file_uploader("Pilih gambar cabai...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Gambar yang diupload", use_container_width=True)

    with st.spinner("Menganalisis gambar..."):
        img_resized = image.resize((224, 224))
        img_array = tf.keras.utils.img_to_array(img_resized)
        img_array = tf.expand_dims(img_array, 0)

        prediction = model.predict(img_array)[0][0]
        predicted_class = class_names[1] if prediction > 0.5 else class_names[0]
        confidence = prediction if prediction > 0.5 else 1 - prediction

    if predicted_class == "Healthy":
        st.success(f"### ✅ Hasil: {predicted_class}")
    else:
        st.error(f"### ⚠️ Hasil: {predicted_class}")

    st.write(f"Tingkat keyakinan model: **{confidence:.2%}**")
    st.progress(float(confidence))

with st.expander("ℹ️ Tentang Model"):
    st.write("Model ini menggunakan arsitektur MobileNetV2 (transfer learning) yang dilatih menggunakan dataset Chili Plant Disease Detection dari Kaggle.")
    st.image('assets/grafik_akurasi.png', caption="Grafik akurasi training")