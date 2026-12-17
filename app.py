"""
Aplikasi web klasifikasi jenis sampah (Streamlit)
Model : EfficientNet-B0 (transfer learning), 6 kelas
Jalankan lokal : streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_sampah_efficientnetb0.keras"
CLASS_PATH = BASE_DIR / "class_names.json"
IMG_SIZE = (224, 224)          # sama dengan ukuran saat pelatihan
LOW_CONFIDENCE = 0.60          # di bawah ini hasil dianggap kurang yakin

# Nama tampilan dan saran singkat per kelas (urutan nama kelas diambil dari class_names.json)
INFO = {
    "battery":    ("Baterai", "Termasuk limbah berbahaya (B3). Jangan dibuang ke tempat sampah biasa; serahkan ke titik pengumpulan baterai bekas."),
    "biological": ("Sampah Organik", "Sisa makanan atau bahan hayati. Dapat dikomposkan."),
    "cardboard":  ("Kardus", "Dapat didaur ulang. Lipat dan jaga tetap kering."),
    "metal":      ("Logam", "Dapat didaur ulang. Bilas lalu kumpulkan terpisah."),
    "paper":      ("Kertas", "Dapat didaur ulang. Pisahkan dari sampah basah."),
    "plastic":    ("Plastik", "Dapat didaur ulang. Bilas dan pisahkan sesuai jenisnya."),
}


@st.cache_resource(show_spinner="Memuat model...")
def load_model_and_classes():
    """Memuat model dan daftar kelas sekali saja (di-cache oleh Streamlit)."""
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names


def preprocess(image: Image.Image) -> np.ndarray:
    """Ubah gambar menjadi batch (1, 224, 224, 3) bertipe float32, rentang piksel 0-255.
    Tidak dibagi 255, karena EfficientNet sudah menskalakan sendiri di dalam modelnya."""
    image = ImageOps.exif_transpose(image)      # perbaiki orientasi foto dari HP
    image = image.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    arr = np.asarray(image, dtype="float32")
    return np.expand_dims(arr, axis=0)


def predict(model, image: Image.Image) -> np.ndarray:
    """Mengembalikan vektor probabilitas untuk tiap kelas."""
    return model.predict(preprocess(image), verbose=0)[0]


def main():
    st.set_page_config(page_title="Klasifikasi Jenis Sampah", page_icon="♻️")
    st.title("♻️ Klasifikasi Jenis Sampah")
    st.write(
        "Unggah foto sampah, lalu model **EfficientNet-B0** akan menebak jenisnya. "
        "Model hanya mengenali 6 kelas: baterai, sampah organik, kardus, logam, kertas, dan plastik."
    )

    if not MODEL_PATH.exists() or not CLASS_PATH.exists():
        st.error("File model atau class_names.json tidak ditemukan. "
                 "Pastikan keduanya berada satu folder dengan app.py.")
        st.stop()

    model, class_names = load_model_and_classes()

    sumber = st.radio("Sumber gambar", ["Unggah file", "Ambil foto dengan kamera"], horizontal=True)
    if sumber == "Unggah file":
        file = st.file_uploader("Pilih foto (JPG atau PNG)", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Ambil foto sampah")

    if file is None:
        st.info("Belum ada gambar. Unggah atau ambil foto untuk memulai.")
        return

    image = Image.open(file)
    st.image(image, caption="Gambar yang dianalisis", use_container_width=True)

    with st.spinner("Menganalisis gambar..."):
        probs = predict(model, image)

    idx = int(np.argmax(probs))
    kelas = class_names[idx]
    nama, saran = INFO.get(kelas, (kelas, ""))
    conf = float(probs[idx])

    st.subheader(f"Hasil: {nama}")
    st.metric("Tingkat keyakinan", f"{conf:.1%}")
    if conf < LOW_CONFIDENCE:
        st.warning("Keyakinan model rendah. Foto mungkin kurang jelas atau bukan salah satu dari 6 kelas yang dikenali.")
    if saran:
        st.success(saran)

    st.write("**Probabilitas semua kelas**")
    df = pd.DataFrame({
        "Kelas": [INFO.get(k, (k, ""))[0] for k in class_names],
        "Probabilitas": probs,
    }).set_index("Kelas")
    st.bar_chart(df)

    st.caption("Catatan: model dilatih pada dataset Garbage Classification (Kaggle) dengan 6 kelas. "
               "Hasil pada foto di lapangan bisa berbeda dari akurasi pengujian.")


if __name__ == "__main__":
    main()
