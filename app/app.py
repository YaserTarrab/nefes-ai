"""Nefes AI web arayüzü.

Çalıştırma (proje kök dizininden):
    streamlit run app/app.py
"""

import sys
from pathlib import Path

import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import CLASS_NAMES  # noqa: E402
from src.gradcam import explain, fit, load_model, overlay_heatmap  # noqa: E402

CHECKPOINT_DIR = ROOT / "checkpoints"
DEFAULT_MODEL = "efficientnet_b0_best.pth"

st.set_page_config(page_title="Nefes AI", page_icon="🫁", layout="wide")


@st.cache_resource(show_spinner="Model yükleniyor...")
def get_model(path: str):
    return load_model(path)


# --------------------------------------------------------------------------- #
# Kenar çubuğu
# --------------------------------------------------------------------------- #
checkpoints = sorted(CHECKPOINT_DIR.glob("*.pth"))
if not checkpoints:
    st.error(
        "`checkpoints/` klasöründe model bulunamadı. "
        "Görev 03'te paylaşılan `.pth` dosyasını bu klasöre koyun."
    )
    st.stop()

names = [p.name for p in checkpoints]
with st.sidebar:
    st.header("Ayarlar")
    ckpt_name = st.selectbox(
        "Model", names, index=names.index(DEFAULT_MODEL) if DEFAULT_MODEL in names else 0
    )
    cam_choice = st.radio("Isı haritası", ["Tahmin edilen sınıf", *CLASS_NAMES])
    alpha = st.slider("Isı haritası opaklığı", 0.0, 1.0, 0.4, 0.05)

model, model_name = get_model(str(CHECKPOINT_DIR / ckpt_name))

# --------------------------------------------------------------------------- #
# Ana sayfa
# --------------------------------------------------------------------------- #
st.title("Nefes AI")
st.caption("Göğüs röntgeninde pnömoni tespiti ve Grad-CAM ile açıklanabilir analiz")

uploaded = st.file_uploader("Göğüs röntgeni yükleyin", type=["jpeg", "jpg", "png"])
if uploaded is None:
    st.info("Analiz için bir göğüs röntgeni görüntüsü seçin.")
    st.stop()

image = Image.open(uploaded)
class_idx = None if cam_choice == "Tahmin edilen sınıf" else CLASS_NAMES.index(cam_choice)

with st.spinner("Analiz ediliyor..."):
    result = explain(model, model_name, image, class_idx=class_idx)
overlay = overlay_heatmap(fit(image), result["cam"], alpha=alpha)

p_pneu = result["probs"]["PNEUMONIA"]
label = result["label"]

col_img, col_cam, col_res = st.columns([1, 1, 0.8])
with col_img:
    st.subheader("Röntgen")
    st.image(image.convert("RGB"), width="stretch")
with col_cam:
    st.subheader("Grad-CAM")
    st.image(overlay, width="stretch")
    st.caption(f"Isı haritası sınıfı: {result['cam_class']}")
with col_res:
    st.subheader("Sonuç")
    if label == "PNEUMONIA":
        st.error(f"**PNÖMONİ** — olasılık %{p_pneu * 100:.1f}")
    else:
        st.success(f"**NORMAL** — olasılık %{(1 - p_pneu) * 100:.1f}")
    st.progress(p_pneu, text=f"Pnömoni olasılığı: %{p_pneu * 100:.1f}")
    st.markdown(f"**Model:** `{model_name}`")
    st.caption(f"Giriş boyutu: {model.img_size} px · Karar eşiği: %{model.threshold * 100:.0f}")

st.divider()
st.caption(
    "Bu sistem araştırma ve eğitim amaçlıdır; tıbbi tanı aracı değildir. "
    "Model yalnızca 1–5 yaş çocuk göğüs röntgenleriyle eğitilmiştir."
)
