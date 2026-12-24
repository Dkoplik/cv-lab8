"""Веб-интерфейс поиска похожих изображений."""

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.features import encode_bovw, extract_sift, load_kmeans
from src.search import ImageSearcher

MODEL_PATH = "models/kmeans.pkl"
CSV_PATH = "models/image_index.csv"
NPY_PATH = "models/image_vectors.npy"


@st.cache_resource
def load_resources():
    for p in (MODEL_PATH, CSV_PATH, NPY_PATH):
        if not Path(p).exists():
            st.error(
                f"Не найден артефакт: {p}. Сначала выполните офлайн-этапы "
                f"(`python -m src.train_vocab` и `python -m src.build_index`)."
            )
            st.stop()
    kmeans = load_kmeans(MODEL_PATH)
    searcher = ImageSearcher(CSV_PATH, NPY_PATH)
    return kmeans, searcher


def main():
    st.set_page_config(page_title="Поиск похожих изображений", layout="wide")
    st.title("Поиск похожих изображений (SIFT + BoW + K-Means)")
    st.caption("Загрузите изображение — система вернёт K наиболее похожих из базы.")

    kmeans, searcher = load_resources()

    uploaded = st.file_uploader(
        "Выберите изображение",
        type=["png", "jpg", "jpeg", "webp", "tiff"],
    )
    k = st.slider("Сколько похожих вернуть (K)", 1, 20, 5)

    if uploaded is None:
        st.info("Изображение не загружено.")
        return

    image = Image.open(uploaded).convert("RGB")
    image = ImageOps.exif_transpose(image)
    st.image(image, caption="Запрос", width=320)

    if not st.button("Найти похожие"):
        return

    with st.spinner("Извлекаю признаки и ищу..."):
        bgr = np.array(image)[:, :, ::-1]
        descriptors = extract_sift(bgr)
        if len(descriptors) == 0:
            st.warning("На изображении не найдено ключевых точек SIFT.")
            return
        query_vec = encode_bovw(descriptors, kmeans)
        results = searcher.search(query_vec, k=k)

    st.subheader(f"Топ-{len(results)} похожих изображений")
    cols = st.columns(5)
    for i, r in enumerate(results):
        with cols[i % 5]:
            p = Path(r["image_path"])
            if p.exists():
                st.image(str(p))
            else:
                st.write(p.name)
            st.caption(f"sim={r['cosine_similarity']:.3f} · id={r['id']}")


if __name__ == "__main__":
    main()
