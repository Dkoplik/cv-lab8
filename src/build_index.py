"""Офлайн-индексация базы: BoW-вектор для каждого изображения + таблица путей."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.features import encode_bovw, extract_sift, load_image, load_kmeans

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-dir", default="data/db_images")
    ap.add_argument("--model", default="models/kmeans.pkl")
    ap.add_argument("--output-csv", default="models/image_index.csv")
    ap.add_argument("--output-npy", default="models/image_vectors.npy")
    args = ap.parse_args()

    print(f"Загружаю модель {args.model} ...")
    kmeans = load_kmeans(args.model)
    print(f"      K = {kmeans.n_clusters}")

    files = sorted(
        p for p in Path(args.db_dir).rglob("*") if p.suffix.lower() in IMG_EXT
    )
    print(f"Найдено изображений: {len(files)}")

    rows = []
    vectors = []
    for i, p in enumerate(tqdm(files, desc="Кодирую базу")):
        try:
            img = load_image(p)
            desc = extract_sift(img)
            vec = encode_bovw(desc, kmeans)
            vectors.append(vec)
            rows.append(
                {
                    "id": i,
                    "image_path": str(p),
                    "n_keypoints": int(len(desc)),
                    # Вектор в CSV — как строка (формально требование ТЗ).
                    "vector": " ".join(f"{x:.6g}" for x in vec),
                }
            )
        except Exception as e:
            print(f"Пропускаю {p}: {e}")

    if not rows:
        raise RuntimeError("Не удалось проиндексировать ни одно изображение.")

    df = pd.DataFrame(rows)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output_csv, index=False)
    np.save(args.output_npy, np.vstack(vectors).astype(np.float32))

    print(f"Готово. Проиндексировано {len(df)} изображений.")
    print(f"  CSV: {args.output_csv}")
    print(f"  NPY: {args.output_npy}")


if __name__ == "__main__":
    main()
