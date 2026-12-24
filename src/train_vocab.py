"""Офлайн-обучение словаря визуальных слов (K-Means на SIFT-дескрипторах)."""

import argparse
import pickle
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from tqdm import tqdm

from src.features import extract_sift, load_image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}


def collect_descriptors(image_dir: Path) -> np.ndarray:
    all_descs = []
    files = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
    for p in tqdm(files, desc="Извлечение SIFT"):
        try:
            img = load_image(p)
            d = extract_sift(img)
            if len(d):
                all_descs.append(d)
        except Exception as e:
            print(f"Пропускаю {p}: {e}")

    if not all_descs:
        raise RuntimeError(
            "Не найдено ни одного дескриптора — проверьте папку с данными."
        )
    return np.vstack(all_descs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", default="data/train_images")
    ap.add_argument("--output", default="models/kmeans.pkl")
    ap.add_argument("--n-clusters", type=int, default=1024)
    ap.add_argument("--max-descriptors", type=int, default=200_000)
    ap.add_argument("--random-state", type=int, default=42)
    args = ap.parse_args()

    print(f"[1/4] Читаю изображения из {args.train_dir} ...")
    all_desc = collect_descriptors(Path(args.train_dir))
    print(f"      Всего дескрипторов: {len(all_desc)}")

    print(f"[2/4] Случайно сэмплирую до {args.max_descriptors} точек ...")
    rng = np.random.default_rng(args.random_state)
    if len(all_desc) > args.max_descriptors:
        idx = rng.choice(len(all_desc), args.max_descriptors, replace=False)
        all_desc = all_desc[idx]
    print(f"      Использую дескрипторов: {len(all_desc)}")

    print(f"[3/4] Обучаю MiniBatchKMeans (K={args.n_clusters}) ...")
    km = MiniBatchKMeans(
        n_clusters=args.n_clusters,
        batch_size=2048,
        n_init=3,
        random_state=args.random_state,
        verbose=0,
    )
    km.fit(all_desc)

    print(f"[4/4] Сохраняю модель в {args.output} ...")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(km, f)
    print("Готово.")


if __name__ == "__main__":
    main()
