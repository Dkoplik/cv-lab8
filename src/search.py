"""Поиск ближайших BoW-векторов по косинусному расстоянию."""

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


class ImageSearcher:
    def __init__(self, csv_path: str, npy_path: str, default_k: int = 10):
        self.df = pd.read_csv(csv_path)
        self.vectors = np.load(npy_path).astype(np.float32)
        if len(self.df) != len(self.vectors):
            raise ValueError("Число строк в CSV и векторов в .npy не совпадает.")
        self.default_k = default_k
        # brute + cosine — штатный способ для гистограмм BoW.
        self.nn = NearestNeighbors(
            n_neighbors=min(default_k, len(self.vectors)),
            metric="cosine",
            algorithm="brute",
        )
        self.nn.fit(self.vectors)

    def search(self, query_vector: np.ndarray, k: int | None = None) -> list[dict]:
        k = int(min(k or self.default_k, len(self.vectors)))
        q = query_vector.astype(np.float32).reshape(1, -1)
        distances, indices = self.nn.kneighbors(q, n_neighbors=k)

        results = []
        for rank, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            row = self.df.iloc[idx]
            results.append(
                {
                    "rank": rank + 1,
                    "id": int(row["id"]),
                    "image_path": str(row["image_path"]),
                    "cosine_distance": float(dist),
                    "cosine_similarity": float(1.0 - dist),
                }
            )
        return results
