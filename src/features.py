"""Извлечение SIFT-дескрипторов и кодирование изображения в BoW-вектор."""

import pickle
from pathlib import Path

import cv2
import numpy as np

_SIFT = None


def _get_sift():
    """Ленивая инициализация SIFT (один раз на процесс)."""
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create()
    return _SIFT


def load_image(path) -> np.ndarray:
    """Читает изображение в BGR. Бросает ValueError, если файл не читается."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {path}")
    return img


def extract_sift(image_bgr: np.ndarray) -> np.ndarray:
    """Возвращает массив дескрипторов (N, 128) float32. Может быть пустым."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    sift = _get_sift()
    _, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None or len(descriptors) == 0:
        return np.empty((0, 128), dtype=np.float32)
    return descriptors.astype(np.float32)


def encode_bovw(
    descriptors: np.ndarray,
    kmeans,
    normalize: bool = True,
) -> np.ndarray:
    """
    Кодирует дескрипторы в BoW-гистограмму длины n_clusters.
    Вектор L2-нормируется (если normalize=True), чтобы косинусное
    расстояние было корректным.
    """
    n_clusters = kmeans.n_clusters
    hist = np.zeros(n_clusters, dtype=np.float32)

    if descriptors is not None and len(descriptors) > 0:
        labels = kmeans.predict(descriptors)
        hist, _ = np.histogram(labels, bins=np.arange(n_clusters + 1))
        hist = hist.astype(np.float32)

    if normalize:
        norm = float(np.linalg.norm(hist))
        if norm > 0:
            hist /= norm
    return hist


def load_kmeans(path) -> "object":
    """Загружает обученную K-Means из pickle."""
    with open(path, "rb") as f:
        return pickle.load(f)
