"""MediaPipe Selfie Multiclass (256x256) segmentasyonu: kafa/kisi siluet maskesi.

Siniflar: 0 arka plan, 1 sac, 2 vucut derisi, 3 yuz derisi, 4 giysi, 5 diger (aksesuar).
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from ..config import MP_SELFIE_MULTICLASS

BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = range(6)


class Segmenter:
    def __init__(self, model_path: str | Path = MP_SELFIE_MULTICLASS):
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision

        if not Path(model_path).exists():
            raise FileNotFoundError(f"{model_path} yok -> python tools/download_models.py")
        opts = vision.ImageSegmenterOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE, output_category_mask=True, output_confidence_masks=False)
        self._seg = vision.ImageSegmenter.create_from_options(opts)
        self._lock = threading.Lock()

    def close(self):
        self._seg.close()

    def categories(self, bgr: np.ndarray, max_side: int = 1024) -> np.ndarray:
        """(H,W) uint8 sinif haritasi, orijinal cozunurlukte."""
        import mediapipe as mp

        h, w = bgr.shape[:2]
        s = min(1.0, max_side / max(h, w))
        small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else bgr
        rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        with self._lock:
            res = self._seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        cat = res.category_mask.numpy_view().copy()
        if cat.ndim == 3:
            cat = cat[..., 0]
        return cv2.resize(cat, (w, h), interpolation=cv2.INTER_NEAREST)


def person_mask(cat: np.ndarray) -> np.ndarray:
    """Arka plan disindaki her sey (profil silueti icin)."""
    m = (cat != BACKGROUND).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:  # en buyuk bilesen
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == k).astype(np.uint8)
    return m


def skin_hair_mask(cat: np.ndarray) -> np.ndarray:
    """Dokuya renk verebilecek pikseller (giysi/arka plan haric)."""
    return np.isin(cat, [HAIR, BODY_SKIN, FACE_SKIN, OTHER]).astype(np.uint8)
