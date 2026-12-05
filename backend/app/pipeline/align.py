"""Hizalama + mutlak olcek.

- Goz cizgisi yatay (x ekseni), orta cizgi dikey; yuz +z'ye bakar; orijin = goz merkezlerinin ortasi.
- Olcek: goz bebekleri arasi ~63 mm kalibrasyonu (+-%8 ile sinirli). Sunumda sinir olarak soylenecek.
Ayni donusum kameralara da uygulanir (doku/karsilastirma tutarli kalsin).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import Camera

IPD_M = 0.063
SCALE_LIMIT = 0.08


@dataclass
class Alignment:
    R: np.ndarray      # (3,3)
    s: float
    t: np.ndarray      # (3,)  X' = s * R @ X + t
    ipd_before_mm: float
    ipd_after_mm: float

    def apply(self, X: np.ndarray) -> np.ndarray:
        return self.s * X @ self.R.T + self.t

    def apply_camera(self, cam: Camera) -> Camera:
        """X_cam = Rc X + tc,  X = R^T (X' - t)/s  ->  X_cam = (Rc R^T / s) X' + ..."""
        # olcek kameraya derinlik olarak tasinir: X_cam*s = Rc R^T X' + (s tc - Rc R^T t)
        R_new = cam.R @ self.R.T
        t_new = self.s * cam.t - R_new @ self.t
        return Camera(R_new, t_new, cam.f, cam.width, cam.height, cam.name, dict(cam.meta))

    def to_dict(self) -> dict:
        return {"R": self.R.tolist(), "s": self.s, "t": self.t.tolist(),
                "ipd_before_mm": round(self.ipd_before_mm, 2), "ipd_after_mm": round(self.ipd_after_mm, 2)}


def eye_centers(verts: np.ndarray, masks: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(sag goz, sol goz) merkezleri: goz kuresi maskelerinden. Kisinin sagi = -x."""
    a = verts[masks["right_eyeball"]].mean(0)
    b = verts[masks["left_eyeball"]].mean(0)
    return (a, b) if a[0] < b[0] else (b, a)


def compute_alignment(verts: np.ndarray, masks: dict[str, np.ndarray], calibrate_ipd: bool = True) -> Alignment:
    r_eye, l_eye = eye_centers(verts, masks)
    x = l_eye - r_eye
    ipd = float(np.linalg.norm(x))
    x /= ipd
    # orta cizgi: goz ortasindan yuz maskesinin alt (cene) orta noktasina; dik bileseni al
    face = verts[masks["face"]] if "face" in masks else verts
    mid = (l_eye + r_eye) / 2
    low = face[face[:, 1] < np.percentile(face[:, 1], 5)].mean(0)
    down = low - mid
    down -= x * (down @ x)
    y = -down / np.linalg.norm(down)
    z = np.cross(x, y)
    # FLAME'de yuz +z'ye bakar; yanlis yon olmasin
    nose_dir = verts[masks["nose"]].mean(0) - mid if "nose" in masks else np.array([0, 0, 1.0])
    if z @ nose_dir < 0:
        z, x = -z, -x
    R = np.stack([x, y, z])   # satirlar yeni eksenler
    s = 1.0
    if calibrate_ipd:
        s = float(np.clip(IPD_M / ipd, 1 - SCALE_LIMIT, 1 + SCALE_LIMIT))
    t = -s * R @ mid
    return Alignment(R, s, t, ipd * 1000, ipd * s * 1000)
