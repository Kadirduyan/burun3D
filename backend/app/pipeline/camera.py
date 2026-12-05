"""Perspektif kamera (OpenCV kurali: x saga, y asagi, z ileri).

FLAME uzayi: y yukari, yuz +z'ye bakar. On kamera R0 = diag(1,-1,-1).
Gorunum yaw'i (+ = burun goruntunun sagina) kafa Ry(yaw) ile donmus gibi modellenir.
Koordinatlar goruntunun uzun kenarina (S) bolunmus "normalize" piksel: u_n = (u - cx) / S.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

R_FLIP = np.diag([1.0, -1.0, -1.0])


def rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def rot_z(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def init_rotation(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """Dunya(FLAME) -> kamera rotasyonu."""
    return R_FLIP @ rot_z(-roll) @ rot_y(yaw) @ rot_x(-pitch)


@dataclass
class Camera:
    R: np.ndarray            # (3,3) dunya -> kamera
    t: np.ndarray            # (3,)
    f: float                 # odak, piksel
    width: int
    height: int
    name: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def S(self) -> float:
        return float(max(self.width, self.height))

    @property
    def center(self) -> np.ndarray:
        return np.array([self.width / 2.0, self.height / 2.0])

    def to_cam(self, X: np.ndarray) -> np.ndarray:
        return X @ self.R.T + self.t

    def project(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N,3) dunya -> (N,2) piksel, (N,) derinlik."""
        Xc = self.to_cam(X)
        z = Xc[:, 2]
        uv = self.f * Xc[:, :2] / np.maximum(z[:, None], 1e-6) + self.center
        return uv, z

    def position(self) -> np.ndarray:
        """Kamera merkezi dunya koordinatinda."""
        return -self.R.T @ self.t

    def to_dict(self) -> dict:
        return {"name": self.name, "R": self.R.tolist(), "t": self.t.tolist(), "f": self.f,
                "width": self.width, "height": self.height, **self.meta}


def axis_angle_to_matrix(r: torch.Tensor) -> torch.Tensor:
    """(3,) -> (3,3), farklilasabilir."""
    theta = torch.linalg.norm(r) + 1e-12
    k = r / theta
    K = torch.stack([torch.stack([torch.zeros((), device=r.device), -k[2], k[1]]),
                     torch.stack([k[2], torch.zeros((), device=r.device), -k[0]]),
                     torch.stack([-k[1], k[0], torch.zeros((), device=r.device)])])
    eye = torch.eye(3, device=r.device, dtype=r.dtype)
    return eye + torch.sin(theta) * K + (1 - torch.cos(theta)) * (K @ K)


def project_t(X: torch.Tensor, R: torch.Tensor, t: torch.Tensor, f_n: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize projeksiyon (merkez 0, olcek S). Donus: (N,2), (N,) derinlik."""
    Xc = X @ R.T + t
    z = Xc[:, 2].clamp(min=1e-4)
    return f_n * Xc[:, :2] / z[:, None], z
