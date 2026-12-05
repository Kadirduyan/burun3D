"""Dokulu kafanin 6 standart gorunumden NumPy/OpenCV render'i (onizleme + pafta).

Hizalanmis uzay: x kisinin solu, y yukari, z ileri. Gorunum kurali fotograflarla ayni:
+45 / +90 = burun goruntunun sagina bakar; "bottom" = alttan (burun delikleri gorunur).
"""
from __future__ import annotations

import cv2
import numpy as np

from .camera import Camera, init_rotation
from .raster import rasterize

STD_VIEWS = {  # ad: (yaw, pitch)
    "front": (0, 0), "right45": (45, 0), "left45": (-45, 0),
    "right90": (90, 0), "left90": (-90, 0), "bottom": (0, 65),
}
VIEW_LABEL = {"front": "Ön 0°", "right45": "Sağ çapraz +45°", "left45": "Sol çapraz −45°",
              "right90": "Sağ profil +90°", "left90": "Sol profil −90°", "bottom": "Alt"}


def view_camera(verts: np.ndarray, view: str, size: int = 768, fov_m: float = 0.30,
                center: np.ndarray | None = None) -> Camera:
    yaw, pitch = STD_VIEWS[view]
    R = init_rotation(yaw, pitch)
    c = center if center is not None else np.array([0.0, -0.035, 0.02])   # goz ortasinin biraz alti
    d = 1.2
    f = size * d / fov_m
    t = -R @ c + np.array([0, 0, d])
    return Camera(R, t, f, size, size, view)


def render(verts: np.ndarray, faces: np.ndarray, vt: np.ndarray, ft: np.ndarray, tex_bgr: np.ndarray,
           cam: Camera, bg: int = 245, shade: float = 0.25, crop=None, zoom: float = 1.0) -> np.ndarray:
    """crop=(x0, y0, w, h) kamera pikselinde: yalniz o kutu, zoom kat buyutulmus (yakin plan, ucuz)."""
    p2, z = cam.project(verts)
    if crop is not None:
        x0, y0, cw, ch = crop
        p2 = (p2 - np.array([x0, y0])) * zoom
        W, H = int(round(cw * zoom)), int(round(ch * zoom))
    else:
        H, W = cam.height, cam.width
    fid, bary, _ = rasterize(p2, z, faces, H, W)
    img = np.full((H, W, 3), bg, np.uint8)
    m = fid >= 0
    if not m.any():
        return img
    f = fid[m]
    b = bary[m]
    uv = (vt[ft[f]] * b[:, :, None]).sum(1)
    th, tw = tex_bgr.shape[:2]
    mx = (uv[:, 0] * tw - 0.5).astype(np.float32).reshape(-1, 1)
    my = ((1 - uv[:, 1]) * th - 0.5).astype(np.float32).reshape(-1, 1)
    col = np.zeros((len(f), 3), np.float32)
    step = 30000
    for i in range(0, len(f), step):
        col[i:i + step] = cv2.remap(tex_bgr, mx[i:i + step], my[i:i + step], cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)
    if shade > 0:  # hafif lambert (kamera isigi): hacim algisi
        tri = verts[faces[f]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        P = (tri * b[:, :, None]).sum(1)
        v = cam.position()[None] - P
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        lam = np.clip((n * v).sum(1), 0, 1)
        col *= ((1 - shade) + shade * lam)[:, None]
    img[m] = np.clip(col, 0, 255).astype(np.uint8)
    return img


def render_all(verts, faces, vt, ft, tex_bgr, size: int = 768) -> dict[str, np.ndarray]:
    return {v: render(verts, faces, vt, ft, tex_bgr, view_camera(verts, v, size)) for v in STD_VIEWS}


def put_label(img: np.ndarray, text: str) -> np.ndarray:
    """Turkce karakterli etiket (PIL ile)."""
    from PIL import Image, ImageDraw, ImageFont

    pil = Image.fromarray(img[..., ::-1])
    d = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", max(16, img.shape[0] // 28))
    except OSError:
        font = ImageFont.load_default()
    d.rectangle([0, 0, img.shape[1], max(26, img.shape[0] // 18)], fill=(255, 255, 255))
    d.text((8, 2), text, fill=(20, 40, 60), font=font)
    return np.asarray(pil)[..., ::-1].copy()


def contact_sheet(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * h, cols * w, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = cv2.resize(t, (w, h))
    return sheet
