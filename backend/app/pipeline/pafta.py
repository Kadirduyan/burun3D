"""Sunucu tarafi pafta: model tamamlaninca oturum klasorune 6 gorunum + olcumler (PNG + PDF) yazilir.

Kuyrukta (Kisi 1 -> 2 -> 3) her kisinin klasorunde kullanici arayuzu acmadan da GLB + JSON + pafta bulunur.
Kamera, arayuzdeki 6 standart gorunumle ayni (frontend/js/viewer.js STD_VIEWS: FOV 22, uzaklik 0.62 m, hedef
nasion-pronasale ortasi). Duzenleme yapilinca arayuz oncesi/sonrasi paftasini ayrica exports/ altina kaydeder.
"""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera
from .render import render

STD_VIEWS = [("front", "Ön", 0, 0), ("right45", "Sağ 45°", 45, 0), ("left45", "Sol 45°", -45, 0),
             ("right90", "Sağ profil", 90, 0), ("left90", "Sol profil", -90, 0), ("bottom", "Alt", 0, -65)]
FOV, DIST = 22.0, 0.62


def look_at(C: np.ndarray, target: np.ndarray, size: int, name: str) -> Camera:
    f = target - C
    f = f / np.linalg.norm(f)
    up = np.array([0.0, 1.0, 0.0])
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-6:
        r = np.array([1.0, 0, 0])
    r = r / np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    focal = (size / 2) / np.tan(np.radians(FOV / 2))
    return Camera(R, -R @ C, focal, size, size, name)


def view_cameras(target: np.ndarray, size: int) -> list[tuple[str, str, Camera]]:
    out = []
    for vid, label, yaw, pitch in STD_VIEWS:
        y, p = np.radians(yaw), np.radians(pitch)
        off = np.array([-np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)]) * DIST
        out.append((vid, label, look_at(target + off, target, size, vid)))
    return out


def _measures(V: np.ndarray, mv: dict) -> list[tuple[str, str]]:
    from ..nose.profile import angle2

    def d(a, b):
        return f"{np.linalg.norm(V[mv[a]] - V[mv[b]]) * 1000:.1f} mm".replace(".", ",")

    def a(p, o, q):
        return f"{angle2(V[mv[p]], V[mv[o]], V[mv[q]]):.1f}°".replace(".", ",")
    rows = [("Burun uzunluğu (nasion–uç)", d("nasion", "pronasale")),
            ("Uç çıkıklığı (subnasale–uç)", d("subnasale", "pronasale")),
            ("Nazofrontal açı", a("glabella", "nasion", "pronasale")),
            ("Nazolabial açı", a("columella_tan" if "columella_tan" in mv else "pronasale", "subnasale", "labrale_sup")),
            ("Kanat genişliği", d("alar_l", "alar_r")),
            ("Uç genişliği", d("tip_l", "tip_r"))]
    return rows


def _text(img, lines, x, y, size=22, color=(20, 40, 60), bold=False):
    from PIL import Image, ImageDraw, ImageFont

    pil = Image.fromarray(img[..., ::-1])
    dr = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    for i, s in enumerate(lines):
        dr.text((x, y + i * int(size * 1.45)), s, fill=color[::-1], font=font)
    img[:] = np.asarray(pil)[..., ::-1]


def build(verts, faces, vt, ft, tex, measure: dict, title: str, size: int = 520) -> np.ndarray:
    mv = measure
    tgt = 0.5 * (verts[mv["nasion"]] + verts[mv["pronasale"]]) + np.array([0, -0.01, -0.02])
    tiles = []
    for vid, label, cam in view_cameras(tgt, size):
        im = render(verts, faces, vt, ft, tex, cam, bg=245, shade=0.25)
        cv2.rectangle(im, (0, 0), (size, 34), (255, 255, 255), -1)
        _text(im, [label], 10, 6, 22, (100, 120, 20), bold=True)
        tiles.append(im)
    gap, head, foot = 8, 70, 330
    W = 6 * size + 7 * gap
    H = head + size + foot
    page = np.full((H, W, 3), 255, np.uint8)
    page[:head] = (91, 74, 12)    # koyu petrol (BGR)
    _text(page, [title], 20, 18, 32, (255, 255, 255), bold=True)
    for k, im in enumerate(tiles):
        x = gap + k * (size + gap)
        page[head:head + size, x:x + size] = im
    y = head + size + 20
    _text(page, ["Ölçümler (düzenlenmemiş model)"], 20, y, 26, (20, 40, 60), bold=True)
    rows = _measures(verts, mv)
    _text(page, [f"{n}: {v}" for n, v in rows[:3]], 20, y + 45, 24)
    _text(page, [f"{n}: {v}" for n, v in rows[3:]], W // 3, y + 45, 24)
    _text(page, ["Değerler modelde birebir mm/derece; mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla kalibre.",
                 "Düzenleme sonrası (öncesi/sonrası) pafta arayüzden indirilir ve exports/ klasörüne kaydedilir."],
          20, H - 75, 20, (90, 100, 110))
    return page


def write_pdf(page_bgr: np.ndarray, path: Path, quality: int = 90) -> None:
    """Tek sayfa A4 yatay PDF, gomulu JPEG (DCTDecode). Harici kutuphane yok."""
    ok, jpg = cv2.imencode(".jpg", page_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    jpg = jpg.tobytes()
    h, w = page_bgr.shape[:2]
    PW, PH = 842.0, 595.0
    s = min((PW - 40) / w, (PH - 40) / h)
    dw, dh = w * s, h * s
    x0, y0 = (PW - dw) / 2, (PH - dh) / 2
    content = f"q {dw:.2f} 0 0 {dh:.2f} {x0:.2f} {y0:.2f} cm /Im0 Do Q".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PW:.0f} {PH:.0f}] /Resources << /XObject << /Im0 4 0 R >> >> "
            f"/Contents 5 0 R >>".encode(),
            f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 "
            f"/Filter /DCTDecode /Length {len(jpg)} >>\nstream\n".encode() + jpg + b"\nendstream",
            f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream"]
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(buf.tell())
        buf.write(f"{i} 0 obj\n".encode() + o + b"\nendobj\n")
    xref = buf.tell()
    buf.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for o in offs:
        buf.write(f"{o:010d} 00000 n \n".encode())
    buf.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    Path(path).write_bytes(buf.getvalue())


def write_session_pafta(out_dir: Path, verts, faces, vt, ft, tex, measure: dict, title: str) -> dict:
    page = build(verts, faces, vt, ft, tex, measure, title)
    out_dir = Path(out_dir)
    cv2.imencode(".png", page)[1].tofile(str(out_dir / "pafta.png"))
    write_pdf(page, out_dir / "pafta.pdf")
    return {"png": "pafta.png", "pdf": "pafta.pdf", "size": [int(page.shape[1]), int(page.shape[0])]}
