"""Yuz noktasi olmayan (profil) fotograflar icin kamera aramasi: aci + egim + olcek + kayma.

Neden: profil kamerasi nominal +-90 ve tum kisi maskesinden (govde dahil) olcekle kuruluyordu; burun ince ayari
yalniz orta cizgiyle yerel duzeltiyor. Orta cizgi duzlemsel oldugu icin 15-25 derecelik aci hatasini goremez.
Kisi 3'un iki "profil" fotografi da ~65-75 derece cekilmis: model geride/buyuk kaliyor, sac hacmi yanlis siluete
buyuyor, doku yanaga kulak, kafaya duvar bastiriyordu.

Skor (dusuk cozunurluk, 384 px): 0.5 * IoU(yuz bolgesi, segmentasyon YUZ TENI) + 0.5 * IoU(cene ustu kafa, kisi maskesi).
Kayma FFT capraz korelasyonla taranir. Yeni kamera ancak nominalden belirgin iyiyse (>= MIN_GAIN) kabul edilir.
Kafa sac hacmi oncesi (kel FLAME) kullanilir; sac kafa IoU'sunu olcegi buyutme yonunde iter, yuz IoU'su dengeler.
"""
from __future__ import annotations

import time

import cv2
import numpy as np
from scipy.signal import fftconvolve

from .camera import Camera, rot_x, rot_y
from .raster import rasterize

SIDE = 384
MIN_GAIN = 0.02
MAX_SHIFT = 40     # dusuk cozunurluk pikseli


class _Scorer:
    def __init__(self, verts, faces, masks, cam: Camera, person: np.ndarray, face_skin: np.ndarray):
        self.verts, self.faces, self.cam = verts, faces, cam
        self.s = SIDE / max(cam.width, cam.height)
        self.W, self.H = round(cam.width * self.s), round(cam.height * self.s)
        rs = lambda m: cv2.resize(m.astype(np.uint8), (self.W, self.H), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        self.person = rs(person)
        self.face_ph = rs(face_skin)
        fv = np.zeros(len(verts), bool)
        fv[masks["face"]] = True
        self.face_tri = fv[faces].all(1)
        nk = np.zeros(len(verts), bool)
        for k in ("neck", "boundary"):
            if k in masks:
                nk[masks[k]] = True
        self.head_tri = ~nk[faces].any(1)

    def render(self, R, t, k):
        X = self.verts @ R.T + t
        p = k * self.cam.f * self.s * X[:, :2] / X[:, 2:3] + np.array([self.W / 2, self.H / 2])
        fid, _, _ = rasterize(p, X[:, 2], self.faces, self.H, self.W)
        ok = fid >= 0
        f = np.maximum(fid, 0)
        return (ok & self.head_tri[f]).astype(np.float32), (ok & self.face_tri[f]).astype(np.float32)

    def score(self, R, t, k):
        A, B = self.render(R, t, k)
        rows = np.nonzero(B.any(1))[0]
        if len(rows) < 5 or A.sum() < 50:
            return -1.0, (0, 0), 0.0, 0.0
        P = self.person.copy()
        P[rows.max() + 1:] = 0          # cene alti (boyun/govde/giysi) karsilastirilmaz
        ih = fftconvolve(P, A[::-1, ::-1], mode="same")
        iff = fftconvolve(self.face_ph, B[::-1, ::-1], mode="same")
        cy, cx = self.H // 2, self.W // 2
        r = MAX_SHIFT
        ih = ih[cy - r:cy + r + 1, cx - r:cx + r + 1]
        iff = iff[cy - r:cy + r + 1, cx - r:cx + r + 1]
        iou_h = ih / (A.sum() + P.sum() - ih + 1e-6)
        iou_f = iff / (B.sum() + self.face_ph.sum() - iff + 1e-6)
        sc = 0.5 * iou_h + 0.5 * iou_f
        j = int(np.argmax(sc))
        dy, dx = np.unravel_index(j, sc.shape)
        # FFT 'same' merkez kaymasi: cift boyutta 1 px; kucuk sistematik ofset yerel ince ayarda duzelir
        return float(sc.flat[j]), (int(dx) - r, int(dy) - r), float(iou_h.flat[j]), float(iou_f.flat[j])


def _camera(cam: Camera, R, k, shift, s) -> Camera:
    """Olcek k (odak ayni, uzaklik / k) ve dusuk cozunurluk kaymasi -> yeni kamera."""
    t = cam.t.copy()
    z_c = float((cam.t[2]))
    t_new = t.copy()
    t_new[2] = z_c / k
    # kayma: piksel -> metre (yeni derinlikte)
    # p = k f X/Z + c ile ayni: kokun izdusumu k ile olceklenir (f t_x'/t_z' = k f t_x/t_z) -> t_x' = t_x
    t_new[0] = t[0] + shift[0] / s * t_new[2] / cam.f
    t_new[1] = t[1] + shift[1] / s * t_new[2] / cam.f
    return Camera(R, t_new, cam.f, cam.width, cam.height, cam.name, {**cam.meta, "profile_search": True})


def search_profile_camera(verts, faces, masks, cam: Camera, person: np.ndarray, face_skin: np.ndarray):
    """Donus: (kamera, bilgi). Iyilesme yoksa giris kamerasi."""
    t0 = time.perf_counter()
    sc = _Scorer(verts, faces, masks, cam, person, face_skin)
    base = sc.score(cam.R, cam.t, 1.0)
    best = (base[0], 0.0, 0.0, 1.0, base)

    def run(yaws, pitches, ks):
        nonlocal best
        for d in yaws:
            for pt in pitches:
                R = cam.R @ rot_y(d) @ rot_x(pt)
                for k in ks:
                    r = sc.score(R, cam.t, k)
                    if r[0] > best[0]:
                        best = (r[0], d, pt, k, r)

    run(range(-30, 31, 10), (0.0,), (0.65, 0.75, 0.85, 0.95, 1.05, 1.15))       # kaba
    d0, k0 = best[1], best[3]
    run(np.arange(d0 - 7.5, d0 + 7.6, 2.5), (-8.0, -4.0, 0.0, 4.0, 8.0), np.arange(k0 - 0.06, k0 + 0.061, 0.03))
    info = {"base_score": round(base[0], 4), "score": round(best[0], 4), "dyaw": float(best[1]),
            "dpitch": float(best[2]), "scale": round(float(best[3]), 3), "iou_head": round(best[4][2], 3),
            "iou_face": round(best[4][3], 3), "elapsed_s": round(time.perf_counter() - t0, 2)}
    if best[0] < base[0] + MIN_GAIN:
        info["accepted"] = False
        return cam, info
    R = cam.R @ rot_y(best[1]) @ rot_x(best[2])
    out = _camera(cam, R, best[3], best[4][1], sc.s)
    # dogrulama: yeni kamerayi kaymasiz yeniden puanla (donusum hatasini yakala)
    chk = sc.score(out.R, out.t, 1.0)
    info["check_score"] = round(chk[0], 4)
    info["check_shift"] = chk[1]
    if chk[0] < base[0] + MIN_GAIN / 2:
        info["accepted"] = False
        return cam, info
    info["accepted"] = True
    return out, info


def view_score(verts, faces, masks, cam: Camera, person: np.ndarray, face_skin: np.ndarray) -> dict:
    """Bir gorunumun modelle uyumu (ayni skor). Kayma = kameranin ne kadar yanlis yerlestigi (dusuk coz. px)."""
    sc = _Scorer(verts, faces, masks, cam, person, face_skin)
    r = sc.score(cam.R, cam.t, 1.0)
    return {"score": round(r[0], 4), "shift_px": round(float(np.hypot(*r[1])) / sc.s, 1),
            "iou_head": round(r[2], 3), "iou_face": round(r[3], 3)}
