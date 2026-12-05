"""Kulak oturtma: FLAME kulagi gercek kulaga gore 1-2 cm kayik kalinca yan fotodaki kulak dokusu kafanin
arkasina, model kulagina ise yanak/sakal dusuyordu ("cam kulak"). Her kulak icin oteleme (3B) + olcek (fp32).

Gozlem: kulagin UST ve ARKA dis kenari sac sinirina dayanir (alt kenar boyna, on kenar yanaga baglanir; yuz
teni siniri hedef alininca boyun siniri kulagi yanaga cekti). Kayiplar (kulagi yandan goren foto gorunumleri):
  - kenar: model kulaginin ust/arka dis kenar noktalari sac maskesinin sinirinda (isaretli uzaklik = 0)
  - sac disi: hicbir kulak noktasi sacin icinde degil
Uygulama: kulak koseleri tam, cevresi FALLOFF ile yumusak (burun, goz, yuz merkezi sabit).
Guvenlik: gorunum yoksa / kenar kaybi duzelmezse kulak oldugu gibi kalir.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from ..nose.regions import smoothstep
from .camera import Camera, project_t
from .fit import ViewObs
from .hair import _sample, _signed_dt
from .seg import HAIR

MM = 0.001
T_MAX = 20 * MM
S_MIN, S_MAX = 0.85, 1.30
FALLOFF = 25 * MM
N_BINS = 48


@dataclass
class EarFitResult:
    verts: np.ndarray
    ears: dict = field(default_factory=dict)
    elapsed_s: float = 0.0


def _largest(m: np.ndarray) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n > 2:
        return (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return (m > 0).astype(np.uint8)


def _rim(uv: np.ndarray, face_dir: np.ndarray) -> np.ndarray:
    """Projeksiyonun dis kenari (acisal kutularda en uzak nokta): yalniz ust ve arka (yuz ve alt kenar haric)."""
    c = uv.mean(0)
    d = uv - c
    ang = np.arctan2(d[:, 1], d[:, 0])
    r = np.linalg.norm(d, axis=1)
    bins = ((ang + np.pi) / (2 * np.pi) * N_BINS).astype(int) % N_BINS
    out = []
    for b in range(N_BINS):
        k = np.nonzero(bins == b)[0]
        if len(k) == 0:
            continue
        i = k[np.argmax(r[k])]
        u = d[i] / max(r[i], 1e-9)
        if u @ face_dir < 0.25 and u[1] < 0.3:      # goruntude y asagi: alt (kulak memesi) kenari disarida
            out.append(i)
    return np.array(out, int)


def fit_ears(verts: np.ndarray, masks: dict, views: list[ViewObs], cameras: dict[str, Camera],
             iters: int = 150, max_side: int = 800) -> EarFitResult:
    t0 = time.perf_counter()
    out = verts.copy()
    res = EarFitResult(out)
    nose_c = verts[masks["nose"]].mean(0) if "nose" in masks else verts.mean(0)
    head_c = verts.mean(0)
    protect = np.zeros(len(verts), bool)
    for k in ("nose", "left_eyeball", "right_eyeball", "lips"):
        if k in masks:
            protect[masks[k]] = True
    for side in ("left_ear", "right_ear"):
        if side not in masks:
            continue
        ear = np.asarray(masks[side])
        ec = verts[ear].mean(0)
        out_dir = (ec - head_c) * np.array([1.0, 0, 0])
        out_dir /= max(np.linalg.norm(out_dir), 1e-9)
        terms, used = [], []
        for v in views:
            cam = cameras.get(v.name)
            cat = getattr(v, "cat", None)
            if cam is None or cat is None or v.name.startswith("video"):
                continue
            to_cam = cam.position() - ec
            if out_dir @ (to_cam / np.linalg.norm(to_cam)) < 0.55:     # kulagi yandan gormuyor
                continue
            Hm, Wm = cat.shape[:2]
            s = min(1.0, max_side / max(Hm, Wm))
            hair = (cat == HAIR).astype(np.uint8)
            ms = cv2.resize(hair, (max(2, round(Wm * s)), max(2, round(Hm * s))), interpolation=cv2.INTER_NEAREST)
            ms = cv2.morphologyEx(_largest(ms), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            p2, _ = cam.project(verts[ear])
            p2 = p2 * s
            pn, _ = cam.project(nose_c[None])
            fd = pn[0] * s - p2.mean(0)
            fd /= max(np.linalg.norm(fd), 1e-9)
            rim = _rim(p2, fd)
            if len(rim) < 8:
                continue
            terms.append((torch.tensor(_signed_dt(ms)), torch.tensor(cam.R, dtype=torch.float32),
                          torch.tensor(cam.t, dtype=torch.float32), cam.f * s,
                          torch.tensor(cam.center, dtype=torch.float32) * s, ms.shape[1], ms.shape[0],
                          max(ms.shape), torch.tensor(rim)))
            used.append(v.name)
        info = {"views": used}
        if not terms:
            info["skipped"] = "kulagi yandan goren foto yok"
            res.ears[side] = info
            continue
        E0 = torch.tensor(verts[ear], dtype=torch.float32)
        C0 = E0.mean(0, keepdim=True)
        tr = torch.zeros(3, requires_grad=True)
        ls = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([tr, ls], lr=1e-3)

        def losses(X):
            lr_, li_ = 0.0, 0.0
            for dt, R, tt, f, c, W, H, S, rim in terms:
                uv, _ = project_t(X, R, tt, torch.tensor(f))
                sd = _sample(dt, uv + c, W, H) / S          # sac icinde negatif
                lr_ = lr_ + sd[rim].pow(2).mean()
                li_ = li_ + torch.relu(-sd).pow(2).mean()
            return lr_ / len(terms), li_ / len(terms)

        with torch.no_grad():
            r0, i0 = losses(E0)
        for _ in range(iters):
            opt.zero_grad()
            sc = torch.exp(ls)
            X = C0 + (E0 - C0) * sc + tr
            lr_, li_ = losses(X)
            loss = 3000.0 * (lr_ + 0.5 * li_) + 2.0 * (tr[0] / MM / 10).pow(2) + 0.02 * (tr / MM / 10).pow(2).sum() \
                + 5.0 * ls.pow(2).sum()
            loss.backward()
            opt.step()
            with torch.no_grad():
                tr.clamp_(-T_MAX, T_MAX)
                ls.clamp_(np.log(S_MIN), np.log(S_MAX))
        with torch.no_grad():
            sc = float(torch.exp(ls))
            X = C0 + (E0 - C0) * sc + tr
            r1, i1 = losses(X)
        T = tr.detach().numpy().astype(np.float64)
        info.update({"shift_mm": [round(float(x) / MM, 1) for x in T], "scale": round(sc, 3),
                     "rim_before": round(float(r0) * 1e4, 2), "rim_after": round(float(r1) * 1e4, 2)})
        if not float(r1) < 0.8 * float(r0):       # anlamli iyilesme yoksa dokunma
            info["skipped"] = "kenar kaybi iyilesmedi"
            res.ears[side] = info
            continue
        # yumusak uygulama: kulak tam, cevresi FALLOFF
        d, _ = cKDTree(verts[ear]).query(verts)
        w = 1.0 - smoothstep(d / FALLOFF)
        w[ear] = 1.0
        w[protect] = 0.0
        disp = (verts - ec) * (sc - 1.0) + T
        out = out + w[:, None] * disp
        res.ears[side] = info
    res.verts = out
    res.elapsed_s = time.perf_counter() - t0
    return res
