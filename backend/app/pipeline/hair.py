"""Sac hacmi: yalniz FLAME sac derisi (scalp) koseleri normal boyunca kayar (fp32), ten+sac siluetine oturur.

Kayiplar (her gorunum, kamera sabit):
  - kenar (rim) koseleri: normali bakisa dik olan sac derisi koseleri, ten+sac maskesinin sinirina yapisir
    (isaretli uzaklik haritasi, grid_sample ile turevlenebilir)
  - tum sac derisi koseleri maske DISINA cikmaz (yalniz disari tasma cezalanir)
Duzenleme: kenar-Laplacian (sinirda 0'a baglanir), ||h||^2. Aralik: -15 .. +30 mm.
Yuz, burun ve kulak koseleri HIC degismez (burun araclari etkilenmez).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as Fnn
from scipy.spatial import cKDTree

from ..nose.regions import smoothstep
from .camera import Camera, project_t
from .fit import ViewObs
from .export import vertex_normals as vertex_normals_np

MM = 0.001
H_MIN, H_MAX = -25 * MM, 50 * MM   # on fotodaki kabarik sac (~3-5 cm); -40 profilde fark etmedi
HAIR_LAP = 0.03
FALLOFF = 15 * MM     # sac derisi sinirindan iceri yumusak gecis


@dataclass
class HairFitResult:
    verts: np.ndarray
    max_mm: float
    mean_mm: float
    views: list
    elapsed_s: float


def _signed_dt(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    return (cv2.distanceTransform(1 - m, cv2.DIST_L2, 3) - cv2.distanceTransform(m, cv2.DIST_L2, 3)).astype(np.float32)


def _sample(img_t, uv_px, W, H):
    g = torch.stack([uv_px[:, 0] / (W - 1) * 2 - 1, uv_px[:, 1] / (H - 1) * 2 - 1], 1)
    return Fnn.grid_sample(img_t[None, None], g[None, None], align_corners=True, mode="bilinear",
                           padding_mode="border")[0, 0, 0]


def fit_hair(verts: np.ndarray, faces: np.ndarray, masks: dict, views: list[ViewObs], cameras: dict[str, Camera],
             iters: int = 300, max_side: int = 640) -> HairFitResult:
    t0 = time.perf_counter()
    scalp = np.asarray(masks["scalp"])
    protect = np.zeros(len(verts), bool)
    for k in ("face", "nose", "left_ear", "right_ear", "left_eyeball", "right_eyeball"):
        if k in masks:
            protect[masks[k]] = True
    act = scalp[~protect[scalp]]
    inside = np.zeros(len(verts), bool)
    inside[act] = True
    d_out, _ = cKDTree(verts[~inside]).query(verts[act])
    w_np = smoothstep(d_out / FALLOFF)
    N_np = vertex_normals_np(verts, faces)[act]

    V0 = torch.tensor(verts[act], dtype=torch.float32)
    N = torch.tensor(N_np, dtype=torch.float32)
    w = torch.tensor(w_np, dtype=torch.float32)
    h = torch.zeros(len(act), requires_grad=True)

    # gorunumler: ten+sac maskesi (giysi/arka plan haric), kucuk cozunurlukte isaretli uzaklik
    terms, used = [], []
    for v in views:
        m = v.valid if v.valid is not None else v.mask
        cam = cameras.get(v.name)
        if m is None or cam is None:
            continue
        Hm, Wm = m.shape[:2]
        s = min(1.0, max_side / max(Hm, Wm))
        ms = cv2.resize(m.astype(np.uint8), (max(2, round(Wm * s)), max(2, round(Hm * s))), interpolation=cv2.INTER_NEAREST)
        # en buyuk bilesen (arka plandaki baska ten/sac lekeleri olmasin)
        n, lab, st, _ = cv2.connectedComponentsWithStats(ms)
        if n > 2:
            ms = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
        dt = torch.tensor(_signed_dt(ms))
        R = torch.tensor(cam.R, dtype=torch.float32)
        tt = torch.tensor(cam.t, dtype=torch.float32)
        cpos = torch.tensor(cam.position(), dtype=torch.float32)
        with torch.no_grad():   # kenar koseleri (sabit normallerle)
            dirv = Fnn.normalize(cpos[None] - V0, dim=1)
            ndot = (N * dirv).sum(1)
            rim = (ndot.abs() < 0.2)
            front = ndot > -0.2
        terms.append((dt, R, tt, cam.f * s, torch.tensor(cam.center, dtype=torch.float32) * s,
                      ms.shape[1], ms.shape[0], max(ms.shape), rim, front, v.weight))
        used.append(v.name)
    if not terms:
        return HairFitResult(verts, 0.0, 0.0, [], time.perf_counter() - t0)

    # Laplacian: aktif disi komsu -> 0
    pos = {int(a): i for i, a in enumerate(act)}
    e = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1), axis=0)
    e = e[inside[e[:, 0]] | inside[e[:, 1]]]
    n_act = len(act)
    E = torch.tensor([[pos.get(int(a), n_act), pos.get(int(b), n_act)] for a, b in e])

    opt = torch.optim.Adam([h], lr=1e-3)
    for _ in range(iters):
        opt.zero_grad()
        D = (h * w)[:, None] * N
        X = V0 + D
        tot = torch.zeros(())
        for dt, R, tt, f, c, W, H, S, rim, front, vw in terms:
            uv, _ = project_t(X, R, tt, torch.tensor(f))
            sd = _sample(dt, uv + c, W, H) / S
            l_rim = sd[rim].pow(2).mean() if bool(rim.any()) else 0.0
            l_out = torch.relu(sd[front]).pow(2).mean()
            tot = tot + vw * (l_rim + 0.5 * l_out)
        tot = tot / len(terms)
        hp = torch.cat([h * w, torch.zeros(1)])
        lap = (hp[E[:, 0]] - hp[E[:, 1]]).pow(2).mean() / (MM * MM)
        loss = 3000.0 * tot + HAIR_LAP * lap + 1e-4 * (h / MM).pow(2).mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            h.clamp_(H_MIN, H_MAX)
    with torch.no_grad():
        dd = (h * w).numpy()
    import os
    if os.environ.get("BURUN3D_HAIRDEBUG"):
        for dt, R, tt, f, c, W, H, S, rim, front, vw in terms:
            img = cv2.cvtColor(((dt.numpy() < 0) * 120).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            for X, col in ((V0, (0, 0, 255)), (V0 + (h * w)[:, None].detach() * N, (0, 255, 0))):
                uv, _ = project_t(X, R, tt, torch.tensor(f))
                uv = (uv + c).detach().numpy()
                for k, (x, y) in enumerate(uv):
                    cv2.circle(img, (int(x), int(y)), 2 if rim[k] else 1, col, -1)
            cv2.imwrite(os.path.join(os.environ["BURUN3D_HAIRDEBUG"], f"hair_{len(os.listdir(os.environ['BURUN3D_HAIRDEBUG'])):02d}.png"), img)
    out = verts.copy()
    out[act] = verts[act] + dd[:, None] * N_np
    return HairFitResult(out, float(np.abs(dd).max() / MM), float(np.abs(dd).mean() / MM), used,
                         time.perf_counter() - t0)
