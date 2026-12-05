"""Kaba fit: FLAME sekil/ifade/cene + her gorunumun kamerasi, cok acili 2D landmark kaybi (fp32).

Girdi: her gorunum icin MediaPipe 478 noktasi (piksel), goruntu boyutu, kalite kontrolunden yaw/pitch.
Gomme (mediapipe_landmark_embedding.npz) 105 MediaPipe noktasini FLAME yuzeyine baglar.
Burun noktalari daha agir; kameraya arka cevirmis noktalarin agirligi dusurulur.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from .camera import Camera, axis_angle_to_matrix, init_rotation, project_t
from .flame import FLAME, LandmarkEmbedding, landmarks_3d, vertex_normals

# MediaPipe yuz agi: burun bolgesi indeksleri (agirlik x3)
NOSE_MP = {1, 2, 3, 4, 5, 6, 19, 20, 44, 45, 48, 49, 51, 59, 60, 64, 75, 79, 94, 97, 98, 99, 102, 114, 115,
           122, 125, 128, 129, 131, 134, 141, 168, 174, 188, 193, 195, 196, 197, 198, 203, 209, 217, 218,
           219, 220, 235, 236, 237, 238, 239, 240, 241, 242, 248, 250, 274, 275, 278, 279, 281, 289, 290,
           294, 305, 309, 326, 327, 328, 331, 343, 344, 351, 354, 357, 358, 360, 363, 370, 392, 399, 412,
           417, 419, 420, 437, 438, 439, 440, 455, 456, 457, 459, 460, 461, 462}
FACE_HEIGHT_M = 0.19   # alin-cene ~19 cm (baslangic uzakligi icin)
PHONE_F35 = 26.0       # EXIF yoksa: telefon ana kamerasi ~26 mm (35 mm esdegeri)
DIAG35 = 43.27         # 35 mm film kosegeni (mm)


SAT_YAW = 60.0   # MediaPipe yaw doyma esigi (derece)


def axis_angle_batch(r: torch.Tensor) -> torch.Tensor:
    """(V,3) -> (V,3,3) Rodrigues, farklilasabilir."""
    theta = torch.linalg.norm(r, dim=1, keepdim=True) + 1e-12
    k = r / theta
    z = torch.zeros_like(k[:, 0])
    K = torch.stack([torch.stack([z, -k[:, 2], k[:, 1]], 1), torch.stack([k[:, 2], z, -k[:, 0]], 1),
                     torch.stack([-k[:, 1], k[:, 0], z], 1)], 1)
    eye = torch.eye(3, device=r.device, dtype=r.dtype)[None]
    th = theta[:, :, None]
    return eye + torch.sin(th) * K + (1 - torch.cos(th)) * (K @ K)


def f_norm_from_35(f35: float, w: int, h: int) -> float:
    """35 mm esdeger odak -> uzun kenara normalize odak (kosegen esdegerligi; telefon 4:3 sensorde dogru)."""
    return float(f35) * float(np.hypot(w, h)) / DIAG35 / float(max(w, h))


def f35_from_norm(f_n: float, w: int, h: int) -> float:
    return float(f_n) * DIAG35 * float(max(w, h)) / float(np.hypot(w, h))


class NoFaceError(ValueError):
    """Kullaniciya gosterilecek Turkce mesajli hata (teknik onek yok)."""


@dataclass
class ViewObs:
    name: str
    landmarks: Optional[np.ndarray]   # (478,2+) piksel, yoksa None (profilde yuz bulunamadi)
    width: int
    height: int
    yaw: float
    pitch: float = 0.0
    weight: float = 1.0
    image: Optional[np.ndarray] = field(default=None, repr=False)   # BGR (doku icin)
    mask: Optional[np.ndarray] = field(default=None, repr=False)    # kisi siluet maskesi (uint8)
    valid: Optional[np.ndarray] = field(default=None, repr=False)   # dokuya renk verebilecek pikseller
    focal35: Optional[float] = None   # EXIF 35 mm esdeger odak (yoksa PHONE_F35 ile baslanir, fit optimize eder)
    cat: Optional[np.ndarray] = field(default=None, repr=False)     # segmentasyon siniflari (kulak oturtma)


@dataclass
class FitResult:
    shape: np.ndarray
    exp: np.ndarray
    jaw: np.ndarray
    verts: np.ndarray                 # (V,3) metre
    cameras: dict[str, Camera]
    lmk_err_px: dict[str, float]      # gorunum basi ortalama landmark hatasi (piksel)
    elapsed_s: float
    iters: int


PX = 1000.0  # kayip birimi: uzun kenari 1000 px olan goruntude piksel


def _robust(res: torch.Tensor, delta: float = 4.0) -> torch.Tensor:
    """res normalize koordinatta; PX ile piksele cevrilir, 4 px ustu dogrusal (MediaPipe aykirilari)."""
    r = res * PX
    return torch.nn.functional.huber_loss(r, torch.zeros_like(r), reduction="none", delta=delta)


def fit_flame(flame: FLAME, emb: LandmarkEmbedding, views: list[ViewObs], iters_cam: int = 150,
              iters_all: int = 350, w_shape: float = 0.05, w_exp: float = 0.1, w_jaw: float = 20.0,
              shared_focal: bool = False, log: Optional[callable] = None) -> FitResult:
    t0 = time.perf_counter()
    dev = flame.device
    lv = [v for v in views if v.landmarks is not None]
    if not lv:
        raise NoFaceError("Hiçbir fotoğrafta yüz bulunamadı; 3D model oluşturulamıyor. Yüzün açıkça göründüğü, "
                          "iyi ışıklı fotoğraflar yükleyin.")

    emb_face = torch.tensor(emb.face_idx, device=dev)
    emb_bary = torch.tensor(emb.bary, device=dev)
    mp_idx = emb.mp_idx
    lw = torch.tensor([3.0 if int(i) in NOSE_MP else 1.0 for i in mp_idx], device=dev)

    # gozlemler (normalize)
    obs, cam_params = [], []
    v0 = flame()
    l0 = landmarks_3d(v0, flame.faces_t, emb_face, emb_bary).detach()
    for v in lv:
        S = float(max(v.width, v.height))
        uv = (v.landmarks[mp_idx, :2] - np.array([v.width / 2, v.height / 2])) / S
        obs.append(torch.tensor(uv, dtype=torch.float32, device=dev))
        R0 = init_rotation(v.yaw, v.pitch)
        f_n = f_norm_from_35(v.focal35 or PHONE_F35, v.width, v.height)
        h_n = float(np.ptp(v.landmarks[:, 1])) / S
        d = f_n * FACE_HEIGHT_M / max(h_n, 1e-3)
        c = uv.mean(0)
        # landmark agirlik merkezinin dunya konumu kameraya gore ofset
        lc = (torch.tensor(R0, dtype=torch.float32, device=dev) @ l0.mean(0)).cpu().numpy()
        t = np.array([c[0] * d / f_n - lc[0], c[1] * d / f_n - lc[1], d - lc[2]])
        cam_params.append({
            "R0": torch.tensor(R0, dtype=torch.float32, device=dev),
            "r": torch.zeros(3, device=dev, requires_grad=True),
            "t": torch.tensor(t, dtype=torch.float32, device=dev, requires_grad=True),
            "logf": torch.zeros(1, device=dev, requires_grad=True),   # baslangic odagina gore log carpan
            "f0": f_n,
            "wf": 5.0,   # odak landmarklardan zayif gozlenir (sentetik: %25 hatali odakta bile burun ~1 mm) -> siki onsel
        })
    # ayni cihaz: fotograflar ortak odak, video kareleri kendi ortak odagi (shared_focal=False iken de)
    groups: dict = {}
    for v, p in zip(lv, cam_params):
        key = "video" if v.name.startswith("video") else "photo"
        if v.focal35:
            key = f"exif{v.focal35:.1f}"
        if key in groups:
            p["logf"] = groups[key]
        else:
            groups[key] = p["logf"]

    shape = torch.zeros(flame.n_shape, device=dev, requires_grad=True)
    exp = torch.zeros(flame.n_exp, device=dev, requires_grad=True)
    jaw = torch.zeros(3, device=dev, requires_grad=True)
    nV = len(lv)
    # MediaPipe ~60 derecede doyar: bu video karelerinde noktalar yalniz KAMERAYI tasir, sekle etki etmez
    # (sekil gradyani kesilir); bu karelerin bilgisi burun ince ayarinda siluetten gelir.
    sat = torch.tensor([v.name.startswith("video") and abs(v.yaw) > SAT_YAW for v in lv], device=dev)

    # ---- tum gorunumler TEK tensorde (hiz: gorunum dongusu yok; Adam eleman bazli -> ayri parametrelerle ayni sonuc)
    O = torch.stack(obs)                                                   # (V,L,2)
    R0 = torch.stack([c["R0"] for c in cam_params])                        # (V,3,3)
    r_all = torch.zeros(nV, 3, device=dev, requires_grad=True)
    t_all = torch.stack([c["t"].detach() for c in cam_params]).clone().requires_grad_(True)
    gkeys = list(groups.keys())
    gidx = []
    for v in lv:
        key = "video" if v.name.startswith("video") else "photo"
        if v.focal35:
            key = f"exif{v.focal35:.1f}"
        gidx.append(gkeys.index(key))
    gidx = torch.tensor(gidx, device=dev)
    logf = torch.zeros(len(gkeys), device=dev, requires_grad=True)
    f0 = torch.tensor([c["f0"] for c in cam_params], device=dev)
    wf = torch.tensor([c["wf"] for c in cam_params], device=dev)
    vw = torch.tensor([float(v.weight) for v in lv], device=dev)

    def rotations():
        return axis_angle_batch(r_all) @ R0

    def loss_fn(use_jaw: bool):
        verts = flame(shape, exp, jaw if use_jaw else None)
        L = landmarks_3d(verts, flame.faces_t, emb_face, emb_bary)
        with torch.no_grad():
            vn = vertex_normals(verts, flame.faces_t)
            ln = torch.nn.functional.normalize(landmarks_3d(vn, flame.faces_t, emb_face, emb_bary), dim=1)
        Lb = torch.where(sat[:, None, None], L.detach()[None], L[None])     # (V,L,3)
        R = rotations()
        Xc = torch.einsum("vij,vlj->vli", R, Lb) + t_all[:, None, :]
        z = Xc[..., 2].clamp(min=1e-4)
        fn = (f0 * torch.exp(logf[gidx]))[:, None, None]
        uv = fn * Xc[..., :2] / z[..., None]
        with torch.no_grad():  # kameraya donuk olmayan noktalarin agirligi
            facing = -(torch.einsum("vij,lj->vli", R, ln) * torch.nn.functional.normalize(Xc, dim=2)).sum(2)
            vis = torch.sigmoid((facing - 0.05) * 20)
        wl = lw[None] * vis
        per = (_robust(uv - O).sum(2) * wl).sum(1) / wl.sum(1).clamp(min=1)
        total = (vw * per).sum() + (wf * logf[gidx].pow(2)).sum()   # odak onseli (EXIF ya da 26 mm)
        return total / nV

    params_cam = [r_all, t_all, logf]
    opt = torch.optim.Adam(params_cam, lr=1e-2)
    for _ in range(iters_cam):
        opt.zero_grad()
        loss = loss_fn(False)
        loss.backward()
        opt.step()

    opt = torch.optim.Adam([{"params": params_cam, "lr": 3e-3},
                            {"params": [shape], "lr": 3e-2},
                            {"params": [exp], "lr": 2e-2},
                            {"params": [jaw], "lr": 5e-3}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters_all, eta_min=1e-4)
    for i in range(iters_all):
        opt.zero_grad()
        loss = loss_fn(True)
        reg = w_shape * shape.pow(2).sum() + w_exp * exp.pow(2).sum() + w_jaw * jaw.pow(2).sum()
        (loss + reg).backward()
        opt.step()
        sched.step()
        if log and i % 100 == 0:
            log(f"fit {i}: landmark {loss.item():.6f} reg {reg.item():.6f}")
    with torch.no_grad():
        Rf = rotations()
    for k, c in enumerate(cam_params):
        c["r_R"] = Rf[k]
        c["t"] = t_all[k].detach()
        c["logf"] = logf[gidx[k]].detach()

    with torch.no_grad():
        verts = flame(shape, exp, jaw)
        L = landmarks_3d(verts, flame.faces_t, emb_face, emb_bary)
        cams, errs = {}, {}
        for v, o, p in zip(lv, obs, cam_params):
            R = p["r_R"]
            f_n = p["f0"] * float(torch.exp(p["logf"]))
            S = float(max(v.width, v.height))
            uv, _ = project_t(L, R, p["t"], torch.tensor(f_n, device=dev))
            errs[v.name] = float((uv - o).norm(dim=1).mean() * S)
            cams[v.name] = Camera(R.cpu().numpy().astype(np.float64), p["t"].cpu().numpy().astype(np.float64),
                                  f_n * S, v.width, v.height, v.name, {"yaw_init": v.yaw})
    return FitResult(shape.detach().cpu().numpy(), exp.detach().cpu().numpy(), jaw.detach().cpu().numpy(),
                     verts.cpu().numpy(), cams, errs, time.perf_counter() - t0, iters_cam + iters_all)


def camera_for_profile(verts: np.ndarray, view: ViewObs, ref: Camera) -> Camera:
    """Yuz noktasi olmayan profil fotografi icin kamera: siluet maskesinden olcek/konum, aci = beklenen yaw.

    Maske yoksa referans kameranin uzakligi kullanilir. Burun ince ayari bu kamerayi siluetle iyilestirir.
    """
    R = init_rotation(view.yaw, 0.0)
    S = float(max(view.width, view.height))
    f = ref.f / ref.S * S
    Xr = verts @ R.T
    if view.mask is not None and view.mask.any():
        ys, xs = np.nonzero(view.mask)
        # bas ust ve en on (burun) noktalari maskeden; model yuksekligi ile uzaklik
        head_h_px = float(ys.max() - ys.min())
        model_h = float(np.ptp(Xr[:, 1]))
        d = f * model_h / max(head_h_px, 1.0)
        cx_px = (xs.min() + xs.max()) / 2.0
        cy_px = (ys.min() + ys.max()) / 2.0
        mc = (Xr.max(0) + Xr.min(0)) / 2
        t = np.array([(cx_px - view.width / 2) * d / f - mc[0], (cy_px - view.height / 2) * d / f - mc[1], d - mc[2]])
    else:
        d = float(np.linalg.norm(ref.t))
        t = np.array([0.0, 0.0, d]) - (Xr.mean(0) * [1, 1, 1])
        t[2] = d
    return Camera(R, t, f, view.width, view.height, view.name, {"yaw_init": view.yaw, "from_silhouette": True})
