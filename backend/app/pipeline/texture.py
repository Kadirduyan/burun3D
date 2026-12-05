"""Cok acili UV dokusu (kisinin kendi fotograflarindan), torch ile GPU'da.

UV texel -> 3D nokta -> her goruntuye izdusum (orijinal cozunurluk, bilinear); z-buffer gorunurlugu (1,5 mm);
siyirma acisi (cos < 0,3) ve siluet kenari dislanir; segmentasyon maskesi 5 px asindirilir (arka plan sizmasi yok);
fotograflar arasi renk esitleme (ortusme bolgesinde kanal ortalama/std); her texel icin EN IYI goruntu secilir ve
Laplacian piramidi (Burt-Adelson cok bantli) ile harmanlanir: ayrinti tek goruntuden, dikis alcak frekansta yumusar
(ortalama alma yok -> bulaniklik ve hayalet kulak yok). Bosluklar: sac derisinde sac rengi, digerlerinde ten rengi.
FLAME albedo/doku uzayi KULLANILMAZ (NC lisans).
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .camera import Camera
from .raster import rasterize, rasterize_uv

ZBUF_SIDE = 1024        # gorunurluk icin derinlik haritasi cozunurlugu
COS_POW = 4.0
DEPTH_TOL = 0.004       # m, genel (kavisli boyunda 1,5 mm gorunurlugu ucgen ucgen kesip yama birakti)
DEPTH_TOL_HARD = 0.0015 # m, kulak + sac derisi (4 mm'de kulak arkasi 'hayalet kulak' aliyordu)
FACE_SOFT_POW = 2.0     # yuz bolgesi harmanlama agirligi W^p: kaba bantlar (renk/aydinlatma gecisi)
DETAIL_POW = 6.0        # ince bantlar (gozenek, sakal, kirpik): neredeyse yalniz en iyi goruntu; goruntuler
                        # arasi 1-2 piksellik kaymalar ortalaninca ayrinti siliniyordu (bulaniklik)
DETAIL_LEVELS = 0       # en ince kac Laplacian bandi DETAIL_POW maskesiyle
LOCAL_COLOR_RES = 48    # video yerel renk duzeltme haritasi cozunurlugu (alcak frekans)
HOLE_FILL_SKIN = 0.12    # ten boslugunda duz dolgu rengine gecis mesafesi (doku kenarinin orani)
HAIR_VOTE = True        # sac/ten segmentasyon oylamasi
VIDEO_HARD_PENALTY = 2.5  # tek-goruntu bolgesinde video agirligi bu kadar bolunur (secim icin)
COS_MIN = 0.3           # siyirma acisi: bundan kucuk texeller dislanir
MASK_ERODE_FRAC = 0.006   # segmentasyon maskesi asindirma (uzun kenarin orani; 4032 px -> 24 px; yaka sizmasi)
EDGE_FEATHER_PX = 12.0  # (ZBUF_SIDE olceginde) siluet kenarindan bu kadar iceride tam agirlik
# TEK GORUNTU SECIMI (agirlikli ortalama yerine): her texel tek goruntuden; dikis MRF (ICM) ile renk farkinin
# en az oldugu yere, dikis boyunca alcak frekans multiband ile esitlenir (ince ayrinti hic ust uste binmez).
SELECT = not os.environ.get("BURUN3D_TEX_SOFT")
RES_POW = 1.0           # cozunurluk (piksel/m) teriminin us'u: ayni acida keskin foto video karesine yegdir
SEAM_LAMBDA = float(os.environ.get("BURUN3D_SEAM_LAMBDA", 0.35))   # komsu farkli etiket cezasi (veri maliyeti 0..1)
SEAM_COLOR = 12.0       # dikis renk farki olcegi (0-255): fark buyudukce dikis pahali
ICM_ITERS = 8
ICM_SIDE = 1024         # etiket MRF'i bu cozunurlukte (hiz); sonra en yakin komsu ile buyutulur
ALIGN = not os.environ.get("BURUN3D_NO_TEXALIGN")   # UV uzayinda optik akisla goruntuleri on fotoya hizala
ALIGN_MAX_FRAC = 0.012  # akis buyuklugu siniri (doku kenarinin orani; 2048 -> 25 texel ~ 5 mm)
ALIGN_FADE_FRAC = 0.03  # ortusme disinda akis bu mesafede sifira iner
ALIGN_TRUST_FRAC = 0.006  # olculen akisin medyani bundan buyukse akis guvenilmez (profilde 60-120 texel cop) -> uygulanmaz


@dataclass
class TexView:
    name: str
    image: np.ndarray            # BGR uint8
    camera: Camera
    valid_mask: Optional[np.ndarray] = None   # (H,W) uint8: renk alinabilir pikseller (segmentasyon)
    bias: float = 1.0            # on goruntu biraz tercih edilir
    hair_mask: Optional[np.ndarray] = None    # (H,W) uint8: segmentasyon sac sinifi (sac/ten oylamasi)


@dataclass
class UVCache:
    size: int
    face_id: np.ndarray   # (size,size)
    bary: np.ndarray      # (size,size,3)


def _uv_hash(vt: np.ndarray, ft: np.ndarray) -> str:
    import hashlib

    return hashlib.sha1(np.ascontiguousarray(vt, np.float32).tobytes() + np.ascontiguousarray(ft, np.int64).tobytes()).hexdigest()[:16]


UV_GUTTER_PX = 12         # ada kenari: bu kadar piksel disaridaki texeller en yakin ucgene (kenarda) atanir
UV_CACHE_VERSION = "g12"


def _closest_on_tris(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray):
    """Noktalarin (N,2) ucgenler (N,2 x3) uzerindeki en yakin noktasi: (uzaklik, bary (N,3)). Ericson 5.1.5."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = P - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = P - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    eps = 1e-12
    n = len(P)
    bary = np.zeros((n, 3))
    den = va + vb + vc
    v = vb / np.where(np.abs(den) < eps, eps, den)
    w = vc / np.where(np.abs(den) < eps, eps, den)
    bary[:] = np.stack([1 - v - w, v, w], 1)                                   # ic bolge
    r = (vc <= 0) & (d1 >= 0) & (d3 <= 0)                                     # AB kenari
    t = d1 / np.where(np.abs(d1 - d3) < eps, eps, d1 - d3)
    bary[r] = np.stack([1 - t[r], t[r], 0 * t[r]], 1)
    r = (vb <= 0) & (d2 >= 0) & (d6 <= 0)                                     # AC kenari
    t = d2 / np.where(np.abs(d2 - d6) < eps, eps, d2 - d6)
    bary[r] = np.stack([1 - t[r], 0 * t[r], t[r]], 1)
    r = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)                       # BC kenari
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < eps, eps, (d4 - d3) + (d5 - d6))
    bary[r] = np.stack([0 * t[r], 1 - t[r], t[r]], 1)
    for k, m in enumerate(((d1 <= 0) & (d2 <= 0), (d3 >= 0) & (d4 <= d3), (d6 >= 0) & (d5 <= d6))):   # koseler
        e = np.zeros(3); e[k] = 1
        bary[m] = e
    bary = np.clip(bary, 0, 1)
    bary /= bary.sum(1, keepdims=True).clip(min=eps)
    Q = bary[:, :1] * A + bary[:, 1:2] * B + bary[:, 2:] * C
    return np.linalg.norm(P - Q, axis=1), bary


def dilate_uv(face_id: np.ndarray, bary: np.ndarray, vt: np.ndarray, ft: np.ndarray, size: int,
              radius: int = UV_GUTTER_PX):
    """Ada disindaki kenar texellerini (radius px) en yakin ucgene ata. 3B'de buyuk ama UV'de 1 pikselden ince
    (igne) ucgenler hic texel almiyor, rengi ada disi dolgudan (ten) geliyordu: sakakta acik renkli serit."""
    from scipy.spatial import cKDTree

    cov = (face_id >= 0).astype(np.uint8)
    dist = cv2.distanceTransform(1 - cov, cv2.DIST_L2, 3)
    ys, xs = np.nonzero((cov == 0) & (dist <= radius))
    if len(xs) == 0:
        return face_id, bary
    p2 = np.stack([vt[:, 0] * size - 0.5, (1.0 - vt[:, 1]) * size - 0.5], 1)
    T = p2[ft]                                           # (F,3,2)
    cen = T.mean(1)
    rad = np.linalg.norm(T - cen[:, None], axis=2).max(1)
    tree = cKDTree(cen)
    P = np.stack([xs, ys], 1).astype(np.float64)
    K = 12
    _, cand = tree.query(P, k=K)
    best_d = np.full(len(P), np.inf)
    best_f = np.full(len(P), -1)
    best_b = np.zeros((len(P), 3))
    for j in range(K):
        f = cand[:, j]
        d, b = _closest_on_tris(P, T[f, 0], T[f, 1], T[f, 2])
        better = d < best_d
        best_d[better], best_f[better], best_b[better] = d[better], f[better], b[better]
    ok = best_d <= radius + 0.5
    face_id = face_id.copy()
    bary = bary.copy()
    face_id[ys[ok], xs[ok]] = best_f[ok]
    bary[ys[ok], xs[ok]] = best_b[ok].astype(bary.dtype)
    return face_id, bary


def uv_cache(vt: np.ndarray, ft: np.ndarray, size: int, cache_path: Optional[Path] = None) -> UVCache:
    h = _uv_hash(vt, ft) + UV_CACHE_VERSION
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        if int(d["size"]) == size and d["face_id"].shape == (size, size) and str(d.get("uv_hash", "")) == h:
            return UVCache(size, d["face_id"], d["bary"])
    face_id, bary = rasterize_uv(vt, ft, size)
    face_id, bary = dilate_uv(face_id, bary, vt, ft, size)
    face_id = face_id.astype(np.int32)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, size=size, face_id=face_id, bary=bary, uv_hash=h)
    return UVCache(size, face_id, bary)


def _vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    t = V[F]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def _to_lab(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)


def _from_lab(lab: np.ndarray) -> np.ndarray:
    lab = np.clip(lab, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR).reshape(-1, 3).astype(np.float32)


def push_pull(img: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Agirlikli bosluk doldurma (piramit). img (H,W,C) float, w (H,W) 0..1."""
    levels = []
    cur_i, cur_w = img * w[..., None], w.copy()
    while min(cur_w.shape) > 4:
        levels.append((cur_i, cur_w))
        h, wd = cur_w.shape
        cur_i = cv2.resize(cur_i, (wd // 2, h // 2), interpolation=cv2.INTER_AREA)
        cur_w = cv2.resize(cur_w, (wd // 2, h // 2), interpolation=cv2.INTER_AREA)
    filled = cur_i / np.maximum(cur_w[..., None], 1e-8)
    if (cur_w <= 1e-8).all():
        filled[:] = img.reshape(-1, img.shape[2]).mean(0)
    for li, lw in reversed(levels):
        up = cv2.resize(filled, (lw.shape[1], lw.shape[0]), interpolation=cv2.INTER_LINEAR)
        a = np.clip(lw, 0, 1)[..., None]
        filled = li / np.maximum(lw[..., None], 1e-8) * a + up * (1 - a)
    return filled


def _tdev():
    import torch

    return torch, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _down(x):
    import torch.nn.functional as F

    return F.avg_pool2d(x, 2, ceil_mode=True)


def _up(x, shape):
    import torch.nn.functional as F

    return F.interpolate(x, size=shape, mode="bilinear", align_corners=False)


def push_pull_t(img, w):
    """Agirlikli bosluk doldurma (torch). img (B,C,H,W), w (B,1,H,W) 0..1."""
    levels = []
    ci, cw = img * w, w
    while min(cw.shape[-2:]) > 4:
        levels.append((ci, cw))
        ci, cw = _down(ci), _down(cw)
    filled = ci / cw.clamp(min=1e-8)
    for li, lw in reversed(levels):
        up = _up(filled, lw.shape[-2:])
        a = lw.clamp(0, 1)
        filled = li / lw.clamp(min=1e-8) * a + up * (1 - a)
    return filled


def multiband(imgs, masks, n_levels: int = 6, detail_masks=None, detail_levels: int = 0):
    """Burt-Adelson: imgs (K,3,H,W) (bosluklari dolu), masks (K,1,H,W) toplami 1 (kazanan maskeleri).
    detail_masks: en ince detail_levels bantta kullanilacak keskin maskeler (ayni boyut)."""
    out = None
    gi, gm = imgs, masks
    gd = detail_masks
    lap_bands = []
    for lv in range(n_levels):
        nxt = _down(gi)
        use = gd if (gd is not None and lv < detail_levels) else gm
        lap_bands.append((gi - _up(nxt, gi.shape[-2:]), use))
        gi = nxt
        if gm.shape[-1] > gi.shape[-1]:   # maske yarim cozunurlukte verildiyse (4096 doku) ilk seviyede ayni kalir
            gm = _down(gm)
        if gd is not None and lv + 1 < detail_levels:
            gd = _down(gd)
    base = (gi * gm).sum(0, keepdim=True) / gm.sum(0, keepdim=True).clamp(min=1e-6)
    out = base
    for lap, m in reversed(lap_bands):
        if m.shape[-2:] != lap.shape[-2:]:
            m = _up(m, lap.shape[-2:])
        band = (lap * m).sum(0, keepdim=True) / m.sum(0, keepdim=True).clamp(min=1e-6)
        out = _up(out, lap.shape[-2:]) + band
    return out[0]


def _norm_contrast(g: np.ndarray) -> np.ndarray:
    """Yerel kontrast normalizasyonu (aydinlatma farki akisi bozmasin) -> uint8."""
    m = cv2.GaussianBlur(g, (0, 0), 6)
    d = g - m
    sd = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 6)) + 4.0
    return np.clip(128 + 40 * d / sd, 0, 255).astype(np.uint8)


def _align_views(imgs, vmask, ref: int, S: int, names, stats):
    """Her goruntunun UV gorselini referans (on foto) UV gorseline optik akisla (DIS) hizalar, yerinde.
    Kamera/geometri hatasindan ayni ayrinti (burun deligi, kas, ben) iki goruntude UV'de farkli yere duser; tek
    goruntu seciminde dikis bunu kesince cift kontur olur. Akis yalniz ortusme bolgesinde olculur, disarida
    push-pull ile yayilip ALIGN_FADE_FRAC mesafede sifira iner; buyuklugu ALIGN_MAX_FRAC ile sinirli."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    K = imgs.shape[0]
    r = 2
    s2 = S // r
    g = F.avg_pool2d(imgs.float().mean(1, keepdim=True), r)[:, 0].cpu().numpy()          # (K,s2,s2)
    vm = (-F.max_pool2d(-vmask.float()[:, None], r))[:, 0].cpu().numpy() > 0.5            # min-pool
    nref = _norm_contrast(g[ref])
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    info = {}
    yy, xx = torch.meshgrid(torch.arange(S, device=imgs.device, dtype=torch.float32),
                            torch.arange(S, device=imgs.device, dtype=torch.float32), indexing="ij")
    lim = ALIGN_MAX_FRAC * s2
    for k in range(K):
        if k == ref:
            continue
        ov = cv2.erode((vm[k] & vm[ref]).astype(np.uint8), np.ones((5, 5), np.uint8))
        if int(ov.sum()) < 2000:
            info[names[k]] = "ortusme yok"
            continue
        fl = dis.calc(nref, _norm_contrast(g[k]), None)                 # nref(x) ~ nk(x + fl)
        med = float(np.median(np.linalg.norm(fl, axis=2)[ov > 0]))
        if med > ALIGN_TRUST_FRAC * s2:
            info[names[k]] = {"skipped": "akis guvenilmez", "median_px": round(med * r, 1)}
            continue
        w = ov.astype(np.float32)
        fl = push_pull(fl * 1.0, w)
        dist = cv2.distanceTransform((1 - ov).astype(np.uint8), cv2.DIST_L2, 3)
        fade = np.clip(1.0 - dist / (ALIGN_FADE_FRAC * s2), 0, 1)
        fl = cv2.GaussianBlur(fl, (0, 0), 3) * fade[..., None]
        mag = np.linalg.norm(fl, axis=2, keepdims=True)
        fl = fl * np.minimum(1.0, lim / np.maximum(mag, 1e-6))
        info[names[k]] = {"median_px": round(float(np.median(mag[ov > 0])) * r, 2),
                          "p90_px": round(float(np.percentile(mag[ov > 0], 90)) * r, 2)}
        ft = torch.tensor(cv2.resize(fl, (S, S), interpolation=cv2.INTER_LINEAR) * r, device=imgs.device)
        gx = (xx + ft[..., 0]) / (S - 1) * 2 - 1
        gy = (yy + ft[..., 1]) / (S - 1) * 2 - 1
        grid = torch.stack([gx, gy], -1)[None]
        imgs[k] = F.grid_sample(imgs[k:k + 1].float(), grid, mode="bilinear", padding_mode="border",
                                align_corners=True)[0].half()
    stats["align"] = {"views": info, "elapsed_s": round(time.perf_counter() - t0, 3)}


def _select_labels(Wst, Dst, vid_cols, imgs, vidx, S, best, hard_tex, has, stats):
    """Texel basina TEK goruntu etiketi. Veri maliyeti: 1 - skor/max (skor = aci/gorunurluk agirligi x
    cozunurluk^RES_POW, video cezali). Duzgunluk: komsu etiket farkliysa SEAM_LAMBDA x (1 + renk farki / SEAM_COLOR)
    -> dikis iki goruntunun ayni gorundugu yere kayar. ICM (iteratif kosullu mod), ICM_SIDE cozunurlukte.
    Tek-goruntu bolgeleri (kulak, sac derisi) eski secimle sabit."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    dev = Wst.device
    K = Wst.shape[1]
    rho = Dst / Dst.max(1, keepdim=True).values.clamp(min=1e-9)
    sc = Wst * rho ** RES_POW * torch.where(vid_cols, 1.0 / VIDEO_HARD_PENALTY, 1.0)[None]
    sc = sc / sc.max(1, keepdim=True).values.clamp(min=1e-12)
    D = torch.full((K, S * S), 4.0, device=dev)
    D[:, vidx] = torch.where(Wst.T > 1e-4, 1.0 - sc.T, torch.full_like(sc.T, 4.0))
    hv = torch.zeros(S * S, device=dev, dtype=torch.bool)
    hv[vidx] = has
    fixed = torch.zeros(S * S, device=dev, dtype=torch.bool)
    if hard_tex is not None:
        fixed[vidx[hard_tex]] = True
    lab0 = torch.zeros(S * S, device=dev, dtype=torch.long)
    lab0[vidx] = best
    r = max(1, S // ICM_SIDE)
    s2 = S // r
    Dl = F.avg_pool2d(D.view(1, K, S, S), r)[0]                               # (K,s2,s2)
    Il = F.avg_pool2d(imgs.float(), r)                                         # (K,3,s2,s2)
    hl = F.max_pool2d(hv.view(1, 1, S, S).float(), r)[0, 0] > 0
    fx = F.max_pool2d(fixed.view(1, 1, S, S).float(), r)[0, 0] > 0
    lab = Dl.argmin(0)
    lab_fixed = F.interpolate(lab0.view(1, 1, S, S).float(), size=(s2, s2), mode="nearest")[0, 0].long()
    lab = torch.where(fx, lab_fixed, lab)
    shifts = ((0, 1), (0, -1), (1, 0), (-1, 0))
    changed = 0
    for it in range(ICM_ITERS):
        cost = Dl.clone()
        for dy, dx in shifts:
            nl = torch.roll(lab, (dy, dx), (0, 1))
            nh = torch.roll(hl, (dy, dx), (0, 1))
            In = Il.gather(0, nl[None, None].expand(1, 3, s2, s2))             # komsunun etiketinin rengi, bu pikselde
            diff = (Il - In).abs().mean(1)                                     # (K,s2,s2)
            pen = SEAM_LAMBDA * (1.0 + diff / SEAM_COLOR)
            ne = torch.arange(K, device=dev)[:, None, None] != nl[None]
            cost += pen * ne * nh[None]
        new = cost.argmin(0)
        new = torch.where(fx | ~hl, lab, new)
        changed = int((new != lab).sum())
        lab = new
        if changed < 50:
            break
    up = F.interpolate(lab.view(1, 1, s2, s2).float(), size=(S, S), mode="nearest")[0, 0].long().view(-1)
    out = up[vidx]
    if hard_tex is not None:
        out = torch.where(hard_tex, best, out)
    # gecersiz secim (o goruntu texeli gormuyor: kaba izgara siniri) -> veri maliyeti en dusuk
    bad = (Wst.gather(1, out[:, None])[:, 0] <= 1e-4) & has
    out = torch.where(bad, (1.0 - sc + (Wst <= 1e-4) * 4.0).argmin(1), out)
    stats["select"] = {"icm_iters": it + 1, "last_changed": changed, "bad_fixed": int(bad.sum()),
                       "elapsed_s": round(time.perf_counter() - t0, 3)}
    return out


def bake_texture(verts: np.ndarray, faces: np.ndarray, uv: UVCache, views: list[TexView],
                 ref_view: str = "front", skin_region: Optional[np.ndarray] = None,
                 hair_region: Optional[np.ndarray] = None, hard_region: Optional[np.ndarray] = None,
                 ref_only: Optional[np.ndarray] = None) -> tuple[np.ndarray, dict]:
    """Donus: doku (size,size,3) BGR uint8, istatistikler. Kose maskeleri (bool): skin_region (ten rengi),
    hair_region (sac rengi dolgu), hard_region (yalniz en iyi goruntu: kulak + sac derisi)."""
    torch, dev = _tdev()
    import torch.nn.functional as F

    t0 = time.perf_counter()
    size = uv.size
    valid = uv.face_id >= 0
    vidx = torch.tensor(np.flatnonzero(valid), device=dev)
    fid = torch.tensor(uv.face_id[valid], device=dev, dtype=torch.long)
    b = torch.tensor(uv.bary[valid], device=dev, dtype=torch.float32)
    Ft = torch.tensor(faces, device=dev, dtype=torch.long)
    Vt = torch.tensor(verts, device=dev, dtype=torch.float32)
    tri = Ft[fid]
    P = (Vt[tri] * b[:, :, None]).sum(1)
    vn = torch.tensor(_vertex_normals(verts, faces), device=dev, dtype=torch.float32)
    N = F.normalize((vn[tri] * b[:, :, None]).sum(1), dim=1)
    face_tex = None
    if skin_region is not None:
        face_tex = torch.tensor(skin_region, device=dev)[tri].all(1)
    hair_tex = torch.tensor(hair_region, device=dev)[tri].all(1) if hair_region is not None else None
    # dolgu bolgesi: kosesinden biri sac derisindeyse sac rengi (sinir ucgenleri ten rengi alip sakakta
    # UV dikisi boyunca acik renkli serit birakiyordu)
    hair_fill = torch.tensor(hair_region, device=dev)[tri].any(1) if hair_region is not None else None
    hard_tex = torch.tensor(hard_region, device=dev)[tri].any(1) if hard_region is not None else None

    tol = torch.full((len(b),), DEPTH_TOL, device=dev)
    if hard_tex is not None:
        tol[hard_tex] = DEPTH_TOL_HARD
    names, cols, wts, hairs, stats, dens = [], [], [], [], {}, []
    for v in views:
        cam = v.camera
        H, W = v.image.shape[:2]
        s = ZBUF_SIDE / max(H, W)
        Hs, Ws = int(round(H * s)), int(round(W * s))
        p_full, z_v = cam.project(verts)
        _, _, zbuf = rasterize(p_full * s, z_v, faces, Hs, Ws)
        cover = np.isfinite(zbuf).astype(np.uint8)
        edge_dt = torch.tensor(cv2.distanceTransform(cover, cv2.DIST_L2, 3), device=dev)
        zbuf_t = torch.tensor(np.where(np.isfinite(zbuf), zbuf, 1e9), device=dev, dtype=torch.float32)
        R = torch.tensor(cam.R, device=dev, dtype=torch.float32)
        tc = torch.tensor(cam.t, device=dev, dtype=torch.float32)
        Xc = P @ R.T + tc
        z = Xc[:, 2]
        uvp = cam.f * Xc[:, :2] / z.clamp(min=1e-6)[:, None] + torch.tensor(cam.center, device=dev, dtype=torch.float32)
        xi = (uvp[:, 0] * s).round().long().clamp(0, Ws - 1)
        yi = (uvp[:, 1] * s).round().long().clamp(0, Hs - 1)
        inside = (uvp[:, 0] >= 0) & (uvp[:, 0] <= W - 1) & (uvp[:, 1] >= 0) & (uvp[:, 1] <= H - 1)
        visible = inside & (z <= zbuf_t[yi, xi] + tol)
        to_cam = F.normalize(torch.tensor(cam.position(), device=dev, dtype=torch.float32)[None] - P, dim=1)
        cos = (N * to_cam).sum(1)
        w = torch.where(cos >= COS_MIN, cos.clamp(0, 1) ** COS_POW, torch.zeros_like(cos))
        w = w * visible * (edge_dt[yi, xi] / EDGE_FEATHER_PX).clamp(0, 1) * v.bias
        # orijinal cozunurlukte bilinear ornekleme (grid_sample)
        img_t = torch.tensor(v.image, device=dev).permute(2, 0, 1)[None].float()
        grid = torch.stack([uvp[:, 0] / (W - 1) * 2 - 1, uvp[:, 1] / (H - 1) * 2 - 1], 1)[None, None]
        col = F.grid_sample(img_t, grid, mode="bilinear", align_corners=True)[0, :, 0].T     # (M,3)
        if v.valid_mask is not None:
            k = max(3, int(round(MASK_ERODE_FRAC * max(H, W))) * 2 + 1)
            em = cv2.erode(v.valid_mask.astype(np.uint8), np.ones((k, k), np.uint8))
            em_t = torch.tensor(em, device=dev).float()[None, None]
            mv = F.grid_sample(em_t, grid, mode="nearest", align_corners=True)[0, 0, 0]
            w = w * (mv > 0.5)
        if os.environ.get("BURUN3D_TEXPROBE"):
            for xy in os.environ["BURUN3D_TEXPROBE"].split(";"):
                px, py = map(int, xy.split(","))
                j = int(np.searchsorted(np.flatnonzero(valid), py * size + px))
                emv = float(mv[j]) if v.valid_mask is not None else -1
                print(f"PROBE {v.name:8s} ({px},{py}) cos {float(cos[j]):.2f} vis {bool(visible[j])} "
                      f"inside {bool(inside[j])} z-zbuf {float(z[j] - zbuf_t[yi[j], xi[j]]) * 1000:.1f}mm "
                      f"edge {float(edge_dt[yi[j], xi[j]]):.0f} mask {emv} w {float(w[j]):.4f}")
        if v.hair_mask is not None:
            hm_t = torch.tensor(v.hair_mask, device=dev).float()[None, None]
            hairs.append(F.grid_sample(hm_t, grid, mode="nearest", align_corners=True)[0, 0, 0])
        else:
            hairs.append(None)
        names.append(v.name); cols.append(col); wts.append(w); dens.append(cam.f / z.clamp(min=1e-3))
        stats[v.name] = {"texels": int((w > 0.05).sum())}
    Wst = torch.stack(wts, 1)                                     # (M,K)
    Cst = torch.stack(cols, 1)                                    # (M,K,3)

    # ---- sac/ten oylamasi: goruntuler bir texel icin "sac" / "ten" konusunda anlasmazsa (kafa geometrisindeki
    #      birkac mm kayma) agirlikli cogunluk kazanir, azinlik goruntuler o texele renk vermez. Saca ten yazilmaz.
    if HAIR_VOTE and all(h is not None for h in hairs):
        Hst = torch.stack(hairs, 1)                               # (M,K) 0/1
        sw = Wst.sum(1).clamp(min=1e-12)
        hairness = (Wst * Hst).sum(1) / sw
        is_hair = hairness >= 0.5
        agree = torch.where(is_hair[:, None], Hst, 1.0 - Hst)
        changed = ((Wst > 1e-4) & (agree < 0.5)).any(1)
        Wst = Wst * agree
        stats["hair_vote_changed"] = int(changed.sum())
        del Hst, agree

    # ---- goz/kas/goz kapagi: YALNIZ referans (on) foto; kose agirligi ref_only (0..1, kenarda yumusak gecis).
    #      45 derece goruntuler karisinca gozler kucuk/uykulu/bulanik, kaslar soluk cikiyordu.
    ref_i = names.index(ref_view) if ref_view in names else None
    if ref_only is not None and ref_i is not None:
        e = (torch.tensor(ref_only, device=dev, dtype=torch.float32)[tri] * b).sum(1)
        e = e * (Wst[:, ref_i] > 0.02)                     # on foto gormuyorsa eski davranis
        keep = torch.ones_like(Wst)
        keep = keep * (1 - e[:, None])
        keep[:, ref_i] = 1.0
        Wst = Wst * keep
        stats["ref_only_texels"] = int((e > 0.5).sum())

    # ---- fotograflar arasi renk esitleme (referans: on foto), ortusme bolgesinde kanal ortalama/std
    ref = names.index(ref_view) if ref_view in names else int(Wst.sum(0).argmax())
    for k, n in enumerate(names):
        if k == ref:
            continue
        ov = (Wst[:, ref] > 0.15) & (Wst[:, k] > 0.15)
        if int(ov.sum()) < 500:
            stats[n]["color_match"] = "ortusme yok"
            continue
        a, c = Cst[ov, ref], Cst[ov, k]
        gain = (a.std(0) / c.std(0).clamp(min=1e-3)).clamp(0.7, 1.4)
        Cst[:, k] = ((Cst[:, k] - c.mean(0)) * gain + a.mean(0)).clamp(0, 255)
        stats[n]["color_match"] = {"dB_G_R": [round(float(x), 1) for x in (a.mean(0) - c.mean(0))]}

    # ---- video karelerinde YEREL renk duzeltmesi: fotograf uzlasisina gore alcak frekansli fark haritasi
    #      (kucuk kare, UV'de push-pull ile yayilir). Kisi 1: video0 boyunda tek goren kareydi, koyu yama birakti.
    S = size
    photo = [k for k, n in enumerate(names) if not n.startswith("video")]
    if len(photo) < len(names):
        pw = Wst[:, photo] ** 2
        pc = (Cst[:, photo] * pw[:, :, None]).sum(1) / pw.sum(1, keepdim=True).clamp(min=1e-12)
        pv = Wst[:, photo].max(1).values > 0.15
        LR = LOCAL_COLOR_RES
        for k, n in enumerate(names):
            if k in photo:
                continue
            ov = pv & (Wst[:, k] > 0.05)
            if int(ov.sum()) < 500:
                continue
            d = torch.zeros(3, S * S, device=dev); m = torch.zeros(1, S * S, device=dev)
            d[:, vidx[ov]] = (pc[ov] - Cst[ov, k]).T
            m[0, vidx[ov]] = 1.0
            d = F.adaptive_avg_pool2d(d.view(1, 3, S, S), LR); m = F.adaptive_avg_pool2d(m.view(1, 1, S, S), LR)
            off = push_pull_t(d / m.clamp(min=1e-6), (m > 1e-3).float())
            off = _up(off, (S, S)).view(3, -1)[:, vidx].T
            Cst[:, k] = (Cst[:, k] + off).clamp(0, 255)
            stats[n]["local_offset_mean"] = round(float(off.abs().mean()), 1)

    # ---- harmanlama maskeleri: yuzde yumusak (W^2, goruntuler arasi kucuk kaymalar sert gecis yapmasin),
    #      kulak ve sac derisinde yalniz EN IYI goruntu (hayalet kulak/cift kontur olmasin)
    K = len(names)
    # tek-goruntu (kulak/sac) bolgesinde FOTO oncelikli: video karesi ancak fotolardan belirgin iyiyse secilir.
    # (Kisi 2 sakak: video0 0,58 > sol profil 0,50 -> dusuk cozunurluklu, farkli pozlu kama; komsular fotodan)
    vid_cols = torch.tensor([n.startswith("video") for n in names], device=dev)
    best = (Wst * torch.where(vid_cols, 1.0 / VIDEO_HARD_PENALTY, 1.0)[None]).argmax(1)
    has = Wst.max(1).values > 1e-4
    # her goruntunun UV gorseli kendi bosluklarini push-pull ile doldurur (fp16 saklanir; bellek)
    imgs = torch.empty(K, 3, S, S, device=dev, dtype=torch.float16)
    for k in range(K):
        ik = torch.zeros(3, S * S, device=dev)
        wk = torch.zeros(1, S * S, device=dev)
        ik[:, vidx] = Cst[:, k].T
        wk[0, vidx] = (Wst[:, k] > 1e-4).float()
        imgs[k] = push_pull_t(ik.view(1, 3, S, S), wk.view(1, 1, S, S))[0].half()
        del ik, wk
    if ALIGN and SELECT:
        vm = torch.zeros(K, S * S, device=dev, dtype=torch.bool)
        vm[:, vidx] = (Wst > 0.05).T
        _align_views(imgs, vm.view(K, S, S), ref, S, names, stats)
        del vm
    if SELECT:
        lab = _select_labels(Wst, torch.stack(dens, 1), vid_cols, imgs, vidx, S, best, hard_tex, has, stats)
        best = lab
        msk = torch.nn.functional.one_hot(lab, K).float() * has[:, None]
        dmsk = None
    else:
        soft = Wst ** FACE_SOFT_POW
        soft = soft / soft.sum(1, keepdim=True).clamp(min=1e-12)
        hard = torch.nn.functional.one_hot(best, K).float()
        msk = (torch.where(hard_tex[:, None], hard, soft) if hard_tex is not None else soft) * has[:, None]
        dmsk = None
        if DETAIL_LEVELS > 0:
            sharp = (Wst / Wst.max(1, keepdim=True).values.clamp(min=1e-12)) ** DETAIL_POW
            sharp = sharp / sharp.sum(1, keepdim=True).clamp(min=1e-12)
            dmsk = (torch.where(hard_tex[:, None], hard, sharp) if hard_tex is not None else sharp) * has[:, None]
            del sharp
        del soft, hard
    # 4096 dokuda maskeler 2048'de tutulur (dusuk frekansli; K x 4096^2 float bellegi asiyordu)
    MS = S // 2 if S > 2048 else S

    def to_uv(m):
        mm = torch.zeros(K, 1, S * S, device=dev)
        mm[:, 0, vidx] = m.T
        mm = mm.view(K, 1, S, S)
        if MS != S:
            mm = F.avg_pool2d(mm, 2)
        aw = mm.sum(0, keepdim=True).clamp(0, 1)
        mm = push_pull_t(mm.permute(1, 0, 2, 3), (aw > 1e-4).float()).permute(1, 0, 2, 3)
        return mm / mm.sum(0, keepdim=True).clamp(min=1e-6), aw
    masks, anywin = to_uv(msk)
    dmasks = to_uv(dmsk)[0] if dmsk is not None else None
    del msk, dmsk
    if MS != S:
        anywin = _up(anywin, (S, S))
    torch.cuda.empty_cache() if dev.type == "cuda" else None
    tex = torch.cat([multiband(imgs[:, c:c + 1].float(), masks, 6, dmasks, DETAIL_LEVELS) for c in range(3)], 0)   # (3,S,S)
    conf = anywin[0, 0]

    # ---- bosluk rengi: sac derisi -> sac medyani, diger -> ten medyani
    covered = has
    tex_flat = tex.view(3, -1)
    def med(sel):
        return tex_flat[:, vidx[sel]].median(1).values if int(sel.sum()) > 100 else None
    skin = med(covered & face_tex & (Wst[:, ref] > 0.3)) if face_tex is not None else None
    if skin is None:
        skin = med(covered) if int(covered.sum()) > 100 else torch.tensor([150., 170., 200.], device=dev)
    hair = med(covered & hair_tex) if hair_tex is not None else None
    fillc = skin[:, None].expand(3, S * S).clone()
    if hair is not None:
        hreg = torch.zeros(S * S, device=dev, dtype=torch.bool)
        hreg[vidx[hair_fill]] = True
        fillc[:, hreg] = hair[:, None]
    hole = (conf < 0.5).view(-1)
    # gorulmeyen bolge: komsudan uzaklastikca dolgu rengine
    holes_np = hole.view(S, S).cpu().numpy().astype(np.uint8)
    dist = torch.tensor(cv2.distanceTransform(holes_np, cv2.DIST_L2, 3), device=dev).view(-1)
    # sac derisi: kisa mesafede sac rengine; ten (cene alti, boyun, ense): komsu gercek renk push-pull ile yayilir,
    # duz ten medyanina ancak cok uzakta gecer (cene altinda acik renkli bulanik dikdortgen birakiyordu)
    far = torch.full_like(dist, S * HOLE_FILL_SKIN)
    if hair is not None:
        far[hreg] = S * 0.02
    a = (dist / far).clamp(0, 1) * hole
    tex_flat = tex_flat * (1 - a) + fillc * a
    out = tex_flat.view(3, S, S).permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
    if os.environ.get("BURUN3D_TEXDEBUG"):
        dbg = np.zeros((S * S, 3), np.uint8)
        pal = np.array([[0, 0, 255], [0, 255, 0], [255, 0, 0], [0, 255, 255], [255, 0, 255], [255, 255, 0],
                        [128, 128, 255], [128, 255, 128], [255, 128, 128], [0, 128, 255], [255, 255, 255]], np.uint8)
        bi = best.cpu().numpy(); hv = has.cpu().numpy(); vi = vidx.cpu().numpy()
        dbg[vi[hv]] = pal[bi[hv] % len(pal)]
        dbg[vi[~hv]] = (40, 40, 40)
        cv2.imwrite(os.environ["BURUN3D_TEXDEBUG"], dbg.reshape(S, S, 3))
        stats["debug_names"] = names
    stats["coverage"] = float(has.float().mean())
    stats["hole_texels"] = int(hole.sum())
    stats["skin_bgr"] = [round(float(x), 1) for x in skin]
    stats["hair_bgr"] = None if hair is None else [round(float(x), 1) for x in hair]
    stats["winner_share"] = {n: round(float(((best == k) & has).float().mean()), 3) for k, n in enumerate(names)}
    stats["elapsed_s"] = round(time.perf_counter() - t0, 3)
    del imgs, masks, Cst, Wst
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out, stats
