"""VGGT (bf16, <=10 kare, 518 px) -> nokta bulutu -> FLAME uzayina benzerlik donusumu -> burun noktalari.

GUCLENDIRICIDIR: agirlik yoksa, VRAM yetmezse ya da hizalama kalitesi kotuyse otomatik atlanir;
akis yine model uretir. third_party/vggt/requirements.txt KURULMAZ, yalniz sys.path'e eklenir.
VGGT-1B checkpoint ticari degil (README'de isaretli).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..config import THIRD_PARTY, VGGT_WEIGHTS
from .fit import NOSE_MP

SIDE = 518
MAX_FRAMES = 6          # tepe VRAM < 6,5 GB (11 kare 7,57 GB; 7 kare 6,72 GB olculdu)
GB_PER_FRAME = 0.62     # olculen (ayrilmis bellek, agirliklar 2,36 GB haric)
VRAM_MARGIN_GB = 0.8    # OBS / suruculer icin pay


def select_inputs(inputs: list, max_frames: int = MAX_FRAMES) -> list:
    """Once fotograflar (noktali olanlar onde), kalan yer videodan esit aralikli karelerle doldurulur."""
    photos = [i for i in inputs if not i.name.startswith("video")]
    vids = [i for i in inputs if i.name.startswith("video")]
    photos.sort(key=lambda i: i.landmarks is None)
    out = photos[:max_frames]
    k = max_frames - len(out)
    if k > 0 and vids:
        idx = np.unique(np.linspace(0, len(vids) - 1, min(k, len(vids))).round().astype(int))
        out += [vids[j] for j in idx]
    return out


def frames_fitting_vram(torch, wanted: int) -> int:
    """Bos VRAM'e gore calistirilabilecek kare sayisi (0 = VGGT atlanmali)."""
    if not torch.cuda.is_available():
        return 0
    free, _ = torch.cuda.mem_get_info()
    free_gb = free / 2**30 - VRAM_MARGIN_GB
    return int(max(0, min(wanted, free_gb // GB_PER_FRAME)))
RMS_GATE_MM = 3.5   # 4,2 mm hizalamada (Kisi 1) burun konturu 4,0 -> 6,1 mm kotulesti; 3,2 mm (Kisi 2) iyilestirdi
MIN_PAIRS = 30


@dataclass
class VGGTInput:
    name: str
    image: np.ndarray                    # BGR
    landmarks: Optional[np.ndarray]      # (478,2+) piksel
    bbox: Optional[tuple] = None         # yuz/kafa kutusu (landmark yoksa)


@dataclass
class VGGTResult:
    used: bool
    reason: str = ""
    points: Optional[np.ndarray] = field(default=None, repr=False)   # (N,3) FLAME uzayi, burun
    rms_mm: float = float("nan")
    n_pairs: int = 0
    scale: float = float("nan")
    elapsed_s: float = 0.0
    n_frames: int = 0

    def to_dict(self):
        return {"used": self.used, "reason": self.reason, "rms_mm": None if np.isnan(self.rms_mm) else round(self.rms_mm, 2),
                "n_pairs": self.n_pairs, "n_points": 0 if self.points is None else int(len(self.points)),
                "scale": None if np.isnan(self.scale) else round(self.scale, 5), "elapsed_s": round(self.elapsed_s, 3),
                "n_frames": self.n_frames}


class VGGTRunner:
    def __init__(self, device: str = "cuda"):
        import torch

        if not VGGT_WEIGHTS.exists():
            raise FileNotFoundError("VGGT agirliklari yok (assets/vggt/model.pt)")
        p = str(THIRD_PARTY / "vggt")
        if p not in sys.path:
            sys.path.insert(0, p)
        from vggt.models.vggt import VGGT

        self.torch = torch
        self.device = device
        model = VGGT()
        state = torch.load(str(VGGT_WEIGHTS), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        del state
        # 8 GB VRAM: agirliklar bf16 (yalniz VGGT'de bf16 serbest)
        self.model = model.eval().to(device=device, dtype=torch.bfloat16)

    def warmup(self):
        x = self.torch.zeros(2, 3, SIDE, SIDE, device=self.device)
        self.infer(x)

    def infer(self, imgs):
        torch = self.torch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = imgs[None].to(torch.bfloat16)
            agg, ps_idx = self.model.aggregator(x)
            pts, conf = self.model.point_head(agg, images=x, patch_start_idx=ps_idx)
        return pts[0].float(), conf[0].float()


def _crop(inp: VGGTInput) -> tuple[np.ndarray, float, float, float]:
    """Yuz merkezli kare kirpim -> 518. Donus: rgb, x0, y0, olcek (piksel_kirp = (p - x0) * s)."""
    H, W = inp.image.shape[:2]
    if inp.landmarks is not None:
        x0, y0 = inp.landmarks[:, 0].min(), inp.landmarks[:, 1].min()
        x1, y1 = inp.landmarks[:, 0].max(), inp.landmarks[:, 1].max()
    elif inp.bbox is not None:
        x0, y0, x1, y1 = inp.bbox
    else:
        x0, y0, x1, y1 = 0, 0, W, H
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = max(x1 - x0, y1 - y0) * 1.7
    sx0, sy0 = cx - side / 2, cy - side / 2
    s = SIDE / side
    M = np.array([[s, 0, -sx0 * s], [0, s, -sy0 * s]], np.float32)
    crop = cv2.warpAffine(inp.image, M, (SIDE, SIDE), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(255, 255, 255))
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), sx0, sy0, s


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """dst ~ s R src + t"""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    A, B = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(B.T @ A / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / A.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def run_vggt(runner: VGGTRunner, inputs: list[VGGTInput], model_lmk3d: np.ndarray, emb_mp_idx: np.ndarray,
             nose_verts: np.ndarray) -> VGGTResult:
    """model_lmk3d: gomme landmarklarinin FLAME uzayindaki konumu (L,3) (emb_mp_idx sirasiyla)."""
    t0 = time.perf_counter()
    torch = runner.torch
    inputs = select_inputs(inputs)
    n_ok = frames_fitting_vram(torch, len(inputs))
    if n_ok < 3:
        return VGGTResult(False, f"GPU belleği yetersiz ({n_ok} kare sığıyor), VGGT atlandı",
                          elapsed_s=time.perf_counter() - t0)
    inputs = select_inputs(inputs, n_ok)
    if len([i for i in inputs if i.landmarks is not None]) < 2:
        return VGGTResult(False, "landmarklı en az 2 görüntü gerekli")
    crops = [_crop(i) for i in inputs]
    imgs = torch.tensor(np.stack([c[0] for c in crops]), device=runner.device).permute(0, 3, 1, 2).float() / 255.0
    try:
        pts, conf = runner.infer(imgs)            # (S,H,W,3), (S,H,W)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return VGGTResult(False, "GPU belleği yetmedi", elapsed_s=time.perf_counter() - t0)
    pts, conf = pts.cpu().numpy(), conf.cpu().numpy()
    torch.cuda.empty_cache()

    src, dst, nose_src, nose_conf = [], [], [], []
    nose_sel = np.array([int(i) in NOSE_MP for i in emb_mp_idx])
    for k, (inp, (_, x0, y0, s)) in enumerate(zip(inputs, crops)):
        if inp.landmarks is None:
            continue
        uv = (inp.landmarks[emb_mp_idx, :2] - [x0, y0]) * s
        ui = np.clip(np.round(uv).astype(int), 0, SIDE - 1)
        c = conf[k][ui[:, 1], ui[:, 0]]
        good = c > np.percentile(conf[k], 30)
        src.append(pts[k][ui[good, 1], ui[good, 0]])
        dst.append(model_lmk3d[good])
        # burun poligonu icindeki pikseller
        all_uv = (inp.landmarks[:, :2] - [x0, y0]) * s
        poly = cv2.convexHull(all_uv[sorted(NOSE_MP)].astype(np.float32)).astype(np.int32)
        m = np.zeros((SIDE, SIDE), np.uint8)
        cv2.fillConvexPoly(m, poly, 1)
        ys, xs = np.nonzero(m)
        cc = conf[k][ys, xs]
        keep = cc > np.percentile(conf[k][m > 0], 40)
        nose_src.append(pts[k][ys[keep], xs[keep]])
        nose_conf.append(cc[keep])
    src, dst = np.concatenate(src), np.concatenate(dst)
    if len(src) < MIN_PAIRS:
        return VGGTResult(False, f"güvenilir eşleşme az ({len(src)})", n_pairs=len(src), elapsed_s=time.perf_counter() - t0)

    keep = np.ones(len(src), bool)
    for _ in range(3):  # kirpilmis Umeyama
        s, R, t = umeyama(src[keep], dst[keep])
        res = np.linalg.norm(src @ R.T * s + t - dst, axis=1)
        keep = res <= np.percentile(res, 80)
    rms = float(np.sqrt((res[keep] ** 2).mean()) * 1000)
    if rms > RMS_GATE_MM:
        return VGGTResult(False, f"hizalama zayıf (RMS {rms:.1f} mm)", rms_mm=rms, n_pairs=int(keep.sum()),
                          scale=s, elapsed_s=time.perf_counter() - t0)
    P = np.concatenate(nose_src) @ R.T * s + t
    # burun yuzeyinden 8 mm'den uzak noktalari at
    from scipy.spatial import cKDTree

    d, _ = cKDTree(nose_verts).query(P)
    P = P[d < 0.008]
    if len(P) > 4000:
        P = P[np.random.default_rng(0).choice(len(P), 4000, replace=False)]
    return VGGTResult(len(P) > 50, "" if len(P) > 50 else "burun noktası bulunamadı", P, rms, int(keep.sum()), s,
                      time.perf_counter() - t0, len(inputs))
