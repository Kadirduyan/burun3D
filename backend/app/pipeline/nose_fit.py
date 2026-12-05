"""Burun ince ayari: yalniz FLAME burun maskesi koseleri serbest kayar (fp32).

Kayiplar:
  - burun landmarklari (tum landmarkli gorunumler, kameralar sabit)
  - profil siluet (±90 ve |yaw|>60 video kareleri): orta cizgi burun koseleri kisi maskesi
    sinirina yapisir (sinira uzaklik haritasi, grid_sample ile turevlenebilir)
  - VGGT nokta bulutu (varsa): iki yonlu, kirpilmis chamfer
Duzenleme: kenar-Laplacian (sekil korunur), ||delta||^2, zayif simetri; maske sinirinda delta -> 0.
Bir sey ters giderse kaba fit korunur (cagiran taraf try/except ile).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as Fnn

from ..nose.regions import mask_falloff, mirror_map
from .camera import Camera, axis_angle_to_matrix, project_t
from .fit import NOSE_MP, SAT_YAW, ViewObs
from .flame import LandmarkEmbedding, landmarks_3d

MM = 0.001
import os as _os
CAM_BAND = not _os.environ.get("BURUN3D_CAM_FULL")
RADIX_W = 0.5 if _os.environ.get("BURUN3D_RADIX") else 0.0   # nasion bolgesi: DENENDI, REDDEDILDI (docs/notlar.md)
RADIX_R = 16 * MM
# burun deligi: on (|yaw| < NOSTRIL_YAW) goruntulerde koyu delik lekesinin agirlik merkezi = modelin GORUNEN burun
# deligi bosluk koselerinin (asagi bakan + icbukey) izdusum merkezi. Kanatta "ikinci burun deligi" lekesini giderir.
NOSTRIL_W = float(_os.environ.get("BURUN3D_NOSTRIL_W", 0.0))   # VARSAYILAN KAPALI: delik konumu 34->9 px iyilesti ama
# 12 arac testinde uzunluk/kolumella ters ucgen + simetri 0,44 mm (docs/notlar.md). Acmak icin 2000.
NOSTRIL_YAW = 25.0
NOSTRIL_SYM = float(_os.environ.get("BURUN3D_NOSTRIL_SYM", 0.3))
NOSTRIL_EDGE = float(_os.environ.get("BURUN3D_NOSTRIL_EDGE", 20.0))
NOSTRIL_ORIENT = float(_os.environ.get("BURUN3D_NOSTRIL_ORIENT", 50.0))
NOSTRIL_ROI = [48, 64, 98, 97, 2, 326, 327, 294, 278, 4, 1, 115, 344, 219, 439]


def nostril_blobs(img: np.ndarray, lm: np.ndarray) -> dict:
    """On goruntude iki burun deligi lekesinin merkezleri (piksel). Doner {"L": (x,y), "R": (x,y)} (bulunanlar)."""
    H, W = img.shape[:2]
    pts = lm[NOSTRIL_ROI, :2].astype(np.float32)
    roi = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(roi, cv2.convexHull(pts).astype(np.int32), 1)
    if roi.sum() < 200:
        return {}
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    thr = 0.55 * float(np.median(g[roi > 0]))
    blob = ((g < thr) & (roi > 0)).astype(np.uint8)
    blob = cv2.morphologyEx(blob, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(blob)
    amin = max(15, 0.004 * roi.sum())
    mid = float(lm[2, 0])
    out = {}
    for side, sel in (("L", lambda x: x < mid), ("R", lambda x: x >= mid)):
        ks = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= amin and sel(cen[k, 0])]
        if ks:
            m = np.isin(lab, ks)
            ys, xs = np.nonzero(m)
            out[side] = (float(xs.mean()), float(ys.mean()), int(m.sum()))
    return out


@dataclass
class NoseFitResult:
    verts: np.ndarray
    cameras: dict[str, Camera]
    max_shift_mm: float
    mean_shift_mm: float
    losses: dict
    elapsed_s: float
    used: dict


def _edges(faces: np.ndarray, sub: np.ndarray) -> np.ndarray:
    s = set(sub.tolist())
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.sort(e, 1)
    e = np.unique(e, axis=0)
    keep = np.array([a in s or b in s for a, b in e])
    return e[keep]


def _boundary_dt(mask: np.ndarray) -> np.ndarray:
    """Maske sinirina piksel uzakligi (ic ve dis)."""
    m = (mask > 0).astype(np.uint8)
    inner = cv2.distanceTransform(m, cv2.DIST_L2, 3)
    outer = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    return np.maximum(inner, outer).astype(np.float32)


def _sample(img_t: torch.Tensor, uv_px: torch.Tensor, W: int, H: int) -> torch.Tensor:
    g = torch.stack([uv_px[:, 0] / (W - 1) * 2 - 1, uv_px[:, 1] / (H - 1) * 2 - 1], 1)
    return Fnn.grid_sample(img_t[None, None], g[None, None], align_corners=True, mode="bilinear",
                           padding_mode="border")[0, 0, 0]


def refine_nose(verts: np.ndarray, faces: np.ndarray, masks: dict[str, np.ndarray], emb: LandmarkEmbedding,
                views: list[ViewObs], cameras: dict[str, Camera], vggt_points: Optional[np.ndarray] = None,
                iters: int = 250, device: str = "cpu", max_shift_mm: float = 6.0) -> NoseFitResult:
    t0 = time.perf_counter()
    dev = torch.device(device)
    V0 = torch.tensor(verts, dtype=torch.float32, device=dev)
    F_t = torch.tensor(faces, device=dev)
    nose = masks["nose"]
    w_np = mask_falloff(verts, nose, 4 * MM)
    # burun koku / nasion (gozler arasi, alin-burun gecisi): DUSUK serbestlik (agirlik <= RADIX_W), goz bolgesi,
    # goz kureleri ve alin ust kismi sabit -> Laplacian kapaklari/kaslari bozmaz. Kisi 2 NF: model 150 / foto 140.
    if RADIX_W > 0:
        top = nose[np.abs(verts[nose, 0] - np.median(verts[nose, 0])) < 3 * MM]
        root = verts[top[np.argmax(verts[top, 1])]]
        d = np.linalg.norm(verts - root, axis=1)
        frozen = np.zeros(len(verts), bool)
        for k in ("left_eye_region", "right_eye_region", "left_eyeball", "right_eyeball"):
            if k in masks:
                frozen[masks[k]] = True
        wr = RADIX_W * np.clip(1 - d / RADIX_R, 0, 1) ** 2 * (np.abs(verts[:, 0] - root[0]) < 10 * MM) * ~frozen
        w_np = np.maximum(w_np, wr)
    act = np.nonzero(w_np > 0)[0]
    act_t = torch.tensor(act, device=dev)
    w_t = torch.tensor(w_np[act], dtype=torch.float32, device=dev)[:, None]
    delta = torch.zeros(len(act), 3, device=dev, requires_grad=True)

    def current():
        return V0.index_add(0, act_t, delta * w_t)

    used = {"landmark_views": [], "silhouette_views": [], "vggt_points": 0}
    # ---------------- landmark terimi (yalniz burun noktalari)
    sel = np.array([int(i) in NOSE_MP for i in emb.mp_idx])
    ef = torch.tensor(emb.face_idx[sel], device=dev)
    eb = torch.tensor(emb.bary[sel], device=dev)
    lmk_terms = []
    for v in views:
        if v.landmarks is None or v.name not in cameras:
            continue
        if v.name.startswith("video") and abs(v.yaw) > SAT_YAW:   # doymus kare: yalniz siluet
            continue
        cam = cameras[v.name]
        S = cam.S
        o = torch.tensor((v.landmarks[emb.mp_idx[sel], :2] - cam.center) / S, dtype=torch.float32, device=dev)
        lmk_terms.append((o, torch.tensor(cam.R, dtype=torch.float32, device=dev),
                          torch.tensor(cam.t, dtype=torch.float32, device=dev), cam.f / S, v.weight))
        used["landmark_views"].append(v.name)

    # ---------------- siluet terimi (profil)
    mid_all = np.nonzero(np.abs(verts[:, 0] - np.median(verts[nose, 0])) < 1.5 * MM)[0]
    face_set = masks.get("face", np.arange(len(verts)))
    mid_nose = np.intersect1d(mid_all, act)
    mid_face = np.setdiff1d(np.intersect1d(mid_all, face_set), act)
    mid_full = mid_face
    # kamera ayari icin yalniz alin-burun kokü-ust dudak bandi: cene/sakal ve alin ustu sac konturu bozar
    # (Kisi 1 sol profil ~4-5 mm). Bant: burun altinin 12 mm altindan burun ustunun 25 mm ustune.
    if CAM_BAND:
        ny = verts[nose, 1]
        band = (verts[mid_face, 1] > ny.min() - 12 * MM) & (verts[mid_face, 1] < ny.max() + 25 * MM)
        if band.sum() >= 8:
            mid_face = mid_face[band]
    sil_terms, new_cams = [], dict(cameras)
    for v in views:
        if v.mask is None or abs(v.yaw) < 60 or v.name not in cameras:
            continue
        cam = cameras[v.name]
        dt = torch.tensor(_boundary_dt(v.mask), device=dev)
        H, W = v.mask.shape
        # profil kamerasini once burun DISI orta cizgiyle siluete oturt (yerel ince ayar, nominal acidan).
        # Denendi/birakildi: aci-egim izgara aramasi + on kontur (_profile_camera): sakal/sac on konturu
        # bozdugu icin gercek kisilerde kontur 2.7 -> 11.7 mm kotulesti (docs/notlar.md).
        R0 = torch.tensor(cam.R, dtype=torch.float32, device=dev)
        cc = torch.tensor(cam.center, dtype=torch.float32, device=dev)
        Xa = V0[torch.tensor(mid_full, device=dev)]
        Xb = V0[torch.tensor(mid_face, device=dev)]

        def dist_loss(X, R, tt):
            uv, _ = project_t(X, R, tt, torch.tensor(cam.f, device=dev))
            return torch.sqrt(_sample(dt, uv + cc, W, H).pow(2) + 1).mean()

        def refine_cam(main, anchor, w_anchor):
            r = torch.zeros(3, device=dev, requires_grad=True)
            tt = torch.tensor(cam.t, dtype=torch.float32, device=dev, requires_grad=True)
            opt = torch.optim.Adam([r, tt], lr=2e-3)
            for _ in range(120):
                opt.zero_grad()
                R = axis_angle_to_matrix(r) @ R0
                loss = dist_loss(main, R, tt)
                if anchor is not None:
                    loss = loss + w_anchor * dist_loss(anchor, R, tt)
                loss.backward()
                opt.step()
            with torch.no_grad():
                R = axis_angle_to_matrix(r) @ R0
                return R, tt.detach(), float(dist_loss(Xa, R, tt)), float(dist_loss(Xb, R, tt))

        # A: tum orta cizgi (eski). B: alin-burun-ust dudak bandi (+ zayif tum cizgi).
        # B secilir: bantta daha iyi VE tum cizgide A'nin 1,5 katini asmiyorsa (Kisi 2'de B yerel minimuma kaydi).
        R, tt, fa, ba = refine_cam(Xa, None, 0.0)
        choice, dbg = "full", {"full": [round(fa, 2), round(ba, 2)]}
        if CAM_BAND and len(mid_face) < len(mid_full):
            Rb, tb, fb, bb = refine_cam(Xb, Xa, 0.3)
            dbg["band"] = [round(fb, 2), round(bb, 2)]
            if bb < ba and fb < 1.5 * fa:
                R, tt, choice = Rb, tb, "band"
        used.setdefault("profile_cam", {})[v.name] = {"choice": choice, "loss_full_band_px": dbg}
        new_cams[v.name] = Camera(R.cpu().numpy().astype(np.float64), tt.cpu().numpy().astype(np.float64),
                                  cam.f, cam.width, cam.height, cam.name, {**cam.meta, "silhouette_refined": True})
        sil_terms.append((dt, R.detach(), tt.detach(), cam.f, torch.tensor(cam.center, dtype=torch.float32, device=dev),
                          W, H, max(cam.width, cam.height)))
        used["silhouette_views"].append(v.name)

    # ---------------- burun deligi (on goruntuler)
    nos_terms = []
    if NOSTRIL_W > 0:
        from .raster import rasterize
        from .texture import _vertex_normals

        Nv = _vertex_normals(verts, faces)
        nb = [set() for _ in range(len(verts))]
        for a, b_, c_ in faces[np.isin(faces, nose).any(1)]:
            nb[a] |= {b_, c_}; nb[b_] |= {a, c_}; nb[c_] |= {a, b_}
        conc = np.array([np.dot(verts[list(nb[i])].mean(0) - verts[i], Nv[i]) if nb[i] else 0.0 for i in nose])
        cav = nose[(Nv[nose, 1] < -0.3) & (conc > 0.1 * MM)]
        for v in views:
            if (v.landmarks is None or v.image is None or v.name not in cameras or abs(v.yaw) > NOSTRIL_YAW):
                continue
            cam = cameras[v.name]
            bl = nostril_blobs(v.image, v.landmarks)
            if not bl:
                continue
            sc = min(1.0, 800 / max(cam.width, cam.height))
            p2, z = cam.project(verts)
            _, _, zb = rasterize(p2 * sc, z, faces, round(cam.height * sc), round(cam.width * sc))
            pc = p2[cav]
            xi = np.clip(np.round(pc[:, 0] * sc).astype(int), 0, zb.shape[1] - 1)
            yi = np.clip(np.round(pc[:, 1] * sc).astype(int), 0, zb.shape[0] - 1)
            vis = z[cav] <= zb[yi, xi] + 1.5 * MM
            mid = float(v.landmarks[2, 0])
            for side, (bx, by, area) in bl.items():
                sd = (pc[:, 0] < mid) if side == "L" else (pc[:, 0] >= mid)
                # gorunen bosluk koseleri; yoksa (FLAME deligi onden kapali: Kisi 1) o taraftaki tum bosluk koseleri
                sel = vis & sd if (vis & sd).sum() >= 3 else sd
                if sel.sum() < 3:
                    continue
                c0 = pc[sel].mean(0)
                nos_terms.append((torch.tensor(cav[sel], device=dev),
                                  torch.tensor(cam.R, dtype=torch.float32, device=dev),
                                  torch.tensor(cam.t, dtype=torch.float32, device=dev), cam.f / cam.S,
                                  torch.tensor((np.array([bx, by]) - cam.center) / cam.S, dtype=torch.float32, device=dev),
                                  v.weight))
                used.setdefault("nostril", {}).setdefault(v.name, {})[side] = {
                    "blob_px": [round(bx, 1), round(by, 1)], "area_px": area, "n_verts": int(sel.sum()), "visible": int((vis & sd).sum()),
                    "err_before_px": round(float(np.linalg.norm(c0 - [bx, by])), 1)}

    # ---------------- VGGT
    vg = None
    if vggt_points is not None and len(vggt_points) > 50:
        vg = torch.tensor(vggt_points, dtype=torch.float32, device=dev)
        used["vggt_points"] = int(len(vggt_points))

    if not lmk_terms and not sil_terms and vg is None and not nos_terms:
        return NoseFitResult(verts, cameras, 0.0, 0.0, {}, time.perf_counter() - t0, used)

    # ---------------- duzenleme yapilari
    pos = {int(a): i for i, a in enumerate(act)}
    E_np = _edges(faces, act)
    n_act = len(act)  # aktif disi uc -> sifir satiri (indeks n_act)
    E = torch.tensor([[pos.get(int(a), n_act), pos.get(int(b), n_act)] for a, b in E_np], device=dev)
    zero_row = torch.zeros(1, 3, device=dev)
    mir = mirror_map(verts, act)
    mir_local = torch.tensor([pos.get(int(m), i) for i, m in enumerate(mir)], device=dev)
    flip = torch.tensor([-1.0, 1.0, 1.0], device=dev)
    mid_nose_t = torch.tensor(mid_nose, device=dev)

    # burun deligi terimi acikken: aktif bolgede kenar uzunlugu ve ucgen yonu korunur (bosluk icindeki kucuk
    # ucgenler buzulup arac uclarinda ters donmesin)
    if nos_terms:
        Eg = torch.tensor(E_np, device=dev)
        L0 = (V0[Eg[:, 0]] - V0[Eg[:, 1]]).norm(dim=1).clamp(min=0.05 * MM)
        Fa = torch.tensor(faces[np.isin(faces, act).any(1)], device=dev)
        def _n(X):
            return torch.cross(X[Fa[:, 1]] - X[Fa[:, 0]], X[Fa[:, 2]] - X[Fa[:, 0]], dim=1)
        N0 = Fnn.normalize(_n(V0), dim=1)
    opt = torch.optim.Adam([delta], lr=2e-4)
    losses = {}
    for i in range(iters):
        opt.zero_grad()
        V = current()
        total = torch.zeros((), device=dev)
        if lmk_terms:
            L = landmarks_3d(V, F_t, ef, eb)
            lt = sum(w * (project_t(L, R, t, torch.tensor(f, device=dev))[0] - o).norm(dim=1).mean()
                     for o, R, t, f, w in lmk_terms) / len(lmk_terms)
            total = total + 50.0 * lt
            losses["landmark"] = float(lt.detach())
        if sil_terms and len(mid_nose):
            st = 0.0
            for dt, R, t, f, c, W, H, S in sil_terms:
                uv, _ = project_t(V[mid_nose_t], R, t, torch.tensor(f, device=dev))
                st = st + (_sample(dt, uv + c, W, H) / S).pow(2).mean()
            st = st / len(sil_terms)
            total = total + 2000.0 * st
            losses["silhouette"] = float(st.detach())
        if vg is not None:
            Pn = V[act_t]
            d = torch.cdist(vg, Pn)
            a = d.min(1).values.clamp(max=4 * MM).pow(2).mean()
            b = d.min(0).values.clamp(max=4 * MM).pow(2).mean()
            ct = (a + 0.5 * b) / (MM * MM)
            total = total + 0.05 * ct
            losses["vggt"] = float(ct.detach())
        if nos_terms:
            nt = 0.0
            for idx, R, t, f, tgt, w in nos_terms:
                uv, _ = project_t(V[idx], R, t, torch.tensor(f, device=dev))
                nt = nt + w * (uv.mean(0) - tgt).pow(2).sum()
            nt = nt / len(nos_terms)
            total = total + NOSTRIL_W * nt
            losses["nostril"] = float(nt.detach())
        D = delta * w_t
        Dp = torch.cat([D, zero_row])
        lap = (Dp[E[:, 0]] - Dp[E[:, 1]]).pow(2).sum(1).mean() / (MM * MM)
        sym = ((D * flip)[mir_local] - D).pow(2).sum(1).mean() / (MM * MM)
        mag = D.pow(2).sum(1).mean() / (MM * MM)
        # burun deligi terimi taraf taraf ceker: simetri daha guclu (araclarin ayna esleri ve ters ucgen testi)
        total = total + 0.5 * lap + (NOSTRIL_SYM if nos_terms else 0.02) * sym + 0.005 * mag
        if nos_terms:
            Lc = (V[Eg[:, 0]] - V[Eg[:, 1]]).norm(dim=1)
            edge = ((Lc - L0) / L0).pow(2).mean()
            Nc = Fnn.normalize(_n(V), dim=1)
            orient = torch.relu(0.5 - (Nc * N0).sum(1)).pow(2).mean()     # 60 dereceden fazla donen ucgen
            total = total + NOSTRIL_EDGE * edge + NOSTRIL_ORIENT * orient
            losses["edge"] = float(edge.detach()); losses["orient"] = float(orient.detach())
        total.backward()
        opt.step()
        with torch.no_grad():  # emniyet: en fazla max_shift_mm
            n = delta.norm(dim=1, keepdim=True)
            delta.mul_(torch.clamp(max_shift_mm * MM / (n + 1e-12), max=1.0))
    losses.update({"laplacian": float(lap), "symmetry": float(sym)})
    with torch.no_grad():
        if nos_terms and _os.environ.get("BURUN3D_NOSTRIL_SYMFIX"):
            # burun deligi terimi taraf taraf ceker: son yer degistirme ayna esleriyle simetriklestirilir
            # (araclarin ayna testi + ters ucgen; delik konumu her iki tarafta ortalama duzelir)
            Dw = delta * w_t
            Ds = 0.5 * (Dw + (Dw * flip)[mir_local])
            delta.copy_(Ds / w_t.clamp(min=1e-6))
        D = (delta * w_t).norm(dim=1)
        out = current().cpu().numpy()
        if nos_terms and "nostril" in used:
            k = 0
            for vn_, sides in used["nostril"].items():
                for side, d in sides.items():
                    idx, R, t, f, tgt, w = nos_terms[k]; k += 1
                    uv, _ = project_t(torch.tensor(out[idx.cpu().numpy()]), R.cpu(), t.cpu(), torch.tensor(f))
                    d["err_after_px"] = round(float((uv.mean(0) - tgt.cpu()).norm() * cameras[vn_].S), 1)
    return NoseFitResult(out, new_cams, float(D.max() / MM), float(D.mean() / MM), losses,
                         time.perf_counter() - t0, used)

