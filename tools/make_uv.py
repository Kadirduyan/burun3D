"""FLAME 2023 Open icin KENDI UV acilimimiz (xatlas, MIT). FLAME doku uzayi (ticari degil) KULLANILMAZ.

Yuz bolgesi (FLAME_masks 'face') ayri acilir ve texel yogunlugu artirilir (dogrusal x2.2 -> alan ~x4.8),
goz kureleri x1.5, geri kalan (sac derisi, kulak, boyun) x1. Parcalar 3D alanlarina gore olceklenip
raf (shelf) yontemiyle tek atlasa paketlenir.

Kullanim:  python tools/make_uv.py            -> assets/flame/flame_uv.npz (vt, ft, f)
Gecerse:   "UV: TAMAM" (ortusme yok, tum ucgenler atlasta, yuz yogunlugu oran raporu)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DENSITY = {"face": 2.2, "eyes": 1.5, "rest": 1.0}
FRONT_ISLAND = True
FRONT_Z = 0.025          # m, kulak merkezinin onu
PAD = 3.0 / 4096 * 2      # paketlemede parca arasi bosluk (4096 dokuda ~6 texel)


def _charts(idx: np.ndarray, n_uv: int) -> np.ndarray:
    """UV ucgenlerinin baglanti bilesenleri -> ucgen basina parca no."""
    parent = np.arange(n_uv)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in idx:
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry
    roots = np.array([find(i) for i in range(n_uv)])
    _, lab = np.unique(roots[idx[:, 0]], return_inverse=True)
    return lab


def _tri_area3(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def _tri_area2(U, F):
    a, b, c = U[F[:, 0]], U[F[:, 1]], U[F[:, 2]]
    return 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def unwrap_part(V: np.ndarray, F: np.ndarray, density: float):
    """Bir alt mesh -> parcalar: [(uv(n,2) metrik olcekli, tri(k,3) yerel uv indeksi, orijinal yuz no)]"""
    import xatlas

    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    vm, idx, uvs = xatlas.parametrize(V[used].astype(np.float32), remap[F].astype(np.uint32))
    idx = idx.astype(np.int64)
    # xatlas ucgen sirasini korur: idx[i] <-> F[i]
    assert len(idx) == len(F)
    assert (vm[idx] == remap[F]).all(), "xatlas ucgen sirasi beklenmedik"
    lab = _charts(idx, len(uvs))
    Vl = V[used]
    parts = []
    for c in range(lab.max() + 1):
        tri = np.nonzero(lab == c)[0]
        loc = idx[tri]
        uv_ids, inv = np.unique(loc, return_inverse=True)
        U = uvs[uv_ids].astype(np.float64)
        T = inv.reshape(-1, 3)
        a3 = _tri_area3(Vl[vm[uv_ids]], T).sum()
        a2 = _tri_area2(U, T).sum()
        U = (U - U.min(0)) * (np.sqrt(a3 / max(a2, 1e-20)) * density)   # metrik olcek x yogunluk
        # en kucuk sinir kutusu icin PCA dondurme
        C = U - U.mean(0)
        _, _, Vt = np.linalg.svd(C, full_matrices=False)
        U = C @ Vt.T
        U -= U.min(0)
        if np.ptp(U[:, 1]) > np.ptp(U[:, 0]):
            U = U[:, ::-1]
        parts.append((U, T, tri))
    return parts


def lscm_part(V: np.ndarray, F: np.ndarray, density: float):
    """Yuz bolgesi TEK parca: Least Squares Conformal Map (Levy 2002), iki uzak kose sabit.
    Yuzde dikis olmaz (burun orta cizgisi kesilmez). Donus: unwrap_part ile ayni bicim."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import lsqr

    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    T = remap[F]
    P = V[used]
    n = len(P)
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    e1 = b - a
    nrm = np.cross(e1, c - a)
    A2 = np.linalg.norm(nrm, axis=1)                       # 2*alan
    ex = e1 / np.linalg.norm(e1, axis=1, keepdims=True)
    ey = np.cross(nrm / A2[:, None], ex)
    loc = np.stack([np.zeros((len(T), 2)), np.c_[(e1 * ex).sum(1), (e1 * ey).sum(1)],
                    np.c_[((c - a) * ex).sum(1), ((c - a) * ey).sum(1)]], 1)   # (m,3,2)
    # gradyan katsayilari: grad f = sum_k f_k g_k, g_k = rot90(p_{k+2}-p_{k+1}) / (2A)
    g = np.zeros((len(T), 3, 2))
    for k in range(3):
        d = loc[:, (k + 2) % 3] - loc[:, (k + 1) % 3]
        g[:, k] = np.c_[-d[:, 1], d[:, 0]] / A2[:, None]
    w = np.sqrt(A2 / 2)
    # konformluk: du/dx - dv/dy = 0 ; du/dy + dv/dx = 0   (bilinmeyenler: u 0..n-1, v n..2n-1)
    rows, cols, vals = [], [], []
    m = len(T)
    for k in range(3):
        idx = T[:, k]
        rows += [np.arange(m), np.arange(m), m + np.arange(m), m + np.arange(m)]
        cols += [idx, n + idx, idx, n + idx]
        vals += [w * g[:, k, 0], -w * g[:, k, 1], w * g[:, k, 1], w * g[:, k, 0]]
    M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * m, 2 * n))
    # sabitler: en sol ve en sag kose (x), 3D mesafeleriyle
    i0, i1 = int(np.argmin(P[:, 0])), int(np.argmax(P[:, 0]))
    pin = {i0: (0.0, 0.0), i1: (float(np.linalg.norm(P[i1] - P[i0])), 0.0)}
    fixed = np.array([i0, i1, n + i0, n + i1])
    fv = np.array([pin[i0][0], pin[i1][0], pin[i0][1], pin[i1][1]])
    free = np.setdiff1d(np.arange(2 * n), fixed)
    rhs = -M[:, fixed] @ fv
    x = np.zeros(2 * n)
    x[fixed] = fv
    x[free] = lsqr(M[:, free], rhs, atol=1e-12, btol=1e-12, iter_lim=20000)[0]
    U = np.c_[x[:n], x[n:]]
    # yon: 3D'de yukari (y) -> UV'de yukari; ayna ise cevir
    if np.corrcoef(U[:, 1], P[:, 1])[0, 1] < 0:
        U[:, 1] = -U[:, 1]
    sa = (U[T[:, 1], 0] - U[T[:, 0], 0]) * (U[T[:, 2], 1] - U[T[:, 0], 1]) -          (U[T[:, 1], 1] - U[T[:, 0], 1]) * (U[T[:, 2], 0] - U[T[:, 0], 0])
    flips = int((sa < 0).sum()) if (sa > 0).sum() > (sa < 0).sum() else int((sa > 0).sum())
    lscm_part.flipped = (sa < 0) if (sa > 0).sum() > (sa < 0).sum() else (sa > 0)
    a3 = _tri_area3(P, T).sum()
    a2 = _tri_area2(U, T).sum()
    U = (U - U.min(0)) * (np.sqrt(a3 / a2) * density)
    # alan bozulmasi (ucgen bazinda uv/3D alan orani, medyana gore)
    r = _tri_area2(U, T) / np.maximum(_tri_area3(P, T), 1e-20)
    r = r / np.median(r)
    lscm_part.last = {"flips": flips, "area_ratio_p5_p95": [round(float(np.percentile(r, 5)), 2),
                                                           round(float(np.percentile(r, 95)), 2)]}
    return [(U, T, np.arange(len(F)))]


def shelf_pack(sizes: np.ndarray, scale: float, pad: float):
    """sizes (n,2) * scale; uzun olandan kisaya raflara dizer. Donus: konumlar veya None (sigmadi)."""
    order = np.argsort(-sizes[:, 1])
    pos = np.zeros((len(sizes), 2))
    x = y = shelf_h = 0.0
    for i in order:
        w, h = sizes[i] * scale
        if w + 2 * pad > 1.0:
            return None
        if x + w + pad > 1.0:
            y += shelf_h + pad
            x, shelf_h = 0.0, 0.0
        if y + h + pad > 1.0:
            return None
        pos[i] = (x + pad, y + pad)
        x += w + pad
        shelf_h = max(shelf_h, h)
    return pos


def make(out: Path) -> dict:
    from backend.app.pipeline.flame import FLAME, find_flame_files, load_masks

    t0 = time.perf_counter()
    ff = find_flame_files(require_template=False)
    fl = FLAME(ff["model"])
    V = fl.v_template.cpu().numpy().astype(np.float64)
    F = fl.faces.astype(np.int64)
    masks = load_masks(ff["masks"])
    vf = np.zeros(len(V), bool); vf[masks["face"]] = True
    ve = np.zeros(len(V), bool); ve[masks["left_eyeball"]] = True; ve[masks["right_eyeball"]] = True
    # ON BOLGE TEK ADA: yuz + alin + on sac + sakaklar (kulaklarin ~25 mm onu, goz hizasi ustu). Dikis alin/sakak/
    # sac cizgisinden kafa arkasina/tepeye tasinir (sakakta sac icinden gecen ten rengi serit dikisteydi).
    ears = np.concatenate([masks["left_ear"], masks["right_ear"]])
    z_ear = float(V[ears, 2].mean())
    y_eye = float(V[np.concatenate([masks["left_eyeball"], masks["right_eyeball"]]), 1].mean())
    vear = np.zeros(len(V), bool); vear[ears] = True
    front = (V[:, 2] > z_ear + FRONT_Z) & (V[:, 1] > y_eye - 0.01) & ~vear & ~ve
    if FRONT_ISLAND:
        vf |= front
    is_face = vf[F].all(1)
    is_eye = ve[F].all(1) & ~is_face
    groups = {"face": np.nonzero(is_face)[0], "eyes": np.nonzero(is_eye)[0],
              "rest": np.nonzero(~is_face & ~is_eye)[0]}
    # yuz LSCM'de ters donen ucgenler (goz/dudak kivrimi) + 1-halka komsulari yuz parcasindan cikarilir
    moved = 0
    for _ in range(5):
        lscm_part(V, F[groups["face"]], 1.0)
        bad = groups["face"][lscm_part.flipped]
        if not len(bad):
            break
        ring = np.isin(F[groups["face"]], np.unique(F[bad])).any(1)
        out_f = groups["face"][ring]
        groups["face"] = groups["face"][~ring]
        groups["rest"] = np.concatenate([groups["rest"], out_f])
        moved += len(out_f)

    parts = []   # (U, T, orijinal yuz no, grup)
    for g, fids in groups.items():
        fn = lscm_part if g == "face" else unwrap_part
        for U, T, tri in fn(V, F[fids], DENSITY[g]):
            parts.append((U, T, fids[tri], g))
    sizes = np.array([[np.ptp(U[:, 0]), np.ptp(U[:, 1])] for U, *_ in parts])
    lo, hi = 0.0, 1.0 / max(sizes.max(), 1e-9)
    for _ in range(40):   # sigan en buyuk olcek
        mid = 0.5 * (lo + hi)
        if shelf_pack(sizes, mid, PAD) is not None:
            lo = mid
        else:
            hi = mid
    pos = shelf_pack(sizes, lo, PAD)

    vt_list, ft = [], np.zeros((len(F), 3), np.int64)
    base = 0
    for (U, T, fids, g), p in zip(parts, pos):
        vt_list.append(U * lo + p)
        ft[fids] = T + base
        base += len(U)
    vt = np.concatenate(vt_list).astype(np.float32)
    covered = np.zeros(len(F), bool)
    for _, _, fids, _ in parts:
        covered[fids] = True

    # ---- dogrulama: tum ucgenler, ortusme yok (UV rasteri ile), yogunluk orani
    from backend.app.pipeline.raster import rasterize_uv

    R = 1024
    a2 = _tri_area2(vt.astype(np.float64), ft)
    fid_uv, _ = rasterize_uv(vt, ft, R)
    union = (fid_uv >= 0).mean()
    overlap = max(0.0, float(a2.sum() - union) / max(a2.sum(), 1e-9))
    a3 = _tri_area3(V, F)
    dens = {g: float(np.sqrt(a2[f].sum() / a3[f].sum())) for g, f in groups.items()}
    stats = {
        "charts": {g: int(sum(1 for *_, gg in parts if gg == g)) for g in groups},
        "all_faces_mapped": bool(covered.all()),
        "uv_in_unit_square": bool((vt >= 0).all() and (vt <= 1).all()),
        "utilization": round(float(a2.sum()), 3),
        "overlap_frac": round(overlap, 4),
        "face_area_share": round(float(a2[groups["face"]].sum() / a2.sum()), 3),
        "texels_per_mm_4096": {g: round(d * 4096 / 1000, 2) for g, d in dens.items()},
        "face_lscm": getattr(lscm_part, "last", None),
        "face_tris_moved_out": int(moved),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, vt=vt, ft=ft, f=F, info=np.array(str(stats)))
    return stats


if __name__ == "__main__":
    from backend.app.config import FLAME_DIR

    st = make(FLAME_DIR / "flame_uv.npz")
    for k, v in st.items():
        print(f"{k:22s} {v}")
    ok = (st["all_faces_mapped"] and st["uv_in_unit_square"] and st["overlap_frac"] < 0.01
          and st["charts"]["face"] == 1 and st["face_lscm"]["flips"] == 0)
    print("UV: " + ("TAMAM" if ok else "SORUN"))
    sys.exit(0 if ok else 1)
