"""Vektorlu NumPy ucgen rasterlestirici (pytorch3d / nvdiffrast yok).

Ucgenler sinir kutusu boyutuna gore kovalanir; her kova tek seferde (F, B, B) izgarada islenir.
Piksel merkezleri tamsayi koordinattadir.
"""
from __future__ import annotations

import numpy as np

_CHUNK = 3_000_000  # bir seferde islenecek aday piksel sayisi


def _fragments(p2: np.ndarray, faces: np.ndarray, H: int, W: int):
    """Uretec: (piksel_lineer, yuz_idx, bary(N,3)) parcalari."""
    tri = p2[faces].astype(np.float64)                      # (F,3,2)
    mn = np.floor(tri.min(1)).astype(np.int64)
    mx = np.ceil(tri.max(1)).astype(np.int64)
    mn = np.maximum(mn, 0)
    mx = np.minimum(mx, [W - 1, H - 1])
    size = (mx - mn + 1).max(1)
    valid = (mx[:, 0] >= mn[:, 0]) & (mx[:, 1] >= mn[:, 1])
    # dejenere ucgenleri at
    e1 = tri[:, 1] - tri[:, 0]
    e2 = tri[:, 2] - tri[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    valid &= np.abs(area) > 1e-12
    fidx_all = np.nonzero(valid)[0]
    if fidx_all.size == 0:
        return
    B_all = 1 << np.ceil(np.log2(np.maximum(size[fidx_all], 1))).astype(np.int64)
    for B in np.unique(B_all):
        sel = fidx_all[B_all == B]
        n_per = max(1, _CHUNK // int(B * B))
        oy, ox = np.mgrid[0:B, 0:B]
        for s in range(0, sel.size, n_per):
            f = sel[s:s + n_per]
            px = mn[f, 0][:, None, None] + ox[None]
            py = mn[f, 1][:, None, None] + oy[None]
            inb = (px <= mx[f, 0][:, None, None]) & (py <= mx[f, 1][:, None, None])
            t = tri[f]
            a = area[f][:, None, None]
            x0, y0 = t[:, 0, 0][:, None, None], t[:, 0, 1][:, None, None]
            x1, y1 = t[:, 1, 0][:, None, None], t[:, 1, 1][:, None, None]
            x2, y2 = t[:, 2, 0][:, None, None], t[:, 2, 1][:, None, None]
            w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / a
            w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / a
            w2 = 1.0 - w0 - w1
            eps = -1e-9
            inside = inb & (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
            k, iy, ix = np.nonzero(inside)
            if k.size == 0:
                continue
            pix = py[k, iy, ix] * W + px[k, iy, ix]
            bary = np.stack([w0[k, iy, ix], w1[k, iy, ix], w2[k, iy, ix]], 1)
            yield pix, f[k], bary


def rasterize(p2: np.ndarray, depth: np.ndarray, faces: np.ndarray, H: int, W: int):
    """Z-buffer'li rasterlestirme. p2 (V,2) piksel, depth (V,) (kucuk = yakin).

    Donus: face_id (H,W) int (-1 bos), bary (H,W,3), zbuf (H,W) (bos = inf).
    """
    face_id = np.full(H * W, -1, np.int64)
    bary_out = np.zeros((H * W, 3), np.float32)
    zbuf = np.full(H * W, np.inf)
    for pix, f, b in _fragments(p2, faces, H, W):
        z = (depth[faces[f]] * b).sum(1)
        order = np.lexsort((z, pix))
        pix, f, b, z = pix[order], f[order], b[order], z[order]
        first = np.ones(pix.size, bool)
        first[1:] = pix[1:] != pix[:-1]
        pix, f, b, z = pix[first], f[first], b[first], z[first]
        closer = z < zbuf[pix]
        pix, f, b, z = pix[closer], f[closer], b[closer], z[closer]
        zbuf[pix] = z
        face_id[pix] = f
        bary_out[pix] = b
    return face_id.reshape(H, W), bary_out.reshape(H, W, 3), zbuf.reshape(H, W)


def rasterize_uv(vt: np.ndarray, ft: np.ndarray, size: int):
    """UV uzayinda rasterlestirme (ortusme yok). v ekseni yukari -> goruntu satiri asagi."""
    p2 = np.stack([vt[:, 0] * size - 0.5, (1.0 - vt[:, 1]) * size - 0.5], 1)
    face_id, bary, _ = rasterize(p2, np.zeros(len(vt)), ft, size, size)
    return face_id, bary
