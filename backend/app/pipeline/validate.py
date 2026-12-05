"""Kendi kendini dogrulama: model, kestirilen kameralarla HER girdi acisindan render edilir.

Cikti (oturum klasoru): validation/<gorunum>.jpg  (fotograf | render | bindirme) + validation/metrics.json
Metrikler (gorunum basina):
  lmk_rms_px      : MediaPipe noktalari ile modelin izdusen noktalari arasi RMS, 1000 px GENISLIGE normalize
  lmk_nose_rms_px : ayni, yalniz burun noktalari
  sil_iou         : kas-cene bandinda kisi siluet maskesi ile model siluetinin IoU'su
                    (bant: sac hacmi ve boyun/giysi farkini disarida birakir)
  nose_contour_mm : yalniz profil (|yaw|>=60): nasion-subnasale satirlarinda burun on kenarinin ortalama
                    yatay sapmasi, burun derinliginde mm'ye cevrilir
  ssim_face       : yuz bolgesinde (model yuz maskesi) gri tonlu SSIM; doku ayni fotograflardan geldigi icin
                    esas olarak geometrik hizalamayi olcer
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera
from .raster import rasterize
from .render import put_label, render

# MediaPipe 478 indeksleri
MP_NOSE = [1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98, 115, 168, 195, 197, 218, 220, 275, 278, 294, 326, 327, 344, 438, 440]
MP_BROW_MID, MP_CHIN = [9, 8, 168], [152, 175, 199, 200]
MP_NASION, MP_SUBNASALE = [168, 6, 197, 195], [2, 94, 164]
TRI_H = 560          # uclu karelerin yuksekligi
RENDER_MAX = 800     # render en uzun kenari (hiz)

TARGETS = {"lmk_rms_px": ("<", 2.0), "lmk_nose_rms_px": ("<", 1.5), "sil_iou": (">", 0.95), "head_iou": (">", 0.94),
           "nose_contour_mm": ("<", 1.5), "ssim_face": (">", None),
           "sharp_eyes": (">", 0.8), "sharp_nose": (">", 0.8), "sharp_ears": (">", 0.8)}


def model_landmarks(verts: np.ndarray, faces: np.ndarray, emb) -> np.ndarray:
    """(478,3) model noktasi; embedding'de olmayan indeksler NaN."""
    tri = verts[faces[emb.face_idx]]                      # (K,3,3)
    L = (tri * emb.bary[:, :, None]).sum(1)
    out = np.full((478, 3), np.nan)
    out[emb.mp_idx] = L
    return out


def _scaled(cam: Camera, s: float) -> Camera:
    return Camera(cam.R, cam.t, cam.f * s, max(1, round(cam.width * s)), max(1, round(cam.height * s)), cam.name)


def ssim_masked(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    a = a.astype(np.float64); b = b.astype(np.float64)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    g = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    mu_a, mu_b = g(a), g(b)
    sa, sb, sab = g(a * a) - mu_a ** 2, g(b * b) - mu_b ** 2, g(a * b) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a ** 2 + mu_b ** 2 + C1) * (sa + sb + C2))
    m = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return float(s[m].mean()) if m.any() else float("nan")


def validate_view(name: str, image: np.ndarray, person_mask: np.ndarray | None, mp_lmk: np.ndarray | None,
                  yaw: float, cam: Camera, verts, faces, vt, ft, tex, face_tri: np.ndarray, L3: np.ndarray,
                  head_mask: np.ndarray | None = None, chin_v: np.ndarray | None = None,
                  regions: dict | None = None, nose_v: np.ndarray | None = None, out_dir: Path | None = None
                  ) -> tuple[dict, np.ndarray]:
    H, W = image.shape[:2]
    met: dict = {"yaw": round(float(yaw), 1)}
    # ---- landmark yeniden izdusum (tam cozunurluk)
    p_l, _ = cam.project(np.nan_to_num(L3))
    if mp_lmk is not None:
        ok = ~np.isnan(L3[:, 0])
        k = 1000.0 / W
        d = (p_l[ok] - mp_lmk[ok, :2]) * k
        met["lmk_rms_px"] = round(float(np.sqrt((d ** 2).sum(1).mean())), 2)
        nose = np.array([i for i in MP_NOSE if ok[i]])
        dn = (p_l[nose] - mp_lmk[nose, :2]) * k
        met["lmk_nose_rms_px"] = round(float(np.sqrt((dn ** 2).sum(1).mean())), 2)

    # ---- dusuk cozunurlukte render
    s = min(1.0, RENDER_MAX / max(H, W))
    cs = _scaled(cam, s)
    h, w = cs.height, cs.width
    img = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA) if s < 1 else image.copy()
    p2, z = cs.project(verts)
    fid, _, _ = rasterize(p2, z, faces, h, w)
    mm = fid >= 0
    rend = render(verts, faces, vt, ft, tex, cs, bg=0, shade=0.0)
    pm = None
    if person_mask is not None:
        pm = cv2.resize(person_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    # ---- siluet IoU (kas-cene bandi, model noktalarindan)
    pl = p_l * s
    okl = ~np.isnan(L3[:, 0])

    def ly(i, fallback):   # embedding'de olmayan indeks (FLAME eslemesi 105 nokta) -> yedek zincir
        for j in ([i] if isinstance(i, int) else i):
            if okl[j]:
                return int(np.clip(pl[j, 1], 0, h - 1))
        return int(np.clip(fallback, 0, h - 1))

    y0 = ly(MP_BROW_MID, pl[okl, 1].min())
    y1 = ly(MP_CHIN, pl[okl, 1].max())
    y0, y1 = min(y0, y1), max(y0, y1)
    if y1 - y0 < 10:   # profilde nokta zinciri cokerse: model siluetinin dikey kapsami
        rows = np.nonzero(mm.any(1))[0]
        if len(rows):
            y0, y1 = int(rows.min() + 0.25 * np.ptp(rows)), int(rows.min() + 0.85 * np.ptp(rows))
    if pm is not None and y1 > y0 + 10:
        a, b = mm[y0:y1], pm[y0:y1]
        met["sil_iou"] = round(float((a & b).sum() / max((a | b).sum(), 1)), 3)

    # ---- bas IoU: ten+sac maskesi (giysi/arka plan haric), kafa tepesinden model cenesine kadar
    if head_mask is not None and chin_v is not None:
        hm = cv2.resize(head_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(hm.astype(np.uint8))
        if n > 2:
            hm = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        yc = int(np.clip(cs.project(verts[chin_v])[0][:, 1].max(), 0, h - 1))
        a, b = mm[:yc], hm[:yc]
        if a.any():
            met["head_iou"] = round(float((a & b).sum() / max((a | b).sum(), 1)), 3)

    # ---- profil burun konturu
    if pm is not None and abs(yaw) >= 60:
        r0 = ly(MP_NASION, pl[okl, 1].min())
        r1 = ly(MP_SUBNASALE, pl[okl, 1].max())
        sgn = 1 if yaw > 0 else -1
        devs = []
        for r in range(min(r0, r1), max(r0, r1) + 1):
            xs_m, xs_p = np.nonzero(mm[r])[0], np.nonzero(pm[r])[0]
            if len(xs_m) and len(xs_p):
                em = xs_m.max() if sgn > 0 else xs_m.min()
                ep = xs_p.max() if sgn > 0 else xs_p.min()
                devs.append(abs(float(em - ep)))
        if devs:
            z_nose = float(cs.to_cam(L3[[1]] if okl[1] else np.nanmean(L3, 0)[None])[0, 2])
            met["nose_contour_mm"] = round(float(np.mean(devs)) * z_nose / cs.f * 1000.0, 2)
            met["nose_contour_rows"] = len(devs)

    # ---- SSIM (yuz bolgesi)
    fm = np.zeros(len(faces), bool)
    fm[face_tri] = True
    face_px = mm & fm[np.clip(fid, 0, None)]
    met["ssim_face"] = round(ssim_masked(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.cvtColor(rend, cv2.COLOR_BGR2GRAY),
                                         face_px), 3)

    # ---- bolge keskinligi: bant enerjisi (varyans) render / foto (ayni olcek, yalniz bolgenin gorunen pikselleri)
    if regions:
        gi = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gr = cv2.cvtColor(rend, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # bant geciren (DoG 1 / 2,5 px): render'in piksel ustu ortusme (aliasing) gurultusu keskinlik sayilmasin
        band = lambda g: cv2.GaussianBlur(g, (0, 0), 1.0) - cv2.GaussianBlur(g, (0, 0), 2.5)
        li, lr = band(gi), band(gr)
        ff = np.clip(fid, 0, None)
        for rn, rtri in regions.items():
            rm = (mm & rtri[ff]).astype(np.uint8)
            rm = cv2.erode(rm, np.ones((5, 5), np.uint8)) > 0       # siluet kenari sayilmaz
            if rm.sum() < 300:
                continue
            vi, vr = float(li[rm].var()), float(lr[rm].var())
            met[f"sharp_{rn}"] = round(vr / max(vi, 1e-6), 3)

    # ---- burun yakin plani icin kirpim (render'i tools/compare_view.py yapar: akis suresine eklenmez)
    if nose_v is not None and out_dir is not None:
        pn, _ = cam.project(verts[nose_v])
        x0, y0 = pn.min(0)
        x1, y1 = pn.max(0)
        pad = 0.35 * max(x1 - x0, y1 - y0)
        x0, y0 = int(max(0, x0 - pad)), int(max(0, y0 - pad))
        x1, y1 = int(min(W, x1 + pad)), int(min(H, y1 + pad))
        if x1 - x0 > 8 and y1 - y0 > 8:
            crop = image[y0:y1, x0:x1]
            cv2.imencode(".png", crop)[1].tofile(str(Path(out_dir) / f"{name}_nosecrop.png"))
            if person_mask is not None:
                cv2.imencode(".png", person_mask[y0:y1, x0:x1].astype(np.uint8) * 255)[1].tofile(
                    str(Path(out_dir) / f"{name}_nosecrop_mask.png"))
            met["nose_crop"] = [x0, y0, x1 - x0, y1 - y0]

    # ---- uclu gorsel
    over = img.copy()
    over[mm] = (0.5 * img[mm] + 0.5 * rend[mm]).astype(np.uint8)
    cm, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(over, cm, -1, (40, 40, 230), 2)                     # model: kirmizi
    if pm is not None:
        cp, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(over, cp, -1, (60, 200, 60), 2)                 # fotograf: yesil
    if mp_lmk is not None:
        for i in MP_NOSE:
            if not np.isnan(L3[i, 0]):
                cv2.circle(over, tuple(np.round(mp_lmk[i, :2] * s).astype(int)), 3, (60, 200, 60), -1)
                cv2.circle(over, tuple(np.round(pl[i]).astype(int)), 3, (40, 40, 230), -1)
    rend_bg = rend.copy()
    rend_bg[~mm] = 245
    k = TRI_H / h
    tiles = [cv2.resize(x, (round(w * k), TRI_H), interpolation=cv2.INTER_AREA) for x in (img, rend_bg, over)]
    tiles = [put_label(tiles[0], f"Fotoğraf: {name}"), put_label(tiles[1], "Model (aynı kamera)"),
             put_label(tiles[2], "Bindirme: yeşil=foto, kırmızı=model")]
    return met, np.hstack(tiles)


def run_validation(out_dir: Path, verts, faces, vt, ft, tex, emb, face_vertex_idx, views, cams,
                   masks: dict | None = None) -> dict:
    t0 = time.perf_counter()
    vdir = Path(out_dir) / "validation"
    vdir.mkdir(parents=True, exist_ok=True)
    L3 = model_landmarks(verts, faces, emb)
    fv = np.zeros(len(verts), bool)
    fv[face_vertex_idx] = True
    face_tri = np.nonzero(fv[faces].all(1))[0]
    chin_v = np.asarray(face_vertex_idx)
    regions, nose_v = {}, None
    if masks:
        def tri_of(keys):
            m = np.zeros(len(verts), bool)
            for k in keys:
                if k in masks:
                    m[masks[k]] = True
            return m[faces].all(1)
        regions = {"eyes": tri_of(["eye_region"]), "nose": tri_of(["nose"]), "ears": tri_of(["left_ear", "right_ear"])}
        nose_v = np.asarray(masks["nose"]) if "nose" in masks else None
    per = {}
    for v in views:
        cam = cams.get(v.name)
        if cam is None or v.image is None:
            continue
        # video kareleri yalniz istenirse (her kare ~0,5 s; akis suresi 45 s siniri). BURUN3D_VALIDATE_VIDEO=1
        if v.name.startswith("video") and not os.environ.get("BURUN3D_VALIDATE_VIDEO"):
            continue
        met, tri = validate_view(v.name, v.image, v.mask, v.landmarks, v.yaw, cam, verts, faces, vt, ft, tex,
                                 face_tri, L3, getattr(v, "valid", None), chin_v, regions,
                                 None if v.name.startswith("video") else nose_v, vdir)
        per[v.name] = met
        cv2.imencode(".jpg", tri, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(vdir / f"{v.name}.jpg"))
    summ = summarize(per)
    summ["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (vdir / "metrics.json").write_text(json.dumps({"summary": summ, "views": per, "targets": TARGETS},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    return summ


def summarize(per: dict) -> dict:
    out = {}
    for key in TARGETS:
        vals = [m[key] for m in per.values() if key in m and m[key] == m[key]]
        if vals:
            out[key] = round(float(np.mean(vals)), 3)
            out[key + "_worst"] = round(float(max(vals) if TARGETS[key][0] == "<" else min(vals)), 3)
            op, th = TARGETS[key]
            if th is not None:
                out[key + "_ok"] = bool(out[key] < th if op == "<" else out[key] > th)
    return out
