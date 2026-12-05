"""Faz 1 / Adim 3-4 dogrulamasi (SENTETIK): sahte FLAME + bilinen kameralarla render edilmis goruntuler.

Gercek FLAME dosyalari olmadan tum akisi sinar: fit -> burun ince ayari (profil siluet) -> hizalama ->
doku -> GLB/meta -> 12 aracin mm/derece kalibrasyonu.
Kullanim: python tools/test_step3.py            (gecerse: "SONUC: N/N gecti")
"""
from __future__ import annotations

import math
import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = Path(tempfile.mkdtemp(prefix="burun3d_test_"))
os.environ["BURUN3D_FLAME_DIR"] = str(TMP / "flame")

from tools.fake_flame import make  # noqa: E402

results: list[bool] = []


def check(name, cond, msg=""):
    results.append(bool(cond))
    print(f"[{'OK' if cond else 'X '}] {name}" + (f"  -> {msg}" if msg else ""))


def main() -> int:
    import torch

    from backend.app.nose.regions import apply_tools
    from backend.app.pipeline import align, camera, quality, raster, run
    from backend.app.pipeline.flame import landmarks_3d

    info = make(TMP / "flame")
    print(f"Sahte FLAME: {info}  ({TMP})\n")
    t = time.perf_counter()
    hp = run.HeadPipeline(load_vggt=False)
    hp.warmup()
    print(f"Pipeline yuklendi + warm-up {time.perf_counter() - t:.2f} s (cihaz {hp.device})")

    # ---------------- gercek kafa (bilinmeyen sekil) + render
    rng = np.random.default_rng(1)
    beta = np.zeros(hp.flame.n_shape, np.float32)
    beta[:15] = rng.normal(size=15) * 0.8
    beta[0] = 1.5                      # burun daha buyuk -> "ortalama burun" degil
    with torch.no_grad():
        Vgt = hp.flame(torch.tensor(beta, device=hp.device)).cpu().numpy()
    F = hp.flame.faces
    vt, ft = hp.uvt.vt, hp.uvt.ft
    texsz = 512
    yy, xx = np.mgrid[0:texsz, 0:texsz]
    tex = np.stack([120 + 60 * np.sin(xx / 9.0), 140 + 50 * np.sin(yy / 13.0), 190 + 40 * np.cos((xx + yy) / 21.0)],
                   -1).astype(np.float32)

    W_, H_ = 1200, 1600
    yaws = {"front": 0, "right45": 45, "left45": -45, "right90": 90, "left90": -90}
    photos, checks, gt_cams = {}, {}, {}
    for name, yaw in yaws.items():
        R = camera.init_rotation(yaw)
        cam = camera.Camera(R, np.array([0.003, -0.01, 0.6]), 1500.0, W_, H_, name)
        gt_cams[name] = cam
        p2, z = cam.project(Vgt)
        fid, bary, zbuf = raster.rasterize(p2, z, F, H_, W_)
        img = np.full((H_, W_, 3), 90, np.uint8)
        m = fid >= 0
        uvp = (vt[ft[fid[m]]] * bary[m][:, :, None]).sum(1)
        tx = np.clip((uvp[:, 0] * (texsz - 1)).astype(int), 0, texsz - 1)
        ty = np.clip(((1 - uvp[:, 1]) * (texsz - 1)).astype(int), 0, texsz - 1)
        img[m] = np.clip(tex[ty, tx], 0, 255).astype(np.uint8)
        photos[name] = img
        c = quality.PhotoCheck(name, (W_, H_))
        c.yaw, c.pitch = yaw + rng.normal() * 4, rng.normal() * 2      # kalite kontrolu tahmini (gurultulu)
        if abs(yaw) < 90:  # profilde yuz noktasi yok -> siluet yolu
            L = landmarks_3d(torch.tensor(Vgt), torch.tensor(F), torch.tensor(hp.emb.face_idx),
                             torch.tensor(hp.emb.bary)).numpy()
            uv, _ = cam.project(L)
            lm = np.zeros((478, 3))
            lm[hp.emb.mp_idx, :2] = uv + rng.normal(size=uv.shape) * 1.5
            c.face = quality.FaceDet(lm.astype(np.float32), np.eye(4), {}, (0, 0, W_, H_))
            c.face_found = True
        checks[name] = c

    class FakeSeg:  # render maskesi = kisi (yuz derisi sinifi)
        def categories(self, bgr):
            return np.where((bgr != 90).any(-1), 3, 0).astype(np.uint8)

    hp.segmenter = FakeSeg()

    out = TMP / "out"
    timings: dict = {}
    t = time.perf_counter()
    res = run.run_head(hp, out, photos, checks, [], timings, lambda s: None)
    total = time.perf_counter() - t
    print("Asama sureleri: " + ", ".join(f"{k} {v:.2f}s" for k, v in timings.items()))
    check("Akis tamamlandi", (out / "model.glb").exists() and (out / "meta.json").exists(), f"{total:.1f} s")
    check("Sure < 45 s (Kisi 1 hedefi)", total < 45, f"{total:.1f} s")

    errs = res["landmark_err_px"]
    check("Landmark hatasi < 3 px (gurultu 1.5 px)", max(errs.values()) < 3, str(errs))

    import json

    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    V = np.load(out / "verts_flame.npy").astype(np.float64)
    al_gt = align.compute_alignment(Vgt, hp.masks)
    Vg = al_gt.apply(Vgt)
    nose = hp.masks["nose"]
    face = hp.masks["face"]
    e_face = np.linalg.norm(V[face] - Vg[face], axis=1).mean() * 1000
    e_nose = np.linalg.norm(V[nose] - Vg[nose], axis=1).mean() * 1000
    with torch.no_grad():
        Vmean = align.compute_alignment(hp.flame().cpu().numpy(), hp.masks).apply(hp.flame().cpu().numpy())
    e_mean = np.linalg.norm(Vmean[nose] - Vg[nose], axis=1).mean() * 1000
    check("Yuz geometrisi hatasi < 2 mm", e_face < 2.0, f"{e_face:.2f} mm")
    check("Burun kisiye ozgu (hata << ortalama burun)", e_nose < 0.5 * e_mean,
          f"burun {e_nose:.2f} mm, ortalama burun olsaydi {e_mean:.2f} mm")
    nf = meta["info"]["nose_fit"]
    check("Burun ince ayari calisti (profil siluet kullanildi)",
          "used" in nf and len(nf["used"]["silhouette_views"]) == 2, str(nf.get("used", nf)))
    check("Doku kapsamasi > %50", res["coverage"] > 0.5, f"{res['coverage']:.2f}")
    vm = json.loads((out / "validation" / "metrics.json").read_text(encoding="utf-8"))
    print("Dogrulama:", json.dumps(vm["summary"], ensure_ascii=False))
    for k, m in vm["views"].items():
        print(f"   {k:8s} {m}")
    check("Dogrulama uclusu her girdi icin (5 gorunum)", len(list((out / "validation").glob("*.jpg"))) == 5)
    check("Dogrulama: siluet IoU makul > 0.85 (hedef 0.95 raporlanir)", vm["summary"].get("sil_iou", 0) > 0.85, str(vm["summary"].get("sil_iou")))
    check("Dogrulama: profil burun konturu makul < 5 mm (hedef 1.5 raporlanir)", vm["summary"].get("nose_contour_mm", 99) < 5,
          str(vm["summary"].get("nose_contour_mm")))
    f_true = run.fit.f35_from_norm(1500.0 / 1600, 1200, 1600)
    f_est = meta["info"]["fit"]["focal35_mm"]
    # EXIF yok (WhatsApp): 26 mm varsayimi, gercek 32.5 mm -> %20+ odak hatasina ragmen burun dogru kalmali
    check("Odak bilinmiyorken (26 mm varsayim, gercek 32.5) burun hatasi < 1.5 mm", e_nose < 1.5,
          f"odak kullanilan {f_est}, burun {e_nose:.2f} mm")
    check("EXIF odak donusumu (35 mm <-> normalize) tutarli",
          abs(run.fit.f_norm_from_35(f_true, 1200, 1600) - 1500.0 / 1600) < 1e-6, f"{f_true:.2f} mm")

    # renk dogrulugu: ondan bakista yuz orta noktasindaki renk ~ gercek doku
    import cv2

    texo = cv2.imdecode(np.fromfile(str(out / "texture.jpg"), np.uint8), cv2.IMREAD_COLOR).astype(np.float32)
    fid = hp.uv.face_id
    fset = np.isin(fid, np.nonzero(np.isin(F, face).all(1))[0])
    tex_big = cv2.resize(tex, (texo.shape[1], texo.shape[0]))
    err_col = np.abs(texo[fset] - tex_big[fset]).mean()
    check("Doku rengi fotograftan (yuz bolgesi ort. hata < 20)", err_col < 20, f"{err_col:.1f} / 255")

    # GLB dogrulama
    import pygltflib

    g = pygltflib.GLTF2().load(str(out / "model.glb"))
    check("GLB gecerli + dokulu", len(g.images) == 1 and len(g.meshes) == 1 and g.materials[0].pbrMetallicRoughness.baseColorTexture is not None,
          f"{meta['glb']['glb_vertices']} kose, {meta['glb']['bytes'] / 1e6:.1f} MB")
    check("Olcek: IPD 63 mm kalibrasyonu", abs(meta["scale"]["ipd_mm"] - 63) < 5.5, str(meta["scale"]))

    # ---------------- 12 arac kalibrasyonu
    tools, lm = meta["tools"], {k: np.array(v) for k, v in meta["landmarks"].items()}

    def ref_change(tid, val):
        """Arac referans kose(ler)inde olculen degisim (mm ya da derece)."""
        t = tools[tid]
        V2 = apply_tools(V, tools, {tid: val})
        r = t["ref"]
        if len(r) == 2:   # genislik: x mesafesi
            return ((V2[r[0], 0] - V2[r[1], 0]) - (V[r[0], 0] - V[r[1], 0])) * 1000
        d = (V2[r[0]] - V[r[0]])
        if t["type"] == "rotate":
            piv = np.array(t["pivot"])
            a, b = V[r[0]] - piv, V2[r[0]] - piv
            return math.degrees(math.atan2(b[1], b[2]) - math.atan2(a[1], a[2]))
        return float(np.linalg.norm(d) * 1000 * np.sign(val))

    for tid, val in (("hump", -3), ("tip_projection", 3), ("tip_rotation", 10), ("tip_width", -2),
                     ("alar_base", -3), ("dorsum_width", 2), ("radix", 2), ("length", 4), ("columella", 2),
                     ("alar_flare", 1.5), ("supratip", 1.5)):
        d = ref_change(tid, val)
        check(f"Arac {tools[tid]['name']}: {val:+} {tools[tid]['unit']}", abs(d - val) < 0.02 * abs(val) + 0.02,
              f"olculen {d:+.2f}")
    # kemer yonu: + deger sirti one (z+) iter
    V2 = apply_tools(V, tools, {"hump": 2})
    check("Kemer +2 -> sirt one cikar", (V2 - V)[:, 2].max() > 0.0019)
    # egrilik: %100 burun asimetrisini azaltir
    act = np.array(tools["deviation"]["idx"])
    from backend.app.nose import regions as rg

    def asym(X):   # sablon ayna esleri; sablonun kendi asimetrisi cikarilir (aracin tanimiyla ayni)
        if rg.TEMPLATE_V is not None and len(rg.TEMPLATE_V) == len(X):
            mm = rg.template_mirror(act)
            T = rg.TEMPLATE_V
            return np.linalg.norm((X[act] * [-1, 1, 1] - X[mm]) - (T[act] * [-1, 1, 1] - T[mm]), axis=1).mean() * 1000
        mm = rg.mirror_map(V, act)
        return np.linalg.norm(X[act] - X[mm] * [-1, 1, 1], axis=1).mean() * 1000

    V2 = apply_tools(V, tools, {"deviation": 100})
    a0, a1 = asym(V), asym(V2)
    check("Egrilik duzeltme %100 asimetriyi azaltir", a1 < 0.6 * a0, f"{a0:.2f} -> {a1:.2f} mm")
    # yirtilma yok: burundan 15 mm uzak koseler hareket etmez; kenar boyunca ani sicrama yok
    from scipy.spatial import cKDTree

    allv = {k: tools[k]["max"] for k in tools}
    V2 = apply_tools(V, tools, allv)
    region = np.concatenate([V[nose], np.array(meta["landmarks"]["nasion"])[None]])
    far = cKDTree(region).query(V)[0] > 0.015
    check("Burun/kok bolgesinden uzak koseler sabit (yirtilma yok)", np.abs(V2[far] - V[far]).max() < 1e-9,
          f"{far.sum()} kose kontrol edildi")
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    l0 = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    l1 = np.linalg.norm(V2[e[:, 0]] - V2[e[:, 1]], axis=1)
    stretch = (l1 / np.maximum(l0, 1e-9)).max()
    check("Tum araclar maksimumda: kenar uzamasi < 3x (basamak yok)", stretch < 3.0, f"en fazla {stretch:.2f}x")
    # simetri: simetrik araclar sag/sol esit
    for tid in ("tip_width", "alar_base"):
        r = tools[tid]["ref"]
        V2 = apply_tools(V, tools, {tid: -2})
        dl, dr = (V2 - V)[r[0], 0], (V2 - V)[r[1], 0]
        check(f"{tools[tid]['name']} simetrik", abs(abs(dl) - abs(dr)) < 0.25 * max(abs(dl), abs(dr)),
              f"sol {dl * 1000:+.2f} sag {dr * 1000:+.2f} mm")

    ok = sum(results)
    print(f"\nSONUC: {ok}/{len(results)} gecti.  (gecici klasor: {TMP})")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
