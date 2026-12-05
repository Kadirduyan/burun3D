"""Uctan uca akis: kontrol sonucu -> FLAME fit -> (VGGT) -> burun ince ayari -> hizalama -> doku -> GLB.

Modeller (FLAME, segmenter, VGGT) bir kez yuklenir ve sicak tutulur (HeadPipeline).
Her asama job.timings'e sure yazar. Guclendiriciler (VGGT, burun ince ayari, siluet) hata verirse
atlanir ve sebebi meta.json'a yazilir: Kisi 1 modeli her durumda uretilmeli.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from ..config import FLAME_DIR, VGGT_WEIGHTS
from ..nose.regions import build_tools, measure_vertices
from . import align as align_mod
from . import export, fit, nose_fit, seg, texture
from .flame import FLAME, find_flame_files, landmarks_3d, load_embedding, load_masks, load_uv_template

log = logging.getLogger("burun3d.pipeline")
TEX_SIZE = 2048
EYE_FRONT_FALLOFF = 0.008  # m, goz bolgesi (yalniz on foto) kenar gecisi
NECK_CUT = 0.050        # m, cene altindan
PROFILE_SAT_YAW = 58.0  # MediaPipe gercek profilde ~61-64'te doyar; altinda olculen aci/noktalar kullanilir
TEX_SIZE_HI = 4096      # buyuk (orijinal) fotograflarda: 2048 doku burunda ~3,5 texel/mm, 12 MP foto ~9 px/mm


class HeadPipeline:
    def uv_for(self, max_photo_side: int):
        """Doku boyutu girdi cozunurlugune gore: kucuk (WhatsApp ~1600 px) fotoda 4096 ayrinti eklemez."""
        # 4096 yalniz elle (BURUN3D_TEX4096=1): 11 goruntuyle 8 GB kartta sunucu acikken bellek yetmedi (10,3 GB),
        # kucuk fotoda ek ayrinti da yok. Kisi 1 guvencesi icin otomatik gecis kapali.
        if not os.environ.get("BURUN3D_TEX4096"):
            return self.uv
        if self._uv_hi is None:
            self._uv_hi = texture.uv_cache(self.uvt.vt, self.uvt.ft, TEX_SIZE_HI,
                                           FLAME_DIR / "cache" / f"uv_raster_{TEX_SIZE_HI}.npz")
        return self._uv_hi

    def __init__(self, device: Optional[str] = None, load_vggt: bool = True):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        files = find_flame_files(FLAME_DIR)
        t = time.perf_counter()
        self.flame = FLAME(files["model"], n_shape=100, n_exp=50, device=self.device)
        self.masks = load_masks(files["masks"])
        self.emb = load_embedding(files["embedding"])
        self.uvt = load_uv_template(files["template"])
        if len(self.uvt.f) != len(self.flame.faces) or not np.array_equal(self.uvt.f, self.flame.faces):
            # sablonun yuz sirasi farkliysa: FLAME yuzleri, sablondan ft eslenir
            self.uvt = _match_template_faces(self.uvt, self.flame.faces)
        self.uv = texture.uv_cache(self.uvt.vt, self.uvt.ft, TEX_SIZE, FLAME_DIR / "cache" / f"uv_raster_{TEX_SIZE}.npz")
        self._uv_hi = None
        self.segmenter = seg.Segmenter()
        self.load_s = time.perf_counter() - t
        self.vggt = None
        self.vggt_error = None
        if load_vggt:
            self.try_load_vggt()

    def try_load_vggt(self):
        if self.vggt is not None or not VGGT_WEIGHTS.exists():
            self.vggt_error = None if VGGT_WEIGHTS.exists() else "ağırlık dosyası yok"
            return
        try:
            from .vggt_stage import VGGTRunner

            self.vggt = VGGTRunner("cuda")
            self.vggt.warmup()
            self.vggt_error = None
        except Exception as e:  # noqa: BLE001
            self.vggt, self.vggt_error = None, f"{type(e).__name__}: {e}"
            log.warning("VGGT yuklenemedi: %s", e)
            if self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

    def warmup(self):
        """Kucuk bir sahte fit ile CUDA cekirdeklerini isit."""
        h = 1000
        v = fit.ViewObs("front", None, h, h, 0.0)
        L = landmarks_3d(self.flame(), self.flame.faces_t, self.torch.tensor(self.emb.face_idx, device=self.device),
                         self.torch.tensor(self.emb.bary, device=self.device)).detach().cpu().numpy()
        lm = np.zeros((478, 3))
        lm[self.emb.mp_idx, 0] = L[:, 0] * 2500 + h / 2
        lm[self.emb.mp_idx, 1] = -L[:, 1] * 2500 + h / 2
        v.landmarks = lm
        fit.fit_flame(self.flame, self.emb, [v], iters_cam=5, iters_all=5)


def _match_template_faces(uvt, faces):
    key = {tuple(sorted(f)): i for i, f in enumerate(uvt.f.tolist())}
    order = [key[tuple(sorted(f))] for f in faces.tolist()]
    ft = []
    for fi, f in zip(order, faces.tolist()):
        tf, tft = uvt.f[fi].tolist(), uvt.ft[fi].tolist()
        ft.append([tft[tf.index(v)] for v in f])
    return type(uvt)(uvt.vt, np.array(ft, np.int64), np.array(faces, np.int64))


def run_head(p: HeadPipeline, out_dir: Path, photos: dict, checks: dict, video_frames: list,
             timings: dict, progress: Callable[[str], None] = lambda s: None,
             focal35: Optional[dict] = None) -> dict:
    """photos: gorunum -> BGR; checks: gorunum -> PhotoCheck; video_frames: video.Candidate listesi."""
    torch = p.torch
    info: dict = {"stages": {}}

    vram: dict = {}
    info["vram_peak_gb"] = vram

    def stage(key, name):
        progress(name)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        return time.perf_counter()

    def done(key, t):
        timings[key] = time.perf_counter() - t
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            vram[key] = round(torch.cuda.max_memory_reserved() / 2**30, 2)   # asama tepe (PyTorch ayrilmis)
            torch.cuda.empty_cache()

    # ---------------- gorunumler + segmentasyon
    t = stage("views", "Yüz noktaları ve siluetler hazırlanıyor")
    views: list[fit.ViewObs] = []
    for name, img in photos.items():
        c = checks.get(name)
        lm = c.face.landmarks if (c is not None and c.face is not None) else None
        yaw = c.yaw if (c is not None and c.yaw is not None) else fit_default_yaw(name)
        pitch = c.pitch if (c is not None and c.pitch is not None) else 0.0
        if name in ("right90", "left90") and (lm is None or c.yaw is None or abs(c.yaw) >= PROFILE_SAT_YAW):
            # MediaPipe gercek profilde yaw'i ~61-64'te doyurur ve noktalari yanlis yerlestirir (Kisi 2: siluet
            # IoU 0.62). Profilde noktalar KULLANILMAZ: kamera siluetten, aci nominal +-90'dan baslar.
            # Olculen aci doymadiysa (Kisi 3 'sag profil' ~54 derece) foto gercek profil degil: noktalarla devam.
            lm, yaw, pitch = None, fit_default_yaw(name), 0.0
        cat = p.segmenter.categories(img)
        views.append(fit.ViewObs(name, lm, img.shape[1], img.shape[0], yaw, pitch, 1.0, img,
                                 seg.person_mask(cat), seg.skin_hair_mask(cat),
                                 (focal35 or {}).get(name), cat.astype(np.uint8)))
    for k, fr in enumerate(video_frames):
        cat = p.segmenter.categories(fr.image)
        # Video kareleri noktalariyla kalir: ~65 olculen kareler gercekte ~70-75 (tam profil degil); siluet yoluna
        # (aci 85 varsayimi) almak konturu kotulestirdi (Kisi 2: 1.7 -> 5.9 mm). Bkz. docs/notlar.md.
        lm, yaw, pitch = fr.landmarks, fr.yaw, fr.pitch
        v = fit.ViewObs(f"video{k}", lm, fr.image.shape[1], fr.image.shape[0], yaw, pitch, 0.5,
                        fr.image, seg.person_mask(cat), seg.skin_hair_mask(cat), cat=cat.astype(np.uint8))
        views.append(v)
    done("views", t)

    # ---------------- kaba fit
    t = stage("fit", "3D kafa şablonu oturtuluyor")
    fr = fit.fit_flame(p.flame, p.emb, views)
    cams = dict(fr.cameras)
    ref = cams.get("front") or next(iter(cams.values()))
    prof_info = {}
    for v in views:
        if v.name not in cams:
            cams[v.name] = fit.camera_for_profile(fr.verts, v, ref)
            # aci/egim/olcek/kayma aramasi: VARSAYILAN KAPALI (Kisi 2: +32 s, SSIM 0,77->0,61, kontur 1,06->1,34 mm,
            # VGGT kapidan dustu). BURUN3D_PROFSEARCH=1 ile acilir.
            if v.mask is not None and v.cat is not None and os.environ.get("BURUN3D_PROFSEARCH"):
                try:
                    from .profile_cam import search_profile_camera

                    cams[v.name], prof_info[v.name] = search_profile_camera(
                        fr.verts, p.flame.faces, p.masks, cams[v.name], v.mask, (v.cat == seg.FACE_SKIN))
                except Exception as e:  # noqa: BLE001
                    prof_info[v.name] = {"error": f"{type(e).__name__}: {e}"}
    info["profile_cam"] = prof_info
    verts = fr.verts
    info["fit"] = {"landmark_err_px": {k: round(x, 2) for k, x in fr.lmk_err_px.items()},
                   "elapsed_s": round(fr.elapsed_s, 3), "iters": fr.iters,
                   "focal35_mm": {k: round(fit.f35_from_norm(c.f / c.S, c.width, c.height), 1) for k, c in fr.cameras.items()},
                   "focal_source": {v.name: ("exif" if v.focal35 else "26mm varsayim+fit") for v in views}}
    done("fit", t)

    # ---------------- VGGT (guclendirici)
    t = stage("vggt", "Derinlik bilgisi çıkarılıyor (VGGT)")
    vg_points = None
    if p.vggt is None:
        info["vggt"] = {"used": False, "reason": p.vggt_error or "yüklü değil"}
    else:
        try:
            from .vggt_stage import VGGTInput, run_vggt

            # Arka plan beyaz: kafa donerken arka plan sabit -> katı sahne degil; maskeleme VGGT guvenini
            # on planda medyan 1,0 -> 1,4-1,9'a cikariyor (tools/test_vggt.py, Kisi 1)
            inputs = [VGGTInput(v.name, _white_bg(v.image, v.mask),
                                v.landmarks[:, :2] if v.landmarks is not None else None,
                                _mask_bbox(v.mask)) for v in views]
            L = landmarks_3d(torch.tensor(verts, device=p.device), p.flame.faces_t,
                             torch.tensor(p.emb.face_idx, device=p.device),
                             torch.tensor(p.emb.bary, device=p.device)).cpu().numpy()
            vr = run_vggt(p.vggt, inputs, L, p.emb.mp_idx, verts[p.masks["nose"]])
            info["vggt"] = vr.to_dict()
            vg_points = vr.points if vr.used else None
        except Exception as e:  # noqa: BLE001  (OOM dahil: VGGT atlanir, model yine uretilir)
            info["vggt"] = {"used": False, "reason": f"{type(e).__name__}: {e}"}
            vg_points = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    done("vggt", t)

    # ---------------- burun ince ayari
    t = stage("nose", "Burun kişiye göre ince ayarlanıyor")
    try:
        nr = nose_fit.refine_nose(verts, p.flame.faces, p.masks, p.emb, views, cams, vg_points, device="cpu")
        verts, cams = nr.verts, nr.cameras
        info["nose_fit"] = {"max_shift_mm": round(nr.max_shift_mm, 2), "mean_shift_mm": round(nr.mean_shift_mm, 3),
                            "losses": nr.losses, "used": nr.used, "elapsed_s": round(nr.elapsed_s, 3)}
    except Exception as e:  # noqa: BLE001
        info["nose_fit"] = {"skipped": f"{type(e).__name__}: {e}"}
        log.exception("burun ince ayari atlandi")
    done("nose", t)

    # ---------------- kulak oturtma (FLAME kulagi gercek kulaktan kayikti: "cam kulak")
    t = stage("ears", "Kulaklar fotoğraflara oturtuluyor")
    try:
        from .ears import fit_ears

        if os.environ.get("BURUN3D_NO_EARS"):
            raise RuntimeError("BURUN3D_NO_EARS")
        er = fit_ears(verts, p.masks, views, cams)
        verts = er.verts
        info["ear_fit"] = {**er.ears, "elapsed_s": round(er.elapsed_s, 3)}
    except Exception as e:  # noqa: BLE001
        info["ear_fit"] = {"skipped": f"{type(e).__name__}: {e}"}
        if not os.environ.get("BURUN3D_NO_EARS"):
            log.exception("kulak oturtma atlandi")
    done("ears", t)

    # ---------------- sac hacmi (yalniz sac derisi; yuz/burun/kulak sabit)
    t = stage("hair", "Saç hacmi siluete oturtuluyor")
    try:
        from .hair import fit_hair

        if os.environ.get("BURUN3D_NO_HAIR"):   # karsilastirma olcumleri icin
            raise RuntimeError("BURUN3D_NO_HAIR")

        hr = fit_hair(verts, p.flame.faces, p.masks, views, cams)
        verts = hr.verts
        info["hair_fit"] = {"max_mm": round(hr.max_mm, 1), "mean_mm": round(hr.mean_mm, 2), "views": hr.views,
                            "elapsed_s": round(hr.elapsed_s, 2)}
    except Exception as e:  # noqa: BLE001
        info["hair_fit"] = {"skipped": f"{type(e).__name__}: {e}"}
        log.exception("sac hacmi atlandi")
    done("hair", t)


    # ---------------- hizalama + olcek
    t = stage("align", "Model hizalanıyor")
    al = align_mod.compute_alignment(verts, p.masks)
    verts = al.apply(verts)
    cams = {k: al.apply_camera(c) for k, c in cams.items()}
    info["align"] = al.to_dict()
    done("align", t)

    # ---------------- doku
    t = stage("texture", "Ten dokusu fotoğraflardan oluşturuluyor")
    tv = []
    for v in views:
        bias = 1.3 if v.name == "front" else (1.0 if not v.name.startswith("video") else 0.6)
        hm = (v.cat == seg.HAIR).astype(np.uint8) if v.cat is not None else None
        tv.append(texture.TexView(v.name, v.image, cams[v.name], v.valid, bias, hm))
    face_mask = np.zeros(len(verts), bool)
    face_mask[p.masks.get("face", np.arange(len(verts)))] = True
    hair_mask = None
    if "scalp" in p.masks:
        hair_mask = np.zeros(len(verts), bool)
        hair_mask[p.masks["scalp"]] = True
    hard_mask = np.zeros(len(verts), bool)
    for k in ("scalp", "left_ear", "right_ear"):
        if k in p.masks:
            hard_mask[p.masks[k]] = True
    # kulak cevresi (25 mm): 45 derece fotodaki kulak, model kulagi tam ortusmeyince yanaga 'hayalet kulak' dusuruyordu
    ears = np.concatenate([p.masks[k] for k in ("left_ear", "right_ear") if k in p.masks] or [np.zeros(0, int)])
    if len(ears):
        from scipy.spatial import cKDTree
        dist, _ = cKDTree(verts[ears]).query(verts)
        hard_mask |= dist < 0.025
        hard_mask[p.masks.get("nose", [])] = False
    max_side = max((max(v.image.shape[:2]) for v in views if not v.name.startswith("video")), default=0)
    ref_only = None
    eyes = [k for k in ("eye_region", "left_eye_region", "right_eye_region") if k in p.masks]
    if eyes and not os.environ.get("BURUN3D_NO_EYE_FRONT"):
        from scipy.spatial import cKDTree
        from ..nose.regions import smoothstep
        ev = np.unique(np.concatenate([p.masks[k] for k in eyes]))
        d, _ = cKDTree(verts[ev]).query(verts)
        ref_only = 1.0 - smoothstep(d / EYE_FRONT_FALLOFF)
    # cene alti (asagi bakan, cene hizasindan 40 mm asagiya kadar): sakal tek en iyi (foto oncelikli) goruntuden;
    # yumusak harmanda goruntuler arasi kayma dalgali koyu bant birakiyordu
    if "face" in p.masks and os.environ.get("BURUN3D_CHIN_HARD"):   # kapali: SSIM hafif dustu, gorsel kazanc kucuk
        from .export import vertex_normals as _vn
        nrm = _vn(verts, p.flame.faces)
        chin_y = float(verts[p.masks["face"], 1].min())
        mouth_y = float(verts[p.masks["lips"], 1].min()) if "lips" in p.masks else chin_y + 0.03
        under = (nrm[:, 1] < -0.35) & (verts[:, 1] < mouth_y - 0.01) & (verts[:, 1] > chin_y - 0.04)
        hard_mask |= under
        hard_mask[p.masks.get("lips", [])] = False
    tex, tstats = texture.bake_texture(verts, p.flame.faces, p.uv_for(max_side), tv, "front", face_mask, hair_mask,
                                       hard_mask, ref_only)
    info["texture"] = tstats
    done("texture", t)

    # boyun: cene altindan NECK_CUT asagisi kesilir (yaka altinda fotoda hic gorunmuyor, leke/dolgu birakiyordu)
    faces_out, ft_out, verts_out = p.flame.faces, p.uvt.ft, verts
    if "face" in p.masks:
        chin_y = float(verts[p.masks["face"], 1].min())
        verts_out, keep, ninfo = _shape_neck(verts, p.flame.faces, p.masks, chin_y)
        faces_out, ft_out = p.flame.faces[keep], p.uvt.ft[keep]
        info["neck_cut"] = {"below_chin_mm": NECK_CUT * 1000, "faces_removed": int((~keep).sum()), **ninfo}

    # ---------------- kendi kendini dogrulama (her girdi acisindan render + metrikler)
    t = stage("validate", "Model fotoğraflarla karşılaştırılıyor")
    try:
        from .validate import run_validation

        info["validation"] = run_validation(out_dir, verts, p.flame.faces, p.uvt.vt, p.uvt.ft, tex, p.emb,
                                            p.masks.get("face", np.arange(len(verts))), views, cams, p.masks)
    except Exception as e:  # noqa: BLE001
        info["validation"] = {"error": f"{type(e).__name__}: {e}"}
        log.exception("dogrulama yapilamadi")
    done("validate", t)

    # ---------------- disa aktarma
    t = stage("export", "3D model kaydediliyor")
    out_dir.mkdir(parents=True, exist_ok=True)
    import cv2

    cv2.imencode(".jpg", tex, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(out_dir / "texture.jpg"))
    g = export.write_glb(out_dir / "model.glb", verts_out, faces_out, p.uvt.vt, ft_out, tex)
    from ..nose import regions as _rg
    if _rg.TEMPLATE_V is None:
        _rg.set_template(p.flame.v_template.detach().cpu().numpy() if hasattr(p.flame.v_template, "detach")
                         else np.asarray(p.flame.v_template))
    tools, lms = build_tools(verts, p.masks["nose"], p.masks.get("face", np.arange(len(verts))), p.flame.faces)
    meta = {
        "version": 1, "units": "meter", "mm_per_unit": 1000,
        "video_used": len(video_frames) > 0, "video_frames_used": len(video_frames),
        "axes": "x: kisinin solu, y: yukari, z: ileri; orijin: goz merkezleri ortasi",
        "glb_to_flame": g.pop("glb_to_flame"), "glb": g,
        "landmarks": lms, "tools": tools,
        "measure": measure_vertices(verts, {k: np.array(v) for k, v in lms.items()},
                                    p.masks.get("face", np.arange(len(verts)))),
        "nose_vertices": p.masks["nose"].tolist(),
        "cameras": {k: c.to_dict() for k, c in cams.items()},
        "scale": {"ipd_mm": round(al.ipd_after_mm, 2), "ipd_before_mm": round(al.ipd_before_mm, 2),
                  "note": "Mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla (±%8) kalibre edildi."},
        "info": info,
    }
    export.write_json(out_dir / "meta.json", meta)
    np.save(out_dir / "verts_flame.npy", verts.astype(np.float32))
    # baslangic changes.json (arayuz her disa aktarmada exports/ altina gunceli yazar)
    import datetime as _dt
    import json as _json

    (out_dir / "changes.json").write_text(_json.dumps({
        "person": out_dir.parent.name, "session": f"{out_dir.parent.name}/{out_dir.name}",
        "created": _dt.datetime.now().isoformat(timespec="seconds"), "model": "model.glb (düzenlenmemiş)",
        "video_used": len(video_frames) > 0, "video_frames_used": len(video_frames),
        "values": {k: 0 for k in tools}, "changes": []}, ensure_ascii=False, indent=2), encoding="utf-8")
    done("export", t)

    # ---------------- pafta (6 gorunum + olcumler, PNG + PDF) oturum klasorune: kuyrukta arayuz acilmadan da hazir
    t = stage("pafta", "Pafta hazırlanıyor")
    try:
        from . import pafta as pafta_mod

        k = out_dir.parent.name
        title = f"Burun3D — {k.replace('kisi', 'Kişi ')} — 6 görünüm ({out_dir.name})"
        info["pafta"] = pafta_mod.write_session_pafta(out_dir, verts_out, faces_out, p.uvt.vt, ft_out, tex,
                                                      meta["measure"], title)
    except Exception as e:  # noqa: BLE001
        info["pafta"] = {"error": f"{type(e).__name__}: {e}"}
        log.exception("pafta yazilamadi")
    done("pafta", t)
    return {"model_url": "model.glb", "meta_url": "meta.json", "texture_url": "texture.jpg",
            "coverage": tstats.get("coverage"), "vggt_used": info["vggt"].get("used", False),
            "nose_fit": info["nose_fit"], "landmark_err_px": info["fit"]["landmark_err_px"],
            "validation": info.get("validation")}


def _shape_neck(verts, faces, masks, chin_y):
    """Yalniz GLB/pafta icin boyun: FLAME boyun tabani omuza dogru acilir ("omuz kanatlari"). Cene altinda
    NECK_REF asagidaki halkanin yaricapi boyunca boyun silindire cekilir (yumusak gecis), cene altindan NECK_CUT
    asagisi kesilir ve kesimden sarkan koseler kesim duzlemine oturtulur (duz, temiz alt kenar).
    Kafa/yuz koseleri degismez (arac agirliklari ve olcumler etkilenmez)."""
    NECK_REF, NECK_BLEND = 0.020, 0.015
    V = verts.copy()
    y = V[:, 1]
    face = np.zeros(len(V), bool)
    for k in ("face", "left_ear", "right_ear", "scalp", "forehead", "eye_region", "nose", "lips"):
        if k in masks:
            face[masks[k]] = True
    neck = (~face) & (y < chin_y - 0.005)
    ring = neck & (np.abs(y - (chin_y - NECK_REF)) < 0.004)
    if ring.sum() < 8:
        keep = ~(y[faces] < chin_y - NECK_CUT).all(1)
        return V, keep, {"shaped": False}
    cx, cz = float(V[ring, 0].mean()), float(V[ring, 2].mean())
    # yon bazinda referans yaricap (on/arka/yanlar farkli): 24 aci kutusu
    ang = np.arctan2(V[:, 2] - cz, V[:, 0] - cx)
    rad = np.hypot(V[:, 0] - cx, V[:, 2] - cz)
    nb = 24
    bins = ((ang + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    rref = np.full(nb, np.median(rad[ring]))
    for b in range(nb):
        k = ring & (bins == b)
        if k.sum() >= 2:
            rref[b] = rad[k].max()
    # boyun kesiti en fazla elips (yari genislik 58 mm, yari derinlik 62 mm): FLAME tabani omuza acilir
    ex, ez = 0.058, 0.062
    re = 1.0 / np.sqrt((np.cos(np.linspace(-np.pi, np.pi, nb, endpoint=False) + np.pi / nb) / ex) ** 2 +
                       (np.sin(np.linspace(-np.pi, np.pi, nb, endpoint=False) + np.pi / nb) / ez) ** 2)
    rref = np.minimum(rref, re)
    depth = np.clip((chin_y - 0.005 - y) / NECK_BLEND, 0, 1)            # cene altindan 5 mm sonra baslar, 15 mm'de tam
    a = neck & (y < chin_y - 0.005)
    rt = np.minimum(rad, rref[bins] * 1.02)
    newr = rad + (rt - rad) * depth
    k = np.nonzero(a & (rad > 1e-6))[0]
    V[k, 0] = cx + (V[k, 0] - cx) * newr[k] / rad[k]
    V[k, 2] = cz + (V[k, 2] - cz) * newr[k] / rad[k]
    ycut = chin_y - NECK_CUT
    keep = ~(V[faces, 1] < ycut).all(1)
    used = np.zeros(len(V), bool)
    used[faces[keep].ravel()] = True
    low = used & (V[:, 1] < ycut)
    V[low, 1] = ycut
    return V, keep, {"shaped": True, "pulled_in_max_mm": round(float((rad - newr)[a].max()) * 1000, 1),
                     "snapped_verts": int(low.sum())}


def fit_default_yaw(name: str) -> float:
    from .quality import VIEW_YAW

    return VIEW_YAW.get(name, 0.0)


def _white_bg(img, mask):
    if mask is None or not mask.any():
        return img
    out = img.copy()
    out[mask == 0] = 255
    return out


def _mask_bbox(m):
    if m is None or not m.any():
        return None
    ys, xs = np.nonzero(m)
    return (xs.min(), ys.min(), xs.max(), ys.max())
