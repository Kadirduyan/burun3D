"""Bir klasordeki (adsiz) fotograflar + video -> dokulu GLB + changes.json + 6 gorunum onizleme.

Kullanim:
    python tools/run_folder.py C:\\Users\\kadir\\Desktop\\bendata --person kisi1
Cikti:
    sessions/<kisi>/<zaman>/model.glb, meta.json, changes.json, texture.jpg
    data/previews/<kisi>/{front,right45,left45,right90,left90,bottom}.png + karsilastirma.jpg
Sure: fotograflarin okunmasindan modelin yazilmasina kadar (sunucu acilisindaki model yukleme haric,
yarismada sunucu onceden acik olacak). GPU tepe bellegi de raporlanir.
"""
from __future__ import annotations

import argparse
import json
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app.config import SESSIONS  # noqa: E402
from backend.app.jobs import safe_person  # noqa: E402
from backend.app.pipeline import quality, render, seg, video  # noqa: E402

IMG = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
VID = {".mp4", ".mov", ".m4v", ".webm"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--person", default="kisi1")
    ap.add_argument("--no-vggt", action="store_true")
    args = ap.parse_args()
    folder = Path(args.folder)
    person = safe_person(args.person)

    analyzer = quality.FaceAnalyzer()
    segmenter = seg.Segmenter()

    pipeline = None
    try:
        import torch

        from backend.app.pipeline.run import HeadPipeline

        t = time.perf_counter()
        pipeline = HeadPipeline(load_vggt=not args.no_vggt)
        pipeline.warmup()
        print(f"[hazirlik] model yukleme + warm-up {time.perf_counter() - t:.1f} s (sunucu acilisinda bir kez)"
              f"  VGGT: {'acik' if pipeline.vggt else 'kapali (' + str(pipeline.vggt_error) + ')'}")
    except FileNotFoundError as e:
        print(f"[!] 3D akis calistirilamaz: {e}\n    Kalite kontrolu ve video secimi yine de yapiliyor.\n")

    # ------------------------------------------------ zamanlanan kisim (yukleme -> model)
    if pipeline is not None:
        torch.cuda.reset_peak_memory_stats()
    T0 = time.perf_counter()
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG)
    vids = sorted(p for p in folder.iterdir() if p.suffix.lower() in VID)
    imgs = [(p.name, quality.load_image_path(p)) for p in files]
    f35_by_name = {p.name: quality.read_focal35(p.read_bytes()) for p in files}
    asg = quality.auto_assign(imgs, analyzer, segmenter)
    print("Gorunum atama:")
    for r in asg["report"]:
        print(f"  {r['name']:45s} yaw {str(r['yaw']):>6s} -> {r['view'] or '?'} {r['note']}")
    photos = {v: im for v, (_, im) in asg["views"].items()}
    focal35 = {v: f35_by_name.get(n) for v, (n, _) in asg["views"].items()}
    print("EXIF odak (35 mm):", {v: f for v, f in focal35.items()} , "(None -> 26 mm varsayim + fit)")
    chk = quality.check_set(photos, analyzer)
    print(f"Kontrol: {'GECTI' if chk['ok'] else 'UYARI/HATA'}  eksik: {chk['missing'] or 'yok'}")
    for m in chk["messages"]:
        print("   -", m)

    frames, vsel = [], None
    if vids:
        vsel = video.select_frames(vids[0], analyzer)
        print(f"Video: {vsel.message}  (yaw: {[round(c.yaw) for c in vsel.frames]}, {vsel.elapsed_s:.2f} s)")
        frames = vsel.frames if vsel.video_used else []

    if pipeline is None:
        return 2
    if chk["missing"]:
        print("[!] Zorunlu fotograf eksik; model uretilmedi.")
        return 1

    from backend.app.pipeline.run import run_head

    out = SESSIONS / person / datetime.now().strftime("%Y%m%d_%H%M%S")
    timings: dict = {}
    res = run_head(pipeline, out, photos, chk["views"], frames, timings, lambda s: print("  ..", s), focal35)
    total = time.perf_counter() - T0
    import torch


    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    changes = {"person": person, "created": datetime.now().isoformat(timespec="seconds"),
               "model": "model.glb", "units": {"mm": "milimetre", "°": "derece", "%": "yüzde"},
               "video_used": bool(frames), "video_frames_used": len(frames),
               "changes": [], "values": {k: 0 for k in meta["tools"]}}
    (out / "changes.json").write_text(json.dumps(changes, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------ onizlemeler
    prev = ROOT / "data" / "previews" / person
    prev.mkdir(parents=True, exist_ok=True)
    V = np.load(out / "verts_flame.npy").astype(np.float64)
    tex = cv2.imdecode(np.fromfile(str(out / "texture.jpg"), np.uint8), cv2.IMREAD_COLOR)
    rend = render.render_all(V, pipeline.flame.faces, pipeline.uvt.vt, pipeline.uvt.ft, tex, 768)
    tiles_top, tiles_bot = [], []
    for v, img in rend.items():
        cv2.imencode(".png", img)[1].tofile(str(prev / f"{v}.png"))
        tiles_bot.append(render.put_label(img, "Model: " + render.VIEW_LABEL[v]))
        ph = photos.get(v)
        if ph is not None:
            h, w = ph.shape[:2]
            s = min(h, w)
            ph = ph[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]
            tiles_top.append(render.put_label(cv2.resize(ph, (768, 768)), "Foto: " + render.VIEW_LABEL[v]))
        else:
            tiles_top.append(render.put_label(np.full((768, 768, 3), 255, np.uint8), "Foto yok: " + render.VIEW_LABEL[v]))
    sheet = render.contact_sheet(tiles_top + tiles_bot, 6)
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(prev / "karsilastirma.jpg"))

    print("\nAsama sureleri: " + ", ".join(f"{k} {v:.2f}s" for k, v in timings.items()))
    print(f"TOPLAM (yukleme -> model): {total:.1f} s   hedef < 60 s: {'EVET' if total < 60 else 'HAYIR'}")
    peak = max(meta["info"].get("vram_peak_gb", {"-": 0.0}).values())
    print(f"GPU tepe bellek (PyTorch ayrilmis): {peak:.2f} GB   hedef < 6.5 GB: {'EVET' if peak < 6.5 else 'HAYIR'}")
    print("Asama tepe VRAM (GB): " + ", ".join(f"{k} {v}" for k, v in meta["info"].get("vram_peak_gb", {}).items()))
    vg = meta["info"].get("vggt", {})
    print(f"VGGT: kullanildi={vg.get('used')} kare={vg.get('n_frames')} rms={vg.get('rms_mm')} {vg.get('reason') or ''}")
    print(f"Landmark hatasi (px): {res['landmark_err_px']}  doku kapsama: {res['coverage']:.2f}  VGGT: {res['vggt_used']}")
    print(f"Model: {out / 'model.glb'}\nOnizleme: {prev}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
