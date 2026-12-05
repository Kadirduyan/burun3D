"""Burun3D FastAPI sunucusu.

Calistir (proje kokunde, .venv aktif):
    python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
Sunucu yalniz 127.0.0.1'e baglanir: fotograflar makineden cikmaz (KVKK).
"""
from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import FRONTEND_DIR, MP_FACE_LANDMARKER, SESSIONS
from .jobs import Job, JobManager
from .pipeline import quality, video

log = logging.getLogger("burun3d")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

STATE: dict = {"analyzer": None, "segmenter": None, "pipeline": None, "warmup": {}, "errors": {}, "torch": None}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp"}
VID_EXT = {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}
MAX_IMAGE_MB, MAX_VIDEO_MB = 40, 300


# ------------------------------------------------------------------ warm-up
def _warmup() -> None:
    import numpy as np

    t = time.perf_counter()
    try:
        a = quality.FaceAnalyzer(MP_FACE_LANDMARKER)
        a.detect(np.zeros((256, 256, 3), np.uint8))
        STATE["analyzer"] = a
        from .pipeline.seg import Segmenter

        STATE["segmenter"] = Segmenter()
        STATE["warmup"]["mediapipe_s"] = round(time.perf_counter() - t, 3)
    except Exception as e:  # noqa: BLE001
        STATE["errors"]["mediapipe"] = f"{type(e).__name__}: {e}"
        log.error("MediaPipe yuklenemedi: %s", e)

    t = time.perf_counter()
    try:
        import torch

        if torch.cuda.is_available():
            x = torch.randn(1024, 1024, device="cuda", dtype=torch.float32)
            (x @ x).sum().item()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                (x @ x).sum().item()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        STATE["torch"] = torch
        STATE["warmup"]["torch_s"] = round(time.perf_counter() - t, 3)
    except Exception as e:  # noqa: BLE001
        STATE["errors"]["torch"] = f"{type(e).__name__}: {e}"
        log.error("PyTorch/CUDA hazirlanamadi: %s", e)
    t = time.perf_counter()
    try:
        from .pipeline.run import HeadPipeline

        hp = HeadPipeline()
        hp.warmup()
        STATE["pipeline"] = hp
        STATE["warmup"]["pipeline_s"] = round(time.perf_counter() - t, 3)
        if hp.vggt_error:
            STATE["warmup"]["vggt"] = "atlandı: " + hp.vggt_error
    except Exception as e:  # noqa: BLE001
        STATE["errors"]["pipeline"] = f"{type(e).__name__}: {e}"
        log.error("3D akis hazirlanamadi: %s", e)
    log.info("Warm-up: %s  hatalar: %s", STATE["warmup"], STATE["errors"] or "yok")


def _empty_cache() -> None:
    torch = STATE.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ asamalar
def stage_video(job: Job) -> None:
    vpath: Optional[Path] = job.ctx.get("video_path")
    if vpath is None:
        job.result.update({"video_used": False, "video_frames_used": 0, "video_message": "Video yüklenmedi"})
        return
    sel = video.select_frames(vpath, _analyzer())
    video.save_selection(sel, job.session_dir / "video")
    d = sel.to_dict()
    (job.session_dir / "video_selection.json").write_text(json.dumps(d, ensure_ascii=False, indent=2), "utf-8")
    job.ctx["video_frames"] = sel.frames if sel.video_used else []
    job.result.update({"video_used": d["video_used"], "video_frames_used": d["video_frames_used"],
                       "video_message": d["message"]})


MODEL_STEPS = ["Yüz noktaları ve siluetler hazırlanıyor", "3D kafa şablonu oturtuluyor",
               "Derinlik bilgisi çıkarılıyor (VGGT)", "Burun kişiye göre ince ayarlanıyor", "Model hizalanıyor",
               "Ten dokusu fotoğraflardan oluşturuluyor",
               "Model fotoğraflarla karşılaştırılıyor", "3D model kaydediliyor"]


def stage_model(job: Job) -> None:
    from .pipeline.run import run_head

    hp = STATE["pipeline"]
    if hp is None:
        raise RuntimeError("3D akış hazır değil: " + STATE["errors"].get("pipeline", "?"))
    check = job.ctx["check"]

    def progress(name: str) -> None:
        job.stage = name
        job.sub_progress = (MODEL_STEPS.index(name) / len(MODEL_STEPS)) if name in MODEL_STEPS else 0.0
        job.save()

    res = run_head(hp, job.session_dir, job.ctx["images"], check["views"], job.ctx.get("video_frames", []),
                   job.timings, progress, job.ctx.get("focal35"))
    job.result.update(res)


STAGES = [
    ("video", "Video kareleri seçiliyor", stage_video),
    ("model", "3D model üretiliyor", stage_model),
]


# ------------------------------------------------------------------ uygulama
@asynccontextmanager
async def lifespan(app: FastAPI):
    SESSIONS.mkdir(parents=True, exist_ok=True)
    _warmup()
    app.state.jobs = JobManager(STAGES, on_stage_end=_empty_cache)
    yield
    if STATE["analyzer"] is not None:
        STATE["analyzer"].close()


app = FastAPI(title="Burun3D", version="0.1.0", lifespan=lifespan)
app.add_middleware(  # Vite gelistirme sunucusu
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"], allow_headers=["*"],
)


def _analyzer() -> quality.FaceAnalyzer:
    a = STATE["analyzer"]
    if a is None:
        raise HTTPException(503, "Yüz analiz modeli yüklenemedi: " + STATE["errors"].get("mediapipe", "?"))
    return a


async def _read_upload(f: Optional[UploadFile], allowed: set[str], max_mb: int, what: str) -> Optional[tuple[bytes, str]]:
    if f is None or not f.filename:
        return None
    ext = Path(f.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"{what}: desteklenmeyen dosya türü ({ext or 'uzantısız'}).")
    data = await f.read()
    if not data:
        raise HTTPException(400, f"{what}: dosya boş.")
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(400, f"{what}: dosya çok büyük (en fazla {max_mb} MB).")
    return data, ext


async def _read_photos(files: dict[str, Optional[UploadFile]]) -> tuple[dict, dict]:
    raw, images = {}, {}
    for view, f in files.items():
        r = await _read_upload(f, IMG_EXT, MAX_IMAGE_MB, quality.VIEW_LABEL_TR[view])
        if r is None:
            continue
        raw[view] = r
        try:
            images[view] = quality.load_image_bytes(r[0])
        except quality.ImageDecodeError as e:
            raise HTTPException(400, f"{quality.VIEW_LABEL_TR[view]}: {e}") from e
    return raw, images


@app.get("/api/health")
def health():
    info: dict = {"ok": STATE["analyzer"] is not None and not STATE["errors"],
                  "warmup": STATE["warmup"], "errors": STATE["errors"]}
    torch = STATE.get("torch")
    if torch is not None and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        info["gpu"] = {"name": torch.cuda.get_device_name(0), "torch": torch.__version__,
                       "vram_free_gb": round(free / 2**30, 2), "vram_total_gb": round(total / 2**30, 2)}
    return info


@app.post("/api/check")
async def check_photos(
    front: Optional[UploadFile] = File(None), right45: Optional[UploadFile] = File(None),
    left45: Optional[UploadFile] = File(None), right90: Optional[UploadFile] = File(None),
    left90: Optional[UploadFile] = File(None),
):
    """Yalniz kontrol: yukleme alanina foto birakilinca aninda uyari gostermek icin."""
    _, images = await _read_photos(dict(front=front, right45=right45, left45=left45,
                                        right90=right90, left90=left90))
    res = quality.check_set(images, _analyzer())
    return quality.check_set_to_json(res)


@app.post("/api/jobs")
async def create_job(
    person: str = Form("kisi1"), force: bool = Form(False),
    front: Optional[UploadFile] = File(None), right45: Optional[UploadFile] = File(None),
    left45: Optional[UploadFile] = File(None), right90: Optional[UploadFile] = File(None),
    left90: Optional[UploadFile] = File(None), video_file: Optional[UploadFile] = File(None, alias="video"),
):
    t0 = time.perf_counter()
    raw, images = await _read_photos(dict(front=front, right45=right45, left45=left45,
                                          right90=right90, left90=left90))
    vid = await _read_upload(video_file, VID_EXT, MAX_VIDEO_MB, "Video")
    res = quality.check_set(images, _analyzer())
    check_json = quality.check_set_to_json(res)
    if res["missing"] or (not res["ok"] and not force):
        # Arayuz uyarilari gosterir; eksik yoksa "yine de devam et" ile force=true tekrar gonderir
        return JSONResponse(status_code=422, content={"detail": "Fotoğraf kontrolü", "check": check_json})

    mgr: JobManager = app.state.jobs
    job = mgr.new_session(person)
    inp = job.session_dir / "inputs"
    for view, (data, ext) in raw.items():
        (inp / f"{view}{ext}").write_bytes(data)
    if vid is not None:
        vpath = inp / f"video{vid[1]}"
        vpath.write_bytes(vid[0])
        job.ctx["video_path"] = vpath
    (job.session_dir / "quality.json").write_text(
        json.dumps(quality.check_set_to_json(res, include_landmarks=True), ensure_ascii=False), "utf-8")
    job.ctx["images"] = images
    job.ctx["focal35"] = {v: quality.read_focal35(d) for v, (d, _) in raw.items()}
    job.ctx["check"] = res
    job.timings["upload_check"] = time.perf_counter() - t0
    job.result["forced"] = bool(force and not res["ok"])
    job.result["check_messages"] = res["messages"]
    mgr.submit(job)
    return {"job": job.to_dict(), "queue_position": mgr.queue_position(job.id), "check": check_json}


@app.post("/api/assign")
async def assign_views(files: list[UploadFile] = File(...)):
    """Adsiz fotograflari (orn. WhatsApp) gorunumlere dagitir: arayuz uygun alanlara yerlestirir."""
    imgs = []
    for i, f in enumerate(files):
        r = await _read_upload(f, IMG_EXT, MAX_IMAGE_MB, f.filename or f"dosya {i + 1}")
        if r is not None:
            try:
                imgs.append((str(i), quality.load_image_bytes(r[0])))
            except quality.ImageDecodeError:
                pass
    res = quality.auto_assign(imgs, _analyzer(), STATE["segmenter"])
    by_index = {r["name"]: r for r in res["report"]}
    chosen = {n: v for v, (n, _) in res["views"].items()}
    return [{"index": int(k), "view": chosen.get(k), "yaw": r["yaw"], "note": r["note"],
             "duplicate": r["view"] is not None and k not in chosen} for k, r in by_index.items()]


@app.get("/api/models")
def list_models():
    """Tamamlanmis oturumlar (sayfa yenilense de modeller acilabilsin)."""
    out = []
    for g in sorted(SESSIONS.glob("*/*/model.glb"), key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
        d = g.parent
        if d.parent.name in ("demo", "test"):   # sentetik gelistirme modelleri juriye asla listelenmez
            continue
        out.append({"person": d.parent.name, "session": f"{d.parent.name}/{d.name}",
                    "created": d.name, "bytes": g.stat().st_size})
    return out


@app.get("/api/sessions/{rel_path:path}")
def session_file(rel_path: str):
    base = SESSIONS.resolve()
    p = (base / rel_path).resolve()
    if base not in p.parents or not p.is_file():
        raise HTTPException(404, "Dosya bulunamadı.")
    return FileResponse(p)


EXPORT_NAMES = {"changes.json", "pafta.png", "pafta.pdf", "model_duzenlenmis.glb"}


@app.post("/api/sessions/{rel_path:path}/exports")
async def save_export(rel_path: str, name: str = Form(...), file: UploadFile = File(...)):
    """Arayuzden disa aktarilan dosyalar oturum klasorune de kaydedilir: sessions/<kisi>/<zaman>/exports/<ad>."""
    if name not in EXPORT_NAMES:
        raise HTTPException(400, "Geçersiz dosya adı.")
    base = SESSIONS.resolve()
    d = (base / rel_path).resolve()
    if base not in d.parents or not (d / "meta.json").is_file():
        raise HTTPException(404, "Oturum bulunamadı.")
    data = await file.read()
    if len(data) > 60 * 2**20:
        raise HTTPException(413, "Dosya çok büyük.")
    (d / "exports").mkdir(exist_ok=True)
    (d / "exports" / name).write_bytes(data)
    return {"ok": True, "path": f"{rel_path}/exports/{name}", "bytes": len(data)}


@app.get("/api/jobs")
def list_jobs():
    mgr: JobManager = app.state.jobs
    return [j.to_dict() for j in sorted(mgr.jobs.values(), key=lambda j: j.created)]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    mgr: JobManager = app.state.jobs
    job = mgr.get(job_id)
    if job is None:
        raise HTTPException(404, "İş bulunamadı.")
    return {**job.to_dict(), "queue_position": mgr.queue_position(job_id)}


@app.get("/api/jobs/{job_id}/files/{rel_path:path}")
def get_job_file(job_id: str, rel_path: str):
    job = app.state.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "İş bulunamadı.")
    base = job.session_dir.resolve()
    p = (base / rel_path).resolve()
    if base not in p.parents or not p.is_file():
        raise HTTPException(404, "Dosya bulunamadı.")
    return FileResponse(p)


@app.middleware("http")
async def no_cache_frontend(request, call_next):
    """Arayuz dosyalari her acilista tazelensin (kod degisince eski index.html/js karismasin)."""
    resp = await call_next(request)
    if not request.url.path.startswith("/api/") and "/vendor/" not in request.url.path:
        resp.headers["Cache-Control"] = "no-cache"
    return resp


if (FRONTEND_DIR / "index.html").exists():  # arayuz ayni adresten (derleme yok)
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
