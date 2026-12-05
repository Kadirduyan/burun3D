"""Ortam dogrulama. Her satir [OK] ya da [X] yazar; sonda ozet verir.

Kullanim:  python tools/check_env.py
"""
import importlib
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results = []


def check(name, fn):
    try:
        msg = fn()
        results.append((True, name))
        print(f"[OK] {name}" + (f"  -> {msg}" if msg else ""))
    except Exception as e:
        results.append((False, name))
        print(f"[X]  {name}  -> {type(e).__name__}: {e}")


def py_version():
    v = sys.version_info
    assert (v.major, v.minor) in [(3, 10), (3, 11), (3, 12)], f"Python {v.major}.{v.minor} (3.11 onerilir)"
    return f"{v.major}.{v.minor}.{v.micro}"


def torch_cuda():
    import torch
    assert torch.cuda.is_available(), "CUDA gorunmuyor (surucu / cu128 kurulumu?)"
    cap = torch.cuda.get_device_capability(0)
    archs = torch.cuda.get_arch_list()
    assert "sm_120" in archs, f"Bu torch sm_120 icermiyor: {archs} -> cu128 ile yeniden kur"
    free, total = torch.cuda.mem_get_info()
    return (f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}, "
            f"cap {cap}, VRAM bos {free/2**30:.1f}/{total/2**30:.1f} GB")


def bf16_matmul():
    import torch
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(20):
        b = a @ a
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / 20
    assert torch.isfinite(b.float()).all()
    return f"bf16 2048x2048 matmul {dt*1000:.2f} ms"


def fp32_cpu_fallback():
    import torch
    x = torch.randn(5023, 3, requires_grad=True)
    (x ** 2).sum().backward()
    return "autograd OK"


def pkg(mod):
    def _f():
        m = importlib.import_module(mod)
        return getattr(m, "__version__", "")
    return _f


def mediapipe_landmarker():
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    path = ROOT / "assets" / "mediapipe" / "face_landmarker.task"
    assert path.exists(), f"{path} yok -> python tools/download_models.py"
    opts = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(path)),
        output_facial_transformation_matrixes=True, num_faces=1)
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((256, 256, 3), np.uint8))
        r = lm.detect(img)
    return f"model yuklendi (bos resimde yuz sayisi={len(r.face_landmarks)}, beklenen 0)"


def mediapipe_segmenter():
    path = ROOT / "assets" / "mediapipe" / "selfie_multiclass_256x256.tflite"
    assert path.exists(), f"{path} yok"
    return f"{path.stat().st_size/1e6:.1f} MB"


def vggt_code():
    sys.path.insert(0, str(ROOT / "third_party" / "vggt"))
    from vggt.models.vggt import VGGT  # noqa: F401
    import torch
    return f"import OK (torch hala {torch.__version__})"


def vggt_weights():
    p = ROOT / "assets" / "vggt" / "model.pt"
    assert p.exists(), "model.pt yok (istege bagli; cekirdek akis VGGT'siz calisir)"
    return f"{p.stat().st_size/1e9:.2f} GB"


def flame_files():
    """Akisin kullandigi bulucu ile ayni (alt klasorler dahil): FLAME2023Open/, FLAME_masks/,
    mediapipe_landmark_embedding/ ve bizim UV acilimimiz flame_uv.npz (tools/make_uv.py)."""
    sys.path.insert(0, str(ROOT))
    from backend.app.pipeline.flame import FLAME, find_flame_files, load_embedding, load_masks, load_uv_template

    ff = find_flame_files(ROOT / "assets" / "flame")
    fl = FLAME(ff["model"])
    m = load_masks(ff["masks"])
    e = load_embedding(ff["embedding"])
    uv = load_uv_template(ff["template"])
    assert fl.v_template.shape[0] == 5023 and len(fl.faces) == 9976, "beklenmeyen FLAME topolojisi"
    assert "nose" in m and "face" in m, "maskelerde nose/face yok"
    assert (uv.f == fl.faces).all() and len(uv.ft) == len(fl.faces), "UV sablonu FLAME ucgenleriyle eslesmiyor"
    return (f"model {ff['model'].name} (sekil {fl.n_shape}, ifade {fl.n_exp}), maske {len(m)}, "
            f"embedding {len(e.mp_idx)} nokta, UV {ff['template'].name}")


if __name__ == "__main__":
    print(f"Proje kok dizini: {ROOT}\n")
    check("Python surumu", py_version)
    check("PyTorch + CUDA + sm_120", torch_cuda)
    check("GPU bf16 hesap", bf16_matmul)
    check("CPU autograd", fp32_cpu_fallback)
    for m in ["numpy", "cv2", "scipy", "trimesh", "pygltflib", "fastapi", "uvicorn", "einops", "PIL"]:
        check(f"paket: {m}", pkg(m))
    check("MediaPipe Face Landmarker", mediapipe_landmarker)
    check("MediaPipe segmenter dosyasi", mediapipe_segmenter)
    check("VGGT kodu", vggt_code)
    check("VGGT agirliklari", vggt_weights)
    check("FLAME dosyalari", flame_files)

    ok = sum(r[0] for r in results)
    print(f"\nSONUC: {ok}/{len(results)} gecti.")
    if ok == len(results):
        print("Her sey hazir -> Faz 1 / Adim 2'ye gecebiliriz.")
    else:
        print("[X] olan satirlari bana yapistir.")
