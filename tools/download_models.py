"""MediaPipe ve VGGT model dosyalarini indirir. Tekrar calistirmak guvenlidir (var olani atlar).

Kullanim:
    python tools/download_models.py            # hepsi
    python tools/download_models.py --no-vggt  # VGGT'siz (hizli)
"""
import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MP_DIR = ROOT / "assets" / "mediapipe"
VGGT_DIR = ROOT / "assets" / "vggt"

MEDIAPIPE_FILES = {
    # 478 noktali yuz + yuz donusum matrisi (Apache 2.0)
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
    # sac / yuz derisi / vucut / arka plan segmentasyonu -> kafa ve burun silueti (Apache 2.0)
    "selfie_multiclass_256x256.tflite":
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}


def fetch(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  [var] {dst.name}")
        return
    print(f"  [indiriliyor] {dst.name}")
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    print(f"  [tamam] {dst.name}  ({dst.stat().st_size/1e6:.1f} MB)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-vggt", action="store_true")
    ap.add_argument("--vggt-repo", default="facebook/VGGT-1B",
                    help="Ticari checkpoint onayi gelirse: facebook/VGGT-1B-Commercial")
    args = ap.parse_args()

    MP_DIR.mkdir(parents=True, exist_ok=True)
    print("MediaPipe modelleri:")
    for name, url in MEDIAPIPE_FILES.items():
        fetch(url, MP_DIR / name)

    if not args.no_vggt:
        print(f"VGGT agirliklari ({args.vggt_repo}):")
        from huggingface_hub import hf_hub_download
        try:
            p = hf_hub_download(repo_id=args.vggt_repo, filename="model.pt",
                                local_dir=str(VGGT_DIR))
            print(f"  [tamam] {p}")
        except Exception as e:  # gated repo / ag hatasi
            print(f"  [HATA] VGGT indirilemedi: {e}")
            print("  Sistem VGGT'siz de calisir (cekirdek akis MediaPipe+FLAME).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
