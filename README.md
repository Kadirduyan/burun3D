# Burun3D — Fotoğraftan kişiye özgü 3D burun simülasyonu

Çalıştırma (yalnız bu makineden erişilir, fotoğraflar dışarı gönderilmez — KVKK):

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Tarayıcı: http://127.0.0.1:8000

## Modeller, veriler ve lisanslar

| Bileşen | Kaynak | Lisans | Ticari kullanım |
|---|---|---|---|
| MediaPipe Face Landmarker, Selfie Multiclass | Google | Apache 2.0 | Evet |
| FLAME 2023 Open (şekil/ifade modeli) | MPI-IS, flame.is.tue.mpg.de | CC-BY-4.0 | Evet (atıf) |
| FLAME_masks.pkl, mediapipe_landmark_embedding.npz | MPI-IS FLAME sitesi | FLAME site lisansı | **Kontrol edilecek** |
| **UV açılımı (`assets/flame/flame_uv.npz`)** | **Bize ait** — `tools/make_uv.py` (yüz: kendi LSCM kodumuz, diğer bölgeler: xatlas) | Proje lisansı | Evet |
| FLAME doku uzayı / albedo | — | ticari değil | **KULLANILMIYOR** |
| VGGT kodu | facebookresearch/vggt | repo lisansı | repo lisansına bağlı |
| VGGT-1B ağırlıkları (`assets/vggt/model.pt`) | facebook/VGGT-1B | **ticari değil (non-commercial)** | **Hayır** — yalnız yarışma/araştırma |
| three.js 0.187.0 (`frontend/vendor/three`) | mrdoob/three.js | MIT | Evet |
| xatlas (python) | jpcy/xatlas | MIT | Evet |
| PyTorch, OpenCV, NumPy, SciPy, trimesh, pygltflib, FastAPI | — | BSD / Apache / MIT | Evet |

UV açılımı: FLAME paketinde UV koordinatlı şablon yok; FLAME'in kendi doku uzayı ticari olmayan lisanslı olduğu
için kullanılmadı. UV açılımını kendimiz ürettik: yüz bölgesi tek parça (dikişsiz, burun orta çizgisi kesilmez),
yüze ~2,2 kat texel yoğunluğu (4096 dokuda ~10,7 texel/mm).
