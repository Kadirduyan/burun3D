# Burun3D — Fotoğraftan kişiye özgü, dokulu 3D kafa ve burun simülasyonu

Pro Sicht Hackathon (5–6 Aralık 2026). 3 fotoğraf (ön 0°, sağ çapraz +45°, sol çapraz −45°) → kişiye benzeyen,
fotoğraftan dokulu 3D kafa (GLB) → 12 burun aracı (mm/derece), karşılaştırma ve dışa aktarma.
İsteğe bağlı: ±90° profiller ve 5–10 sn video (en net 4–6 kare seçilir).

**Gizlilik (KVKK):** her şey bu makinede çalışır. Sunucu yalnız `127.0.0.1`'e bağlanır; fotoğraflar hiçbir dış
servise gönderilmez. Ücretli/kapalı 3D API kullanılmaz.

## Donanım ve süre

ASUS TUF A16 · Ryzen 9 8940HX · 16 GB RAM · RTX 5070 Laptop 8 GB (sm_120) · Windows 11 · PyTorch cu128.

| | Kişi 1 | Kişi 2 |
|---|---|---|
| Yükleme → düzenlenebilir model (5 foto + video) | 34,2 s | 33,1 s |
| Tepe VRAM (aşama başına, PyTorch ayrılmış) | 6,11 GB | 6,10 GB |

Açılışta modeller bir kez yüklenip ısıtılır (~24 s, süreye dahil değil). Aşama süreleri: `tools/bench/timings.csv`.
Ölçümü yeniden almak için diğer GPU uygulamalarını kapatıp laptopu şarja takın.

## Kurulum

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_env.ps1                                  # Python 3.11 venv, torch cu128, requirements.txt
.venv\Scripts\python.exe tools\download_models.py   # MediaPipe + VGGT-1B (VGGT'siz: --no-vggt)
.venv\Scripts\python.exe tools\check_env.py         # her satır [OK] olmalı
```

FLAME 2023 Open dosyaları (`flame2023_Open.pkl`, `FLAME_masks.pkl`, `mediapipe_landmark_embedding.npz`) FLAME
sitesinden kayıtla elle indirilip `assets/flame/` altına konur (yeniden dağıtılamaz, depoda yok).
`third_party/vggt` yalnız `sys.path`'e eklenir; onun `requirements.txt`'si **kurulmaz** (torch'u eski sürüme düşürür).

## Çalıştırma

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Tarayıcı: http://127.0.0.1:8000 — Kişi 1 / 2 / 3 sekmeleri, fotoğrafları tek alana bırakın (açılar otomatik atanır).
Oturumlar `sessions/<kişi>/<zaman>/` altına kaydedilir: `model.glb`, `meta.json`, `changes.json`, `pafta.png/pdf`,
`validation/` (her girdi açısından fotoğraf | render | bindirme + `metrics.json`).

Komut satırından: `.venv\Scripts\python.exe tools\run_folder.py <foto_klasörü> --person kisi1`

## Testler ve doğrulama

| Komut | Ne sınar | Beklenen |
|---|---|---|
| `python tools\test_step2.py` | kalite kontrol, video kare seçici, FastAPI | 9/9 |
| `python tools\test_step3.py` | sentetik FLAME ile uçtan uca akış, GLB | 32/32 |
| `python tools\test_tools.py <oturum>` | 12 aracın mm/derece doğruluğu, ters üçgen, simetri | ARACLAR: TAMAM |
| `python tools\check_glb.py <oturum>` | glTF 2.0 yapısı, doku, UV, ölçek, trimesh | SONUC: TAMAM |
| `bash tools/ab.sh <etiket>` | Kişi 1+2: süre, metrikler, 6 görünüm + burun 4x görselleri | `logs/ab/<etiket>/` |

## Mimari (özet)

1. Kalite kontrol: MediaPipe Face Landmarker (478 nokta, yaw/pitch), bulanıklık, ışık → Türkçe uyarı ("yine de devam et").
2. Video: her 3. kare → keskinlik + açı → en net 4–6 kare (`video_used`, `video_frames_used`).
3. FLAME 2023 Open kaba fit: çok açılı landmark kaybı, kameralar ortak optimize (fp32).
4. VGGT (bf16, yalnız çıkarım): nokta bulutu → burun derinliği; kalite kapısından geçmezse otomatik atlanır.
5. Burun ince ayarı: yalnız burun maskesi köşeleri, Laplacian düzenlemeli; landmark + profil silueti + VGGT.
6. Kulak oturtma, saç hacmi (siluete), hizalama (göz çizgisi yatay), mutlak ölçek (göz bebekleri arası ~63 mm).
7. Doku: kendi UV açılımımız; texel başına **tek görüntü** seçimi (açı × çözünürlük), dikiş MRF/ICM ile renk farkının
   en az olduğu yere, UV'de optik akışla hizalama, multiband ile alçak frekans eşitleme; GLB 2048² JPEG 4:4:4.
8. Çıktı: GLB + meta.json (araç bölge ağırlıkları, landmark, ölçek) → Three.js (derlemesiz ES modülleri).

Ayrıntılı ölçümler, denenip bırakılan yollar ve sınırlar: `docs/notlar.md`.

## Bilinen sınırlar

- Baş IoU < 0,95 (profilde kafa arkası); çene altı hiçbir fotoğrafta görünmüyor (dolgu).
- Burun deliği geometrisi FLAME'den: 45°'de kanatta koyu leke kalabiliyor. Burun deliği kaybı yazıldı
  (`BURUN3D_NOSTRIL_W=2000`) ama Kişi 2'de araç testini bozduğu için varsayılan kapalı.
- Mutlak ölçek göz bebekleri arası ~63 mm varsayımına dayanır (±%8).
- Tıbbi/klinik araç değildir.

## Modeller, veriler ve lisanslar

| Bileşen | Kaynak | Lisans | Ticari kullanım |
|---|---|---|---|
| MediaPipe Face Landmarker, Selfie Multiclass | Google | Apache 2.0 | Evet |
| FLAME 2023 Open (şekil/ifade modeli) | MPI-IS, flame.is.tue.mpg.de | CC-BY-4.0 | Evet (atıf) |
| FLAME_masks.pkl, mediapipe_landmark_embedding.npz | MPI-IS FLAME sitesi | FLAME site lisansı | **Kontrol edilecek** (yeniden dağıtılmıyor) |
| **UV açılımı (`assets/flame/flame_uv.npz`)** | **Bize ait** — `tools/make_uv.py` (yüz: kendi LSCM kodumuz, diğer bölgeler: xatlas) | Proje lisansı | Evet |
| FLAME doku uzayı / albedo | — | ticari değil | **KULLANILMIYOR** |
| VGGT kodu | facebookresearch/vggt | repo lisansı | repo lisansına bağlı |
| VGGT-1B ağırlıkları (`assets/vggt/model.pt`) | facebook/VGGT-1B | **ticari değil (non-commercial)** | **Hayır** — yalnız yarışma/araştırma |
| three.js 0.187.0 (`frontend/vendor/three`) | mrdoob/three.js | MIT | Evet |
| xatlas (python) | jpcy/xatlas | MIT | Evet |
| OpenCV (DIS optik akış dahil) | opencv.org | Apache 2.0 | Evet |
| PyTorch, NumPy, SciPy, trimesh, pygltflib, FastAPI, Pillow | — | BSD / Apache / MIT / HPND | Evet |

UV açılımı: FLAME paketinde UV koordinatlı şablon yok; FLAME'in kendi doku uzayı ticari olmayan lisanslı olduğu
için kullanılmadı. UV açılımını kendimiz ürettik: yüz + alın + ön saç + şakak tek ada (dikiş kafanın arkasında),
yüz bölgesinde ~5,1 texel/mm (2048 doku); ön fotoğraf burunda 3,6–4,7 px/mm.
