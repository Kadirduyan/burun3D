# Burun3D — Pro Sicht Hackathon (Fotoğraftan 3D Burun Simülasyonu)

Bu dosya projenin tek doğruluk kaynağıdır. Her oturumda önce bunu oku. Kullanıcıyla **Türkçe** konuş.

## Yarışma özeti (ayrıntı: docs/Hackathon_3D_Burun_Yarisma_Raporu.pdf — gerektiğinde oku)
- 3 zorunlu foto (ön 0°, sağ çapraz +45°, sol çapraz −45°) → kişiye benzeyen, **fotoğraftan dokulu** 3D kafa.
  Opsiyonel: ±90° profil, 5–10 sn video (+5 bonus).
- 2D görüntü veya dokusuz mesh = A kriteri 0. Ortalama burun kabul edilmez; burun kişiye özgü olmalı.
- Puan: Benzerlik 40, Araçlar 30 (6 temel=24, 6 ek=6), Karşılaştırma 20, Sunum 10.
  Bonus: hız (<5dk +5, <3dk +10, <1dk +20, Kişi 1), video +5, Kişi 2/3 +5'er. Maks 135.
- **Kişi 1 modeli 10 dk içinde çıkmazsa takım 0 puan.** Güvenilirlik > süs.
- Kod dondurma: 6 Aralık 12:30 (`git tag v1.0`). 12:30–13:00 gizli set, saat görünür ekran kaydı (OBS).
  Teslim: hackathon.prosicht.com (6 haneli takım kodu). Sunum 13:30–16:00, ≤5 dk, 5–7 slayt.
- Yasak: ücretli/kapalı 3D API. Fotoğraflar asla dış sunucuya gitmez (KVKK). Her modelin lisansı README'de; ticari olmayanlar işaretli.

## Donanım (tek makine, Windows / PowerShell)
ASUS TUF A16 — Ryzen 9 8940HX, 16 GB RAM, **RTX 5070 Laptop 8 GB (sm_120)**.
- PyTorch **cu128**, torch>=2.7. `torch.cuda.get_arch_list()` içinde sm_120 olmalı.
- **bf16 yalnız VGGT çıkarımında.** FLAME fit, burun ince ayarı, deformasyon **fp32** (bf16 ≈ 0.4 mm hata).
- Modeller FastAPI açılışında warm-up; aşamalar arası `torch.cuda.empty_cache()`; tepe VRAM < 7 GB.
- **third_party/vggt/requirements.txt KURULMAZ** (torch'u eski sürüme düşürür). Sadece sys.path'e ekle.
- pytorch3d / nvdiffrast KULLANMA (Windows+Blackwell derleme riski). Rasterizasyon NumPy/OpenCV ile.

## Kesin mimari
1. Kontrol: MediaPipe Face Landmarker (478 nokta + transformation matrix → yaw/pitch), Laplacian bulanıklık, parlaklık → teknik olmayan Türkçe uyarı ("yine de devam et" seçeneği olsun).
2. Video: her 3. kare → keskinlik + yaw → en net 4–6 kare (±90° ve ara açılar öncelikli).
   JSON'a `"video_used": true, "video_frames_used": N`; arayüzde "Videodan N net kare seçildi".
3. Kaba fit: FLAME 2023 Open; `mediapipe_landmark_embedding.npz` ile çok açılı landmark kaybı; kamera pozları ortak optimize; şekil/ifade düzenlemesi.
4. VGGT (bf16, ≤10 kare, 518 px) → nokta bulutu → burun derinlik kaybı. **Güçlendiricidir**: kalite kontrolünden geçmezse otomatik atlanır, akış yine model üretir.
5. Burun ince ayarı: yalnız `FLAME_masks.pkl` burun maskesi köşeleri, Laplacian düzenlemeli serbest kayma; kayıplar = burun landmarkları + MediaPipe selfie_multiclass silüeti (±45°/±90°) + VGGT noktaları.
6. Hizalama: göz çizgisi yatay, orta çizgi dikey.
7. Doku: UV texel → 3D → her görüntüye izdüşüm, z-buffer görünürlük, ağırlık = cos(normal,bakış)^k, renk eşitleme + dikiş yumuşatma, boşluk = ten ortalaması. FLAME albedo/doku uzayı **kullanılmaz** (NC).
8. Çıktı: GLB (dokulu) + meta.json (burun bölge ağırlıkları, landmark, ölçek) → tarayıcı.
Hedef süre Kişi 1: 15–30 sn (sınır < 45 sn).

## Birimler — KRİTİK
FLAME metre birimindedir: **1 birim = 1000 mm, 1 mm = 0.001**. Kaydırıcı değeri modelde birebir o kadar mm/derece değiştirmeli; test: iki köşe arası mesafe önce/sonra.
Mutlak ölçek: FLAME metrik şekil uzayı + göz bebekleri arası ~63 mm kalibrasyonu (sunumda sınır olarak söylenecek).

## 12 burun aracı (Three.js, köşe tamponunda gerçek zamanlı; yumuşak falloff, yırtılmasız, simetrik — eğrilik hariç)
| Araç | Görünüm | Birim/aralık |
|---|---|---|
| Sırt kemeri | Profil | mm −4/+2 |
| Uç çıkıklığı | Profil, alt | mm ±4 |
| Uç kalkıklığı (pivot etrafında dönüş) | Profil | derece ±15 |
| Uç genişliği | Ön, alt | mm −3/+1 |
| Kanat tabanı genişliği | Ön, alt | mm −4/+2 |
| Sırt genişliği | Ön | mm ±2 |
| (ek) Kök | Profil | mm ±3 |
| (ek) Uzunluk | Profil | mm ±5 |
| (ek) Delikler arası köprü | Profil, alt | mm ±3 |
| (ek) Kanat açıklığı | Alt, ön | mm ±2 |
| (ek) Eğrilik düzeltme | Ön | % 0–100 |
| (ek) Uç üstü çukurluğu | Profil, çapraz | mm ±2 |
Araç seçilince kamera referans görünüme yumuşakça döner. Geri al + sıfırla.

## Arayüz / karşılaştırma (F1–F19 hepsi)
Etiketli 3 yükleme alanı + örnek poz çizimi, ±90° ve video alanı; ilerleme + canlı süre sayacı.
6 sabit kamera (ön, ±45°, ±90°, alt), yan yana (aynı kamera), perde (scissor), ölçüm çizgileri,
mm fark haritası, 6 görünüm pafta PNG/PDF, dışa aktarma (düzenlenmemiş GLB + changes.json), responsive.
Çoklu kişi kuyruğu: Kişi 1 → 2 → 3, GPU'da sırayla, `sessions/<kisi>/<zaman>/` altına kaydet.

## Klasör yapısı
backend/app/{main.py, pipeline/{quality,video,landmarks,flame,fit,vggt_stage,texture,align,export}.py, nose/regions.py}
frontend/ (derlemesiz ES modülleri + vendor/three 0.187, FastAPI sunar; Node yok) · assets/{flame,mediapipe,vggt} · third_party/vggt · sessions/ · tools/ · docs/

## Lisanslar (README'ye)
MediaPipe Face Landmarker & Selfie Multiclass: Apache 2.0 · FLAME 2023 Open: CC-BY-4.0 ·
FLAME masks/embedding/UV şablon: FLAME site lisansı (kontrol et) · VGGT kodu: repo lisansı ·
VGGT-1B checkpoint: **ticari değil (işaretle)** / VGGT-1B-Commercial: onaylı erişim ·
PyTorch, OpenCV, NumPy, SciPy, trimesh, FastAPI, Three.js: BSD/Apache/MIT.

## Fazlar ve durum
- [ ] Faz 1 (→ ~20:00): ortam, kalite kontrol, FLAME fit, kaba doku, GLB, basit görüntüleyici. **Kişi 1 garantisi.**
  - [x] Adım 1 ortam: `check_env` 16/18 (eksik: FLAME dosyaları — elle indirilecek; VGGT model.pt iniyor)
  - [x] Adım 2 kalite kontrol + video kare seçici + FastAPI/iş kuyruğu: `python tools\test_step2.py` 9/9
  - [x] Adım 3 akış kodu (fit, burun ince ayarı, VGGT, hizalama, doku, GLB+meta) + Adım 4 Python tarafı
        (12 aracın mm/derece tabanları): `python tools\test_step3.py` sentetik FLAME ile 27/27, ~14 sn
  - [x] VGGT indi + gerçek foto çıkarımı (4,0 GB VRAM, arka plan beyaz); EXIF odak; otomatik doğrulama
        (`validation/` üçlüler + metrics.json); `python tools\test_step3.py` 32/32
  - [x] Gerçek FLAME (alt klasörlerden bulunur) + kendi UV açılımımız (tools/make_uv.py) + gerçek kişi testi:
        Kişi 1 43,6 s, Kişi 2 41,0 s; metrikler docs/notlar.md. `python tools\run_folder.py data\dev\kisi1 --person kisi1`
  - [x] Frontend (Faz 2–3 arayüzü dahil): yükleme+otomatik açı atama, kuyruk Kişi 1-2-3, süre sayacı, 6 görünüm,
        12 araç+geri al/sıfırla, yan yana/perde, ölçüm, mm fark haritası, pafta PNG/PDF, GLB+changes.json.
        (sentetik demo kaldırıldı; arayüz gerçek oturumları açar)
  - [x] GPU doku v2 (çok bantlı, maske aşındırma, kulakta tek görüntü), saç hacmi (hair.py), profil kamera bandı,
        anatomik ölçüm noktaları (nose/profile.py; `tools\profile_all.sh`), vektörel fit: Kişi 1 20,6 s, Kişi 2 19,2 s,
        tepe VRAM 5,47 GB; `python tools\test_step3.py` 32/32. Ayrıntı docs/notlar.md
  - [x] Kulak oturtma (ears.py, saç sınırına), ön bölge TEK UV adası (yüz+alın+ön saç+şakak; dikiş kafa arkasında,
        eski UV: assets/flame/flame_uv_v1_backup.npz), 12 px ada kenarı, saç/ten segmentasyon oylaması, göz bölgesi
        yalnız ön foto, görülmeyen ten komşu renkle, boyun kesimi (GLB), saç −25/+50 mm. Kişi 1 24,9 s / Kişi 2 24,1 s,
        tepe VRAM 5,52 GB, baş IoU 0,87/0,90. Ayrıntı ve reddedilenler: docs/notlar.md
- [x] Faz 2: burun ince ayar, VGGT + video, dikişsiz doku, 12 araç, undo/reset.
- [x] Faz 3: F1–F19 denetimi (5 Aralık 22:20). 12 araç `python tools	est_tools.py <oturum>` 52/52 oturum TAMAM
      (yerel ters-üçgen güvenlik ağı regions._unflip); kuyruk Kişi 1→2→3 tek tık (her oturumda GLB+meta+changes+pafta);
      F18 sayaç iş bitince durur; F19 mobil üst bant düzeltildi. Sınırlar: baş IoU < 0,95 (profilde kafa arkası),
      çene altı hiç görünmüyor (bulanık dolgu), göz kapağı geometrisi ayarlanmadı.
- [x] Kişi 2 karşılaştırma (6 Ara 02:15): süre 60 → 32 s (profil araması kapatıldı), doku tek görüntü seçimi + ICM dikiş
      + UV optik akış hizalama, GLB 4:4:4, anizotropi 16, boyun kanatları kaldırıldı. Burun deliği kaybı yazıldı ama araç
      testini bozduğu için kapalı (BURUN3D_NOSTRIL_W). Ölçüm: `bash tools/ab.sh <etiket>`. Ayrıntı docs/notlar.md
- [ ] Faz 4 (→ 12:30): hız benchmark, GLB doğrulama, README, sunum, OBS provası, `git tag v1.0`.
  - [x] Hız (sunucu kapalı): Kişi 1 34,2 s / Kişi 2 33,1 s, tepe VRAM 6,1 GB. GLB: `python tools\check_glb.py <oturum>` TAMAM.
        README baştan yazıldı (lisans tablosu). Yüzsüz fotoğrafta Türkçe hata (NoFaceError), test_step2 9/9.
  - [x] Sunum: `python tools\make_deck.py` → sunum/Burun3D_sunum.pptx (7 slayt; sunum/ gitignore, yüz içerir).
  - [ ] OBS provası + teslim: docs/teslim_kontrol.md. `git tag v1.0` 12:30'da.

## Çalışma kuralları
- Her adım: tam çalışır kod (placeholder yok) + çalıştırma komutu + "şu çıktıyı görürsen geç" doğrulaması.
- Geliştirme setiyle sık test; her aşamanın süresini logla (tools/bench).
- Bir adım bitince bu dosyadaki fazlar listesini güncelle.
- Jüri soruları için `docs/notlar.md`'ye denenen/bırakılan yolları, süre ölçümlerini yaz.
