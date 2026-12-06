# Burun3D

**Fotoğraftan kişiye özgü, fotoğraftan dokulu 3D kafa ve milimetrik burun simülasyonu.**

Üç telefon fotoğrafı (ön, sağ çapraz, sol çapraz) yaklaşık **30 saniyede** tarayıcıda döndürülebilen, kişinin kendi
derisiyle dokulu bir 3D kafaya dönüşür. Üzerindeki **12 burun aracı** milimetre ve derece cinsinden çalışır:
kaydırıcıda "−2 mm" yazıyorsa model gerçekten 2 mm değişir. Her şey tek bir dizüstü bilgisayarda, internete
hiçbir fotoğraf göndermeden çalışır.

> Pro Sicht Hackathon, 5–6 Aralık 2026 · "Fotoğraftan 3D Burun Simülasyonu"

<p align="center">
  <img src="docs/img/kisi2_model.jpg" alt="Burun3D ile üretilmiş dokulu 3D kafa modeli: ön, sağ üç çeyrek ve sol profil görünümleri" width="100%">
  <br><sub>Tarayıcıdaki dokulu GLB model: ön, sağ üç çeyrek ve sol profil. Girdi: 5 telefon fotoğrafı ve kısa bir video. Doku tamamen kişinin kendi fotoğraflarından.</sub>
</p>

---

## Öne çıkanlar

| | |
|---|---|
| **Kişiye özgü geometri** | FLAME 2023 Open şekil modeli çok açılı yüz noktalarıyla oturtulur; burun ayrıca kendi noktaları, profil silueti ve VGGT derinliğiyle ince ayarlanır. Ortalama bir burun değil, o kişinin burnu. |
| **Fotoğraftan doku** | Her yüzey noktası, ona en dik ve en keskin bakan tek fotoğraftan alınır. Dikişler fotoğrafların en benzer olduğu yere yerleştirilir (MRF). Ortalama yok, hayalet kontur yok. |
| **Gerçek milimetre** | Model metrik ölçekte (göz bebekleri arası 63 mm kalibrasyonu). 12 aracın her biri otomatik testte kaydırıcı değeriyle birebir ölçülür: sapma 0,000 mm. |
| **Hızlı** | Kişi 1: 34,2 sn, Kişi 2: 33,1 sn (5 foto + video, RTX 5070 Laptop). Tepe GPU belleği 6,1 GB. |
| **Gizlilik (KVKK)** | Sunucu yalnız `127.0.0.1`'de dinler. Fotoğraf, model veya ölçüm hiçbir dış servise gitmez. Ücretli veya kapalı 3D API kullanılmaz. |

## Nasıl çalışır

```mermaid
flowchart LR
    A[Fotoğraflar<br/>+ isteğe bağlı video] --> B[Kalite kontrol<br/>açı · netlik · ışık]
    B --> C[FLAME kaba fit<br/>çok açılı, fp32]
    C --> D[VGGT derinlik<br/>bf16, kalite kapılı]
    D --> E[Burun ince ayarı<br/>nokta · siluet · derinlik]
    E --> F[Kulak, saç,<br/>hizalama, ölçek]
    F --> G[Doku<br/>tek görüntü + MRF dikiş]
    G --> H[GLB + meta.json<br/>→ Three.js]
```

1. **Kalite kontrol:** MediaPipe Face Landmarker 478 yüz noktası ve baş pozunu (yaw/pitch/roll) verir. Bulanıklık, ışık ve açı sorunları teknik olmayan Türkçe uyarılara dönüşür ("yine de devam et" seçeneğiyle). Toplu bırakılan fotoğraflar açılarına göre kendiliğinden yerleşir; alttan veya üstten çekimler ön yuvasına alınmaz.
2. **Video (isteğe bağlı):** her 3. kare netlik ve açıya göre puanlanır, en iyi 4–6 kare ara açıları doldurur.
3. **Kaba fit:** FLAME 2023 Open; kamera pozları, şekil ve ifade, landmark kaybıyla birlikte optimize edilir.
4. **Derinlik:** VGGT-1B tek geçişte nokta bulutu üretir ve burun derinliğini destekler. Hizalama hatası yüksekse otomatik atlanır; model yine çıkar.
5. **Burun ince ayarı:** yalnız burun bölgesi köşeleri, Laplacian düzenlemesiyle serbest bırakılır.
6. **Kulak, saç, hizalama:** kulaklar saç sınırına oturtulur, saç hacmi siluetten büyütülür. Göz çizgisi yatay, orta çizgi dikey hizalanır.
7. **Doku:** kendi UV açılımımızda her texel için en uygun fotoğraf seçilir. Fotoğraflar UV'de optik akışla hizalanır, renk farkı alçak frekansta eşitlenir. Sonuç 2048² JPEG 4:4:4.
8. **Çıktı:** dokulu GLB ve araç bölge ağırlıklarını taşıyan `meta.json`. Tarayıcı modeli derlemesiz Three.js ile açar.

## 12 burun aracı

Araçlar tarayıcıda köşe tamponu üzerinde gerçek zamanlı çalışır: yumuşak geçişli, yırtılmasız ve simetrik (eğrilik
düzeltme hariç). Bir araç seçildiğinde kamera o aracın referans görünümüne yumuşakça döner. Geri al ve sıfırla her an kullanılabilir.

| Temel araç | Aralık | Ek araç | Aralık |
|---|---|---|---|
| Sırt kemeri | −4 / +2 mm | Kök | ±3 mm |
| Uç çıkıklığı | ±4 mm | Uzunluk | ±5 mm |
| Uç kalkıklığı (pivot etrafında) | ±15° | Kolumella (delikler arası köprü) | ±3 mm |
| Uç genişliği | −3 / +1 mm | Kanat açıklığı | ±2 mm |
| Kanat tabanı genişliği | −4 / +2 mm | Eğrilik düzeltme | %0–100 |
| Sırt genişliği | ±2 mm | Uç üstü çukurluğu | ±2 mm |

## Karşılaştırma ve dışa aktarma

- 6 sabit kamera: ön, sağ/sol 45°, sağ/sol profil, alt
- Önce/sonra: yan yana (aynı kamera) ve sürüklenebilir perde
- Ölçüm çizgileri: burun uzunluğu, uç çıkıklığı, nazofrontal ve nazolabial açı, kanat ve uç genişliği
- Milimetre fark haritası
- 6 görünümlü pafta (PNG ve PDF)
- Düzenlenmemiş GLB ve tüm değişikliklerin listesi (`changes.json`)
- Çoklu kişi kuyruğu: Kişi 1 → 2 → 3, GPU'da sırayla, her biri `sessions/<kişi>/<zaman>/` altında

## Performans

RTX 5070 Laptop 8 GB, diğer GPU uygulamaları kapalı, laptop şarjda.

| | Kişi 1 | Kişi 2 |
|---|---|---|
| Yükleme → düzenlenebilir model | **34,2 sn** | **33,1 sn** |
| Tepe GPU belleği | 6,11 GB | 6,10 GB |
| Profil burun konturu sapması | 1,5–1,9 mm | 0,6–1,1 mm |
| Ön görünüm siluet örtüşmesi (IoU) | 0,88 | 0,92 |
| 12 araç testi | TAMAM | TAMAM |

En uzun aşamalar: doku (~10 sn), doğrulama (~4 sn), kaba fit (~4,5 sn), saç (~4 sn). Modeller sunucu açılışında
bir kez yüklenip ısıtılır (~25 sn, süreye dahil değil). Aşama süreleri: `tools/bench/timings.csv`.

Benzerlik metrikleri, modelin fit edildiği fotoğrafların kendi kameralarından ölçülür. Yani modelin girdiye uyumunu
gösterirler, görülmemiş bir açıdaki doğruluğu göstermezler.

## Kurulum

Gereksinimler: Windows 11, Python 3.11, NVIDIA GPU (sm_120 için PyTorch cu128, torch ≥ 2.7).

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup_env.ps1                                     # venv, torch cu128, requirements.txt
.venv\Scripts\python.exe tools\download_models.py   # MediaPipe + VGGT-1B (VGGT'siz: --no-vggt)
.venv\Scripts\python.exe tools\check_env.py         # her satır [OK] olmalı
```

FLAME 2023 Open dosyaları (`flame2023_Open.pkl`, `FLAME_masks.pkl`, `mediapipe_landmark_embedding.npz`)
[FLAME sitesinden](https://flame.is.tue.mpg.de) kayıtla indirilip `assets/flame/` altına konur. Yeniden
dağıtılamadıkları için depoda yoktur.

`third_party/vggt` yalnız `sys.path`'e eklenir. Onun `requirements.txt` dosyası **kurulmaz**, çünkü torch'u eski sürüme düşürür.

## Çalıştırma

```powershell
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Tarayıcıda http://127.0.0.1:8000 adresini açın. Fotoğrafları (ve isteğe bağlı videoyu) tek alana bırakın; açılar
kendiliğinden atanır.

Komut satırından: `.venv\Scripts\python.exe tools\run_folder.py <foto_klasörü> --person kisi1`

Her oturum `sessions/<kişi>/<zaman>/` altına şunları yazar: `model.glb`, `meta.json`, `changes.json`,
`pafta.png/pdf` ve `validation/` (her girdi açısı için fotoğraf, model ve bindirme ile `metrics.json`).

## Testler

| Komut | Ne sınar | Beklenen |
|---|---|---|
| `python tools\test_step2.py` | kalite kontrol, video kare seçici, FastAPI uçtan uca | 9/9 |
| `python tools\test_step3.py` | sentetik FLAME ile tüm akış ve GLB | 32/32 |
| `python tools\test_tools.py <oturum>` | 12 aracın mm/derece doğruluğu, ters üçgen, simetri | ARACLAR: TAMAM |
| `python tools\check_glb.py <oturum>` | glTF 2.0 yapısı, doku, UV, ölçek | SONUC: TAMAM |
| `bash tools/ab.sh <etiket>` | Kişi 1+2 süre, metrik ve 6 görünüm karşılaştırması | `logs/ab/<etiket>/` |

## Proje yapısı

```
backend/app/
  main.py               FastAPI: yükleme, otomatik açı atama, iş kuyruğu, oturumlar
  pipeline/             quality · video · fit · vggt_stage · nose_fit · ears · hair · texture · align · export · validate
  nose/                 12 aracın bölge ağırlıkları, anatomik ölçüm noktaları
frontend/               derlemesiz ES modülleri + Three.js 0.187 (Node gerekmez)
tools/                  çalıştırma, test, ölçüm, UV üretimi, sunum
docs/notlar.md          denenen ve bırakılan yollar, tüm ölçümler
```

## Bilinen sınırlar

- **Ölçek:** mutlak ölçek göz bebekleri arası ~63 mm varsayımına dayanır (±%8).
- **Görünmeyen bölgeler:** çene altı ve kafa arkası hiçbir fotoğrafta görünmez; bu bölgeler dolgudur. Profilde baş silueti IoU 0,78–0,92 arasında.
- **Burun deliği:** geometri FLAME'den gelir. Delik konumu kaybı yazıldı (`BURUN3D_NOSTRIL_W=2000`), ama bir kişide araç testini bozduğu için varsayılan olarak kapalı.
- **Girdi kalitesi:** düşük çözünürlüklü (<1000 px) ya da yapay zekâyla ayrı ayrı üretilmiş, tutarsız açılar modeli belirgin şekilde bozar. Kalite kontrol bunları uyarır.
- **Tıbbi değildir:** Burun3D bir simülasyon ve iletişim aracıdır, klinik ölçüm iddiası taşımaz.

## Lisanslar

| Bileşen | Kaynak | Lisans | Ticari kullanım |
|---|---|---|---|
| MediaPipe Face Landmarker, Selfie Multiclass | Google | Apache 2.0 | Evet |
| FLAME 2023 Open (şekil/ifade modeli) | MPI-IS | CC-BY-4.0 | Evet (atıf) |
| FLAME_masks.pkl, mediapipe_landmark_embedding.npz | MPI-IS FLAME sitesi | FLAME site lisansı | Kontrol edilecek (yeniden dağıtılmıyor) |
| UV açılımı (`assets/flame/flame_uv.npz`) | Bize ait, `tools/make_uv.py` (yüz: kendi LSCM kodumuz, diğer bölgeler: xatlas) | Proje lisansı | Evet |
| FLAME doku uzayı / albedo | — | ticari değil | **Kullanılmıyor** |
| VGGT kodu | facebookresearch/vggt | repo lisansı | repo lisansına bağlı |
| **VGGT-1B ağırlıkları** | facebook/VGGT-1B | **ticari değil** | **Hayır**, yalnız yarışma ve araştırma |
| three.js 0.187.0 | mrdoob/three.js | MIT | Evet |
| xatlas (python) | jpcy/xatlas | MIT | Evet |
| OpenCV (DIS optik akış dahil) | opencv.org | Apache 2.0 | Evet |
| PyTorch, NumPy, SciPy, trimesh, pygltflib, FastAPI, Pillow | — | BSD / Apache / MIT / HPND | Evet |

FLAME paketinde UV koordinatlı bir şablon yok, FLAME'in kendi doku uzayı da ticari olmayan lisanslı. Bu yüzden
UV açılımını kendimiz ürettik: yüz, alın, ön saç ve şakaklar tek ada (dikiş kafanın arkasında), yüz bölgesinde
~5,1 texel/mm.

README'deki model görseli, görünen kişinin izniyle yayımlanmıştır. Depoda başka hiçbir yüz fotoğrafı yoktur.
