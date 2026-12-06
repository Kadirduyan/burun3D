# Jüri notları — denenen / bırakılan yollar, süreler

## Faz 1 / Adım 1 — Ortam (5 Aralık)
- Makinede `py` başlatıcısı ve Python 3.11 yoktu → `uv python install 3.11` ile kuruldu; `setup_env.ps1` artık
  sırasıyla `py -3.11` → `uv` → PATH'teki python'u dener.
- `uv` kendi sertifika deposuyla TLS hatası verdi (`UnknownIssuer`, araya giren güvenlik yazılımı) → `--system-certs`.
- Windows uzun yol desteği kapalı: çok uzun klasör yolunda pip, `pkg_resources\tests\...` dosyasını yazamadı.
  Proje kısa yola taşındı (`Desktop\burun3d`). Projeyi derin bir klasöre koymayın.
- PowerShell 5.1'de native komut hatası betiği durdurmuyordu → her adımdan sonra `$LASTEXITCODE` kontrolü.

## Faz 1 / Adım 2 — Kalite kontrol + video + FastAPI
- Yaw işaret kuralı (rapor 6.1 çizimi): +45/+90 = burun görüntünün **sağına** bakıyor.
  Matristen yaw = atan2(fwd.x, fwd.z); 2D burun kayması ile işaret çelişirse 2D'ye güvenilir (`pose_source=2d_override`).
- Bulanıklık: yüz kırpımı 256 px yüksekliğe ölçeklenip Laplacian varyansı (ölçekten bağımsız). Eşikler 25 (hata) / 60 (uyarı)
  — geliştirme setiyle ayarlanacak.
- Profil (±90°) fotoğraflarda MediaPipe yüz bulamayabilir → hata değil uyarı; siluet aşaması yine kullanır.
- Telefon fotoğrafları: EXIF yönü uygulanıyor, HEIC destekli (pillow-heif).
- Video: her 3. kare (uzun videoda en fazla 150 kare), 640 px'te tespit, keskinlik tam çözünürlükte.
  Kova önceliği ±90 → ±67.5 → ±22.5 → ±45 → 0; her kovada en net kare; 4–6 kare.
- Sunucu yalnız 127.0.0.1 (KVKK). Kuyruk tek GPU iş parçacığı, Kişi 1 → 2 → 3 sırayla.

- VGGT indirmesi (huggingface_hub/xet) 56 MB'ta 20+ dk takıldı → durduruldu, `curl -C -` ile kaldığı yerden.

## Faz 1 / Adım 3–4 — 3D akış + burun araçları (Python)
- Rasterleştirme saf NumPy (sınır kutusu boyutuna göre kovalanmış vektörlü üçgen testi) — pytorch3d/nvdiffrast yok.
- Fit: landmark kaybı "uzun kenarı 1000 px görüntüde piksel" biriminde, 4 px üstü Huber. İlk denemede normalize birimde
  kayıp ~1e-5, şekil düzenlemesi ~1e-3 → fit 9–14 px kalıyordu; birim düzeltilince 1,9–2,4 px (gürültü 1,5 px).
- Profil fotoğrafında yüz noktası yoksa kamera siluetten: önce burun DIŞI orta çizgi (alın/dudak/çene) siluete
  oturtulur, sonra burun köşeleri; böylece burun kamerayı kendine çekmez.
- Burun ince ayarı: yalnız maske köşeleri, sınırda ağırlık → 0, kenar-Laplacian + zayıf simetri, en fazla 6 mm.
- Araç birimi tanımı (jüri sorusu 5): kaydırıcı değeri = bölgedeki EN BÜYÜK yer değiştirme (referans köşe meta.json'da
  `ref`); genişliklerde iki ayna-eş referans köşe arası x mesafesinin değişimi; uç kalkıklığında uç noktasının
  subnasale etrafındaki dönüş açısı. Test: `tools/test_step3.py` her aracı ölçer (hepsi ±%2 içinde).
- Simetrik araçlar: ağırlık alanı ayna eşleriyle ortalanır, genişlik alanı anti-simetrikleştirilir → sol/sağ ±1,00 mm.
  Eğrilik düzeltme yüz orta çizgisine (x=0) göre; sentetik asimetrik burunda 2,77 → 0,66 mm.
- Sentetik test (sahte FLAME, 5 görünüm): yüz 1,67 mm, burun 0,95 mm hata (ortalama burun olsaydı 14,9 mm).

## Gerçek veri (kendi fotoğraflarımız, 5 Aralık)
- Yaw işareti doğrulandı: sağ çapraz fotoğrafta burun x=0,74 (sağda), yaw +41°.
- MediaPipe gerçek 90° profilde yaw'ı ~61–64° ölçüyor (doyuyor) ya da hiç yüz bulmuyor → profil eşiği 52°,
  video profil kovası |yaw| ≥ 56°. Önceki 78°+ kovası hiç dolmuyordu.
- Dosya adları görünüm içermiyor → otomatik atama: yaw ile ön/±45/±90; yüz bulunamazsa segmentasyonla
  (yüz derisi saça göre hangi taraftaysa burun o tarafa bakar). 10/10 fotoğraf doğru atandı.
- Video: iki kişide de 6 net kare, ~1 s; kapsanan yaw −61…+67.

## Arayüz (5 Aralık)
- Makinede Node.js yok → Vite yerine derlemesiz ES modülleri + import map; three 0.187.0 (MIT) `frontend/vendor/three`'e
  kopyalandı, sha512 doğrulandı. FastAPI `frontend/`'i `/` altında sunar; tek süreç, tek port, yalnız 127.0.0.1.
- Araçlar tarayıcıda FLAME köşe indeksinde uygulanır (GLB köşeleri `glb_to_flame` ile eşlenir), normaller FLAME
  üçgenlerinden → UV dikişlerinde kırık yok. Python `apply_tools` ile aynı sıra (doğrusal, sonra dönüş).
  Tarayıcıda ölçülen: tüm mm araçları birebir (ör. +2,000 mm), uç kalkıklığı +15° → 15,00°.
- Perde: iki sahne aynı kamera ve TAM ekran projeksiyonla çizilir, yalnız makas bölgesi farklı (ilk denemede
  viewport daraltılmıştı → öncesi görüntüsü sıkışıyordu).
- Ölçüm çizgileri meta.measure köşelerine bağlı (araçlarla birlikte hareket eder): burun uzunluğu, uç çıkıklığı,
  nazofrontal/nazolabial açı, kanat ve uç genişliği; kamera açısına göre uygun olanlar gösterilir.
- PDF harici kütüphanesiz: tek sayfa A4 yatay, JPEG doğrudan (DCTDecode) gömülür; xref ofsetleri doğrulandı.
- Süre sayacı (F18): "3D modeli oluştur" tıklamasından düzenlenebilir modelin ekrana gelmesine kadar.

## VGGT gerçek fotoğraflarla (5 Aralık)
- İndirme tamamlandı (5 026 874 952 bayt). `tools/test_vggt.py`: yükleme 15–25 s (sunucu açılışında bir kez),
  5 kare çıkarım 1,3 s, tepe VRAM 4,0 GB (bf16 ağırlık). fp32 ağırlık + bf16 autocast tepe 8,1 GB → 8 GB kartta olmaz.
- Güven çok düşüktü (medyan 1,00 = en düşük; fp32'de de aynı → bf16 suçlu değil). Neden: kafa dönüyor, arka plan
  sabit → katı sahne değil. Arka plan segmentasyonla beyaza boyanınca ön plan güven medyanı 1,0 → 1,4–1,9.
  Akışa eklendi (`run._white_bg`). VGGT yine kalite kapısından geçmezse otomatik atlanır.

## Odak uzaklığı (EXIF) — jüri sorusu "kamera iç parametreleri?"
- WhatsApp fotoğraflarında EXIF yok (10/10). EXIF varsa 35 mm eşdeğer odak kullanılır (köşegen eşdeğerliği).
  Yoksa 26 mm (telefon ana kamerası) varsayımı; fotoğraflar ortak odak, video kareleri ayrı ortak odak.
- Denendi/bırakıldı: odağı landmarklardan serbest kestirmek. Sentetikte gerçek 32,5 mm, 26 mm'den başlayınca
  kestirim 23,4 mm'ye kaçtı (yanlış yön; odak–uzaklık–şekil belirsizliği, 1,5 px gürültü). Sıkı önsele dönüldü.
- Duyarlılık: odak %25 yanlışken burun hatası 0,98 mm (doğru odakta 0,95 mm) → burun benzerliğini bozmuyor.

## Otomatik doğrulama (`pipeline/validate.py`, her çalıştırmada)
Her girdi açısından tahmini kamerayla render → `sessions/<kişi>/<zaman>/validation/<görünüm>.jpg`
(fotoğraf | render | bindirme: yeşil = foto siluet/noktalar, kırmızı = model) + `metrics.json`.
Metrik tanımları: landmark RMS (1000 px genişliğe normalize), burun noktaları RMS, kaş–çene bandında siluet IoU,
profilde burun ön kenarı satır bazında sapma (burun derinliğinde mm), yüz bölgesinde SSIM. Süre ~1,1 s / 5 görünüm.

Sentetik temel ölçüm (sahte FLAME, gerçek veri DEĞİL — gerçek FLAME gelince bu tablo gerçek kişilerle tekrarlanacak):

| Metrik | Hedef | Sentetik | Not |
|---|---|---|---|
| Landmark RMS (px@1000 gen.) | < 2 | 2,35 (en kötü 3,02 sol 45°) | gürültü 1,5 px eklenmiş |
| Burun noktaları RMS | < 1,5 | 1,38 (en kötü 1,61) | |
| Siluet IoU | > 0,95 | 0,934 (0,903–0,963) | sahte kafa arkası gözlenmiyor |
| Profil burun konturu | < 1,5 mm | 2,27 (sağ 3,94 / sol 0,59) | sağ–sol farkı incelenecek |
| Yüz SSIM | belirlenecek | 0,92 (sağ profil 0,73) | |

## Gerçek FLAME + gerçek kişiler (5 Aralık, ~17:00–17:40)
- FLAME 2023 Open: 5023 köşe, 9976 üçgen, 300 şekil + 100 ifade; maskeler 14 bölge; MediaPipe embedding 105 nokta.
  Pakette UV yok → kendi açılımımız (`tools/make_uv.py`): ilk xatlas denemesinde yüz 15 parçaya bölündü ve dikiş
  BURUN SIRTI ORTASINDAN geçti → yüz için kendi LSCM kodumuz (tek parça); 2 ters üçgen (göz/dudak kıvrımı) +
  komşuları (32 üçgen) yüz parçasından çıkarıldı. Örtüşme yok, yüz atlasın %58'i.
- Gerçek akışta sahte/elipsoid FLAME yedeği kaldırıldı (yalnız otomatik testte, ayrı klasörde).

Doğrulama metrikleri (ortalama; landmark px@1000 genişlik, kontur = profil burun ön kenarı):

| Sürüm | Kişi | Süre | Landmark RMS (foto ön/±45) | Burun lmk RMS | Siluet IoU | Profil burun konturu (foto sağ/sol) |
|---|---|---|---|---|---|---|
| A ilk | Kişi 1 | 37,3 s | 4,32 / 4,42 / 4,17 | 6,58 | 0,893 | 2,80 / 4,80 mm |
| A ilk | Kişi 2 | 36,8 s | 3,35 / 4,45 / 5,56 | 10,91 | 0,891 (sağ profil 0,62) | 2,23 / 1,12 mm |
| B +profil fotoda nokta yok, video ≥55° siluet | K1 / K2 | 35,6 / 32,0 s | — | — | 0,893 / 0,904 | K1 0,61 / 5,72; K2 1,65 / 1,07 |
| C +açı ızgara araması, ön kontur | K1 / K2 | 37,4 / 36,7 s | — | — | 0,891 / 0,888 | K1 5,53 / 17,72; K2 2,77 / 1,25 → **REDDEDİLDİ** |
| **D (kabul)** profil fotoda nokta yok, video noktalı | Kişi 1 | 43,6 s | 4,32 / 4,42 / 4,17 | 6,59 | 0,893 | 2,84 / 4,93 mm |
| **D (kabul)** | Kişi 2 | 41,0 s | 3,19 / 4,06 / 5,40 | 9,13 | 0,909 (sağ profil 0,76) | **1,10 / 1,26 mm** |

- B'de video ≥55° kareleri 85° varsayımıyla siluete alındı: Kişi 2 video konturu 1,7 → 5,9 mm kötüleşti (bu kareler
  gerçekte ~70–75°). C: sakal ve alna düşen saç fotoğraf ön konturunu bozdu, ızgara araması yanlış açıya kilitlendi.
- Landmark RMS ortalamasını ~65° video kareleri (MediaPipe doyması, 21–26 px) şişiriyor; fotoğraflar 3,2–5,6 px.
- Açık sorunlar: Kişi 1 sol profil 4,9 mm (fotoğraf tam profil değil ~75°, baş öne eğik); tepe VRAM 7,57 GB
  (reserved; VGGT 11 kare); fotoğraf landmark RMS hedef 2 px'in üstünde (3–5,6).

## Süre ölçümleri
- Sentetik Kişi (5 foto, RTX 5070): fit 5,9 s · burun 0,8 s · doku 6,6 s · GLB 0,2 s · toplam ~14 s
  (pipeline yükleme + warm-up ~11 s, sunucu açılışında bir kez).
`tools/bench/timings.csv` — her işin aşama süreleri.

## Doku v2 (GPU, 5 Ara 18:18)
- torch/GPU pişirme: orijinal çözünürlükte grid_sample, cos<0,3 dışlanır, maske 24 px aşındırılır (yaka sızması/beyaz boyun çizgisi gitti).
- Harmanlama: Laplacian piramidi (6 bant). Yüz/boyun yumuşak W²; kulak + saç derisi + kulağın 25 mm çevresi tek en iyi görüntü, derinlik toleransı 1,5 mm (hayalet kulak). Diğer bölgeler 4 mm (1,5 mm boyunda üçgen yamalar bıraktı).
- Denenen/bırakılan: her yerde tek kazanan → foto SSIM 0,644→0,541 (görüntüler arası kayma); geri alındı.
- Video karelerine yerel renk düzeltmesi (48² fark haritası; Kişi 1 boynundaki koyu video0 yaması).
- Boşluk dolgusu: saç derisinde saç medyanı, diğer bölgelerde ten medyanı.
- Doku süresi 10,1 → 3–5 s; tepe VRAM 5,25 GB (ilk sürüm 8,2 GB idi → fp16 + kanal kanal).
- SSIM: foto açıları ±0,01 (değişmedi); video kareleri −0,03/−0,05. Bunun sebebi video renginin bilerek fotoğrafa çekilmesi.

## Benzerlik, ölçüm, hız (5 Ara 19:50)
| Değişiklik | Kişi 1 | Kişi 2 | Karar |
|---|---|---|---|
| Video >60° kareler: landmark yalnız kamerayı taşır (şekil gradyanı kesik), burun ince ayarında yalnız siluet | foto RMS 4.33/4.41/4.19 → 4.23/4.46/4.12 | 3.19/4.01/5.40 → 3.18/3.83/5.13 | kabul |
| Saç hacmi (hair.py): yalnız scalp, normal boyunca −15/+30 mm, ten+saç siluetine, Laplacian; yüz/burun/kulak sabit | baş IoU ort 0.773 → 0.810 (ön 0.756 → 0.818; profiller −0.01) | 0.822 → 0.859 (ön 0.837 → 0.890; profiller −0.005/−0.014) | kabul; profil 0.94 hedefine ulaşılamadı: profil kamerasının ölçeği yalnız yüzden geliyor, ön görünümle çelişiyor |
| Profil kamerası: A = tüm orta çizgi, B = alın–burun–üst dudak bandı (+0,3 tüm çizgi); B yalnız bantta daha iyi ve tüm çizgide ≤1,5×A ise | kontur sağ/sol 2.0/4.1 → 1.45/1.12 mm | 1.38/1.07 → 0.60/1.06 mm | kabul (yalnız bant: Kişi 2 sol 14 mm, yerel minimum → reddedildi) |
| Fit tüm görünümlerde tek tensör (Adam eleman bazlı → aynı sonuç) | fit 14–20 s → 3,9 s | aynı | kabul; erken durdurma gerekmedi (yakınsama riski) |

Toplam (yükleme → model): Kişi 1 20,6 s, Kişi 2 19,2 s. Aşamalar (Kişi 1): views 1,2 · fit 3,9 · vggt 1,8 · nose 1,5 · hair 1,0 · texture 5,2 · validate 4,4 · export 0,2 s. Tepe VRAM 5,47 GB (VGGT).
MediaPipe paralelleştirme yapılmadı: views aşaması toplam 1,2 s (kazanç < 1 s). Warm-up sunucu açılışında zaten var.

### Ölçüm açıları (nose/profile.py, tools/profile_angles.py)
Eski tanım: nazofrontal ~151, nazolabial ~145 (nasion sığ; nazolabialde columella yerine burun ucu kullanılıyordu).
Yeni kural (model ve fotoğraf siluetinde aynı): her yükseklikte en ön nokta → profil eğrisi.
- Pronasale: uç platosunun ortası.
- Nasion: glabella–pronasale doğrusunun en gerisi.
- Glabella: nasionun 6–16 mm üstünde en ön nokta.
- Subnasale: uç–(ucun 30 mm altı) doğrusunun en gerisi.
- Labrale superius: subnasalenin 8–18 mm altında en ön nokta.
- Columella: subnasaleden çizilen alt teğet.
Fotoğraf: siluet kenarı kayıtlı kamerayla modelin orta düzlemine geri izdüşürülür (mm). Ten maskesi kullanılır; kişi maskesinde Kişi 1 sağ profilde alın önündeki saç NF'yi 99° yapıyor.

| | foto sol / sağ (ort.) | model 3D (arayüz) | fark |
|---|---|---|---|
| Kişi 1 NF | 143.6 / 142.9 (143.3) | 148.4 | 5.1° |
| Kişi 1 NL | 111.9 / 116.2 (114.0) | 113.8 | 0.3° |
| Kişi 2 NF | 140.7 / 139.5 (140.1) | 150.5 | 10.4° |
| Kişi 2 NL | 126.4 / 111.5 (119.0) | 124.0 | 5.1° |

- Gerçek kişilerin NF'si fotoğrafta ~140–144°: klinik "normal" 115–135 dışında, ama ölçüm hatası değil.
- Aynı kişinin iki profil fotoğrafı NL'de 15°'ye kadar ayrışıyor (baş eğimi, mimik, tam 90° olmayan açı); fotoğraf ölçümünün kendi belirsizliği ±5°'den büyük.
- Kişi 2 NF 10°: modelde nasion fotoğraftan sığ. Burun ince ayarı yalnız burun maskesini oynatıyor, nasion derinliği FLAME şeklinden geliyor. Sınır olarak sunumda söylenecek.
- Silüet tabanlı 3D ölçüm (orta çizgi ±15 mm) denendi: göz kapakları/kaşlar profil eğrisine giriyor (NF 74–94) → bırakıldı.

## Nasion bölgesi burun ince ayarına (5 Ara 20:02) — REDDEDİLDİ
Burun kökünün 16 mm çevresi (göz bölgeleri ve göz küreleri sabit, |x| < 10 mm) 0,5 ağırlıkla serbest bırakıldı.
- Kişi 1: profil konturu 1,45/1,12 → 4,38/6,63 mm (bozuldu).
- Kişi 2: NF farkı 10,4° → 11,1° (düşmedi).
Geri alındı (`BURUN3D_RADIX=1` ile açılabilir).
**Sunumda sınır olarak:** nasion derinliği FLAME şekil uzayından geliyor; Kişi 2'de nazofrontal açı fotoğraftan ~10° geniş ölçülüyor. Nazolabial ve burun konturu ±1–2 mm içinde.

## Doku keskinliği denemesi (5 Aralık ~20:30) — reddedildi, sınır olarak not
- Girdi sınırı: WhatsApp fotoğrafları 1200×1599 (Kişi 2) / 1536×2048 (Kişi 1). Burunda yalnız ~3,5 px/mm.
  2048 doku yüzde 5,4 texel/mm (burun 3,5) → doku çözünürlüğü değil **girdi** sınırlıyor. Orijinal (sıkıştırılmamış)
  fotoğraf ~2–3× daha fazla piksel/mm verir; örnekleme zaten orijinal çözünürlükte (grid_sample).
- Keskin ayrıntı bandı (en ince Laplacian bantları yalnız en iyi görüntüden, W^12, 2 bant): yüz SSIM
  Kişi 1 0,635 → 0,587, Kişi 2 0,784 → 0,754 (ön görünüm dahil). W^6, 1 bant: 0,617 / 0,774. Görüntüler arası
  1–2 px kayma ortalanınca bulanıklık, seçilince kenar kayması oluyor; fotoğrafa benzerlik düştüğü için kapalı
  (`DETAIL_LEVELS = 0`).
- 4096 doku: 11 görüntüyle texel başına renk/ağırlık tabloları 8 GB'a sığmadı (10,3 GB, sunucu açıkken).
  Maskeler yarım çözünürlüğe alındı ama Cst/Wst yine büyük. Yalnız elle: `BURUN3D_TEX4096=1`; otomatik geçiş yok
  (Kişi 1 güvencesi). Bu fotoğraflarda ek ayrıntı da yok.

## Kulak oturtma + şakak kaması (5 Aralık ~21:15) — kabul
- **Cam kulak**: FLAME kulağı gerçek kulağa göre 1–2 cm aşağıda/önde kalıyordu; yan fotoğraftaki kulak dokusu kafaya,
  model kulağına yanak/sakal düşüyordu. Yeni aşama `pipeline/ears.py` (burun ince ayarından sonra, saçtan önce,
  ~0,4 s): her kulak için öteleme (≤20 mm) + ölçek (0,85–1,30), kulağı yandan gören fotoğraflarda kulağın
  **üst/arka** dış kenarı saç maskesi sınırına, hiçbir kulak noktası saçın içinde değil. Çevre 25 mm yumuşak geçiş;
  burun/göz/dudak sabit. Kenar kaybı Kişi 1: 7,1→0,5 / 3,5→0,4; Kişi 2: 27→0,5 / 26→0,8.
  - İlk deneme (hedef = yüz teni sınırı) kulağı YANAĞA çekti: kulak arkası boyun tenine dayanınca en yakın sınır
    yanaktı. Saç sınırı güvenilir hedef.
  - Metrik: SSIM 0,635/0,782 (aynı), profil konturu aynı aralıkta, Kişi 2 ön baş IoU 0,884→0,874 (kulak siluetinin
    ön görünümde yer değiştirmesi; görsel kazanç için kabul).
- **Şakak kaması**: sorun saç/kulak "tek en iyi görüntü" bölgesinde video karesinin (video0 0,58) fotoğrafı
  (sol profil 0,50) kıl payı geçmesiydi — düşük çözünürlüklü, farklı pozlu kama. Artık video ancak fotoğraftan
  2,5× iyiyse seçilir (`VIDEO_HARD_PENALTY`). Açık renkli kama gitti; görüntüler saç sınırında birkaç mm anlaşmadığı
  için ince bir ton geçişi kalıyor (sınır).
  - Reddedilen: saç çizgisi 20 mm'yi tek-görüntü bölgesine almak (şerit kalmadı mı? kaldı; SSIM 0,636→0,629).
- UV kenar genişletme (`dilate_uv`, 3 px): ada dışındaki kenar texelleri en yakın üçgene atanır (dikiş sızması azalır;
  texeli hiç olmayan üçgen 33→29). Önbellek sürümü `g3`.
- Bilinen (önceden var): "uzunluk +5 mm" Kişi 1'de koşudan koşuya 1 üçgen ters çeviriyor (10 oturumdan 7'si);
  burun ince ayarının koşu farkına bağlı. Ayrı iş.

## Kullanıcı karşılaştırması düzeltmeleri (5 Aralık 21:25–21:55)
Önce = 21:15 oturumları, sonra = 21:53 (`logs/son_*.log`). Kişi 2 = arayüzde "Kişi 1" yüklenen kişi.

| Ölçü | Kişi 1 önce → sonra | Kişi 2 önce → sonra |
|---|---|---|
| Süre (yükleme→model) | 27,9 → 24,9 s | 28,6 → 24,1 s |
| Tepe VRAM | 5,47 → 5,52 GB | 5,47 → 5,52 GB |
| Baş IoU ort (ten+saç) | 0,821 → 0,873 | 0,860 → 0,903 |
| Baş IoU ön | 0,819 → 0,887 | 0,874 → 0,922 |
| Ön yüz SSIM | 0,715 → 0,741 | 0,838 → 0,862 |
| SSIM ort (5 foto) | 0,635 → 0,622 | 0,782 → 0,768 |
| Profil konturu | 0,9/1,2 → 0,8/1,0 mm | 0,7/1,1 → 0,7/1,1 mm |

1. **Saçta ten şeritleri** — kabul. (a) UV: yüz LSCM adası alın + ön saç + şakakları kapsar (kulak merkezinin 25 mm
   önü, göz hizası üstü); dikişler kafa arkasına/tepeye taşındı (`tools/make_uv.py FRONT_ISLAND`, yüz payı %65,
   2048'de 5,1 texel/mm; eski UV `assets/flame/flame_uv_v1_backup.npz`). (b) Ada kenarı genişletme 12 px.
   (c) Saç/ten oylaması: görüntüler segmentasyonda bir texel için saç/ten konusunda anlaşmazsa ağırlıklı çoğunluk
   kazanır, azınlık renk vermez (Kişi 2'de 143 bin texel). Sol 45°/sol profildeki ten kaması ve çapraz şerit yok.
2. **Saç hacmi** — kısmen. Aralık −25/+50 mm, Laplacian 0,3→0,03, 300 adım. Baş IoU 0,87/0,90 (hedef 0,95 değil);
   kalan açık profilde kafa arkası (FLAME ortalama kafa arkası bu kişilerde 1,5–2 cm uzun; H_MIN −40 fark etmedi).
3. **Boyun** — kısmen. Görülmeyen ten bölgesi düz medyan yerine komşu renkle (push-pull, düz renge ancak dokunun
   %12'si uzakta). Dışa aktarılan GLB/pafta: çeneden 50 mm aşağısı kesik (34–48 üçgen; doğrulama tam mesh).
   Çene altı hiçbir fotoğrafta görünmüyor: bulanık yama kalıyor (sınır). Boyun yanlarında ton farkı kalıyor.
4. **Göz/kaş** — doku kısmı kabul: göz bölgesi (FLAME eye_region, 8 mm geçiş) yalnız ön fotoğraftan. Ön SSIM
   +0,026/+0,024, 45° SSIM −0,03 (45°'den bakınca göz dokusu önden). Göz kapağı geometrisi (landmark ağırlığı):
   zaman nedeniyle yapılmadı.
5. **Çene altı** — reddedildi: aşağı bakan çene altını tek-görüntü bölgesine almak SSIM'i 0,004 düşürdü, görsel
   kazanç küçük (`BURUN3D_CHIN_HARD=1` ile açılır).
6. **Kulak** — önceki turda: kulak oturtma + tek en iyi görüntü (foto öncelikli).

## Faz 3 denetimi (5 Aralık 22:00–22:20)
- **12 araç (F6/F14)**: "uzunluk +5" Kişi 1'de koşudan koşuya 1 iğne üçgeni çeviriyordu. 4× düzgünleştirme denendi:
  başka oturumlarda 3–4 üçgen → reddedildi. Kalıcı çözüm `regions._unflip`: her doğrusal araç min/max'ta denenir,
  ters dönen üçgenlerin 1 halkası + ayna eşleri yerel Laplacian ile düzgünleşir, ölçüm köşeleri sabit (mm hatası 0).
  Kişi 1+2'nin tüm 52 oturumu TAMAM; test_step3 32/32.
- **Kuyruk**: arayüzde 3 kişi yüklendi, "Tüm kişileri sırayla oluştur" → Kişi 1 23,4 s, Kişi 2 21,9 s (toplam 47,1 s
  sıra dahil), Kişi 3 15,7 s (videosuz). Her oturumda model.glb, meta.json, changes.json (video_used 6/6/0),
  pafta.png, pafta.pdf.
- **F18 hata**: kuyrukta arka planda biten kişinin sayacı sekmesi açılana kadar sayıyordu (329,8 s). Artık iş
  "done" olunca durur (doğrulama: 24,6 s, sunucu 24,27 s).
- **F19**: 375 px'te kişi sekmeleri "Kişi/1" diye kırılıyordu; sekmeler kendi satırında, yana kaydırmalı. Taşma yok.
- F8/F9 (aynı kamera, Öncesi/Sonrası etiketleri), perde, ölçümler, fark haritası (0–3 mm lejant) arayüzde görüldü.
- GLB (boyun kesik) trimesh'te dokulu açılıyor: ~6320 köşe, ~9930 üçgen, 2048² doku.

## Kişi 2 karşılaştırma düzeltmeleri (6 Aralık 00:35–02:15)
Ölçüm aracı: `bash tools/ab.sh <etiket>` (Kişi 1+2 çalıştırır, süre/metrik + `logs/ab/<etiket>/` altında
6 görünüm ve burun 4x yakın plan: `tools/compare_view.py`). Burun 4x render'ı akış dışında (akış süresine eklenmez).
Yeni metrik: `sharp_eyes/nose/ears` = bölgede render / fotoğraf bant enerjisi (DoG 1–2,5 px; düz Laplacian
render'ın örtüşme gürültüsünü keskinlik sayıp 3–10 veriyordu).

| | Kişi 1 önce | Kişi 1 sonra | Kişi 2 önce | Kişi 2 sonra |
|---|---|---|---|---|
| Süre (yükleme→model) | 28,4 s | 33,2 s | 27,6 s | 32,0 s |
| Tepe VRAM | 5,52 GB | 6,11 GB | 5,52 GB | 6,10 GB |
| Baş IoU | 0,872 | 0,872 | 0,903 | 0,903 |
| Profil burun konturu | 1,00 mm | 1,06 mm | 1,05 mm | 1,02 mm |
| Burun landmark RMS | 5,83 px | 5,75 px | 8,32 px | 8,33 px |
| SSIM (yüz) | 0,622 | 0,537 | 0,767 | 0,696 |
| Keskinlik göz / burun / kulak | 0,99 / 0,99 / 1,25 | 1,00 / 1,57 / 1,24 | 1,20 / 1,29 / 1,11 | 1,21 / 1,94 / 1,09 |
| 12 araç (`test_tools`) | TAMAM | TAMAM | TAMAM | TAMAM |
"Önce" = profil araması kapalı, eski ağırlıklı ortalama doku (v0b). Kontur ±0,15 mm koşudan koşuya oynuyor.

- **0) Süre:** arayüzde Kişi 2 60,3 s sürmüştü; neden `fit` aşaması 4 → 36,6 s: eğitim paketinden taşınan profil kamera
  araması (`profile_cam.py`, iki profil × ~16 s). Üstelik SSIM 0,77 → 0,61, kontur 1,06 → 1,34 mm, VGGT kapıdan
  düştü. **Varsayılan kapalı** (`BURUN3D_PROFSEARCH=1`). Tam profil olmayan profil fotoğrafı (ölçülen |yaw| < 58°)
  artık noktalarıyla kullanılıyor (`PROFILE_SAT_YAW`).
- **1) Doku:** ağırlıklı ortalama yerine texel başına TEK görüntü (`texture._select_labels`): veri maliyeti
  1 − (açı/görünürlük ağırlığı × piksel yoğunluğu, video cezalı) normalize; komşu etiket farklıysa
  λ(1 + renk farkı/12) cezası, ICM (1024² ızgara, ≤8 tur, ~0,5 s) → dikiş iki görüntünün aynı göründüğü yere kayar;
  dikiş boyunca alçak frekans multiband ile eşitlenir (Poisson yerine; ince ayrıntı hiç üst üste binmez).
  Önce her görüntü UV'de ön fotoğrafa optik akışla (DIS, yerel kontrast normalize) hizalanır (`_align_views`);
  akışın medyanı 0,006·S'den büyükse (profillerde 40–120 texel: çöp akış, burun deliğini siliyordu) uygulanmaz.
  45°'de gözenek/sakal ayrıntısı belirgin arttı; SSIM düşüşü beklenen: eski harmanlama her görünüme kendi
  fotoğrafının rengini karıştırıyordu (SSIM o yüzden yüksekti), şimdi her bölge tek fotoğraftan.
  GLB dokusu 4:4:4 JPEG q95 (renk alt örnekleme yok); Three.js anizotropi = max (16), mipmap trilinear, sRGB.
  Doku yoğunluğu 5,1 texel/mm ≥ ön fotoğraf 4,7 (Kişi 1) / 3,6 (Kişi 2) px/mm.
  Denenip bırakılan: λ 0,12 (fark yok). Kalan: 45°'de burun kanadında koyu leke ve profilde soluk burun deliği —
  doku değil GEOMETRİ: FLAME burun deliği boşluğu fotoğraftakinden yukarıda/arkada (Kişi 1'de önden tamamen kapalı,
  boşluk köşeleri 10–15 mm geride).
- **2) Burun deliği kaybı** (`nose_fit.nostril_blobs`): ön görüntüde koyu delik lekeleri (MediaPipe burun altı
  çokgeni, eşik 0,55 × medyan) ↔ modelin aşağı bakan + içbükey burun köşelerinin izdüşüm merkezi. Kişi 1 önde
  34/43 → 9/17 px, profilde delik doğru yerde göründü; Kişi 2 10 → 6 px. AMA 12 araç testi bozuldu (uzunluk/kolumella
  ±3–5 mm'de 1–6 ters üçgen, simetri 0,28–0,44 mm > 0,25); simetri ağırlığı 0,3 de yetmedi. **Varsayılan kapalı**
  (`BURUN3D_NOSTRIL_W=2000` ile açılır). Yapılmadı: burun alt-bölümleme (topoloji değişikliği GLB, UV, landmark
  gömme, araç ağırlıkları ve arayüzü kod dondurmadan önce riske atıyordu), alar genişliği kaybı, MoGe-2.
- **3) Boyun** (yalnız GLB/pafta, `run._shape_neck`): çene altı 5 mm'den itibaren 15 mm geçişle boyun kesiti
  çene altı 20 mm halkasının yarıçapına ve en fazla 58 × 62 mm elipse çekilir (omuz kanatları gitti), çene altı
  50 mm'den kesilir, sarkan köşeler kesim düzlemine oturur (düz alt kenar). Yüz/kafa köşeleri değişmez.
- **Burun deliği kaybı onarım denemesi (02:20–02:40, 20 dk sınırı doldu, kapalı kaldı):**
  (1) `_unflip` 60 tur + ayna eşleriyle simetrikleştirme → Kişi 1 uzunluk düzeldi ama kolumella 6 ters üçgen;
  Kişi 2 simetri 0,44 → 0,64–1,31 mm; delik kaybı kapalı Kişi 1 oturumu da bozuldu → geri alındı.
  (2) Burun ince ayarının son yer değiştirmesi ayna eşleriyle simetrik (`nose_fit`, yalnız delik terimi açıkken) →
  delik hatası aynı (Kişi 1 9/17 px, Kişi 2 6 px) ama uzunluk/kolumella 1–5 ters üçgen sürüyor.
  Teşhis: hata simetri değil; delik terimi boşluğun içindeki küçük üçgenleri büzüyor, uzunluk (±5 mm) ve kolumella
  (±3 mm) uçlarında bunlar ters dönüyor. Sonraki yol: delik bölgesine ayrı, güçlü kenar-uzunluğu/alan koruma
  düzenlemesi ya da araç ağırlıklarında boşluk köşelerinin sıfırlanması.
- **İkinci onarım denemesi (02:41–02:58):** delik terimi açıkken aktif bölgede kenar uzunluğu (ağırlık 20) + üçgen yönü
  (60°'den fazla dönen üçgene ceza, 50) korunur; final simetrikleştirme kapatıldı (`BURUN3D_NOSTRIL_SYMFIX`).
  Kişi 1: 12 araç **TAMAM**, delik hatası 34/43 → 13/21 px. Kişi 2: uzunluk +5 mm'de **2 ters üçgen** (delik
  hatası 10 → 8 px); kenar 80 / yön 200 ile de aynı. Varsayılan kapalı kalıyor; açmak: `BURUN3D_NOSTRIL_W=2000`.
- Süre notu: aynı kodla Kişi 1 33,2 → 40,4 s ölçüldü; artış CPU aşamalarında (doku 8,7 → 11,8 s, doğrulama 5,4 →
  7,6 s), GPU boşta. Makine yükü/ısıl durum; sunum öncesi şarja takılı, diğer uygulamalar kapalı ölçülmeli.

## Otomatik açı atamada alttan çekim hatası (6 Ara 02:40)
- Belirti: yeni kişi (6 foto, biri alttan) modelinde çift kaş/göz, kaymış dudak, yanakta ikinci kulak; VGGT atlandı (RMS 6,9 mm).
- Sebep: `auto_assign` yalnız yaw'a bakıyordu; alttan çekim (yaw 0,2°, pitch 42,8°) gerçek önün (yaw −1,1°) yerine "ön" yuvasına girdi.
  Fit yanlış kamerayla yapıldı (ön landmark hatası 8,8 px), doku iki tutarsız görüntüden harmanlandı.
- Düzeltme: |pitch| > 30° olan foto ön/çapraz yuvasına konmaz ("alttan/üstten çekim, kullanılmadı"), puana 0,5·|pitch| eklendi.
  Aynı fotoğraflarla: ön landmark 8,8 → 3,5 px, görüntü net. Kişi 1/2 ataması değişmedi; test_step2 9/9.
- Kalan: profilde kafa arkası fotoğraftan büyük (saç hacmi), profil fotoğraflarında yüz noktası yok → VGGT yine atlandı (RMS 5,8 mm).
