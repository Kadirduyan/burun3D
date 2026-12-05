# Teslim günü kontrol listesi (6 Aralık)

## 12:00–12:30 Dondurma öncesi
- [ ] `git status` temiz; `python tools\test_step2.py` 9/9, `python tools\test_step3.py` 32/32
- [ ] Son Kişi 1 oturumu: `python tools\test_tools.py <oturum>` → ARACLAR: TAMAM; `python tools\check_glb.py <oturum>` → SONUC: TAMAM
- [ ] 12:30: `git tag v1.0` + `git push origin v1.0` (etiketten sonra kod değişmez)

## Makine hazırlığı (gizli set öncesi)
- [ ] Şarj takılı, Windows güç modu "En iyi performans"; Chrome/oyun/başka GPU uygulaması kapalı
  (açık önizleme sunucusu bile süreyi 34 → 40 sn yapıyor)
- [ ] Tek sunucu: `.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`
  → günlükte warm-up bitti (~24 sn) görülmeden yükleme yapma
- [ ] Tarayıcı http://127.0.0.1:8000 tam ekran, yakınlaştırma %100
- [ ] Gizli set klasörü masaüstünde, Kişi 1/2/3 alt klasörleri; fotoğraflar asla dışarı yüklenmez (KVKK)

## OBS (12:30–13:00 kayıt)
- [ ] Sahne: Ekran yakalama (tüm ekran) + **görünür saat** (Windows görev çubuğu saati açık veya OBS "Text (GDI+)"
  saat kaynağı); kayıt 1080p/30, MKV (çökmeye dayanıklı) → sonra MP4'e remux
- [ ] Kayıt sırası: saat görünür → klasörden Kişi 1 fotoğraflarını sürükle → süre sayacı → model →
  6 görünüm, 2–3 araç (mm değeri), yan yana/perde → Kişi 2, Kişi 3 kuyrukta → pafta + GLB indir
- [ ] Prova: bir kez geliştirme setiyle baştan sona kayıt, dosyayı oynatıp saati ve sesi kontrol et

## Teslim (hackathon.prosicht.com, 6 haneli takım kodu)
- [ ] Her kişi için `sessions/<kisi>/<zaman>/`: model.glb, meta.json, changes.json, pafta.png/pdf
- [ ] Ekran kaydı (MP4), repo bağlantısı + `v1.0` etiketi, README (lisans tablosu, VGGT-1B ticari değil)
- [ ] Sunum: `sunum/Burun3D_sunum.pptx` (7 slayt, `python tools\make_deck.py` ile yeniden üretilir;
  görseller yüz içerdiği için repoda değil)

## Sunum (≤5 dk, 13:30–16:00)
- 1 dk akış + süre (slayt 1–2) · 1 dk benzerlik + doku (3–4) · 1 dk araçlar + karşılaştırma (5–6) ·
  0,5 dk sınırlar (7) · 1,5 dk canlı demo (önceden açık oturum; canlı üretim yalnız zaman kalırsa)
- Jüri soruları: `docs/notlar.md` (denenen/bırakılan yollar, ölçümler)
