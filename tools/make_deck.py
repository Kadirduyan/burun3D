"""Sunum destesi (7 slayt, 16:9). Gorseller sunum/img altinda (yuz icerir: gitignore, repoya girmez).
Kullanim: python tools/make_deck.py  ->  sunum/Burun3D_sunum.pptx"""
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "sunum" / "img"
OUT = ROOT / "sunum" / "Burun3D_sunum.pptx"

NAVY = RGBColor(0x0B, 0x33, 0x40)     # baskin koyu
TEAL = RGBColor(0x0E, 0x8A, 0x6D)     # marka
MINT = RGBColor(0x6F, 0xE3, 0xC4)
AMBER = RGBColor(0xF2, 0xA5, 0x41)    # vurgu
INK = RGBColor(0x12, 0x30, 0x3D)
MUTED = RGBColor(0x5D, 0x75, 0x80)
TINT = RGBColor(0xEE, 0xF5, 0xF3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    paras = runs if isinstance(runs, list) else [runs]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        items = p if isinstance(p, list) else [(p, {})] if isinstance(p, str) else [p]
        for t, o in items:
            r = para.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.italic = o.get("italic", False)
            r.font.name = o.get("font", font)
            r.font.color.rgb = o.get("color", color)
        para.space_after = Pt(o.get("after", 6)) if items else Pt(6)
    return tb


def title(slide, t, color=INK):
    text(slide, 0.6, 0.45, 12.1, 0.9, t, size=34, color=color, font=HEAD, bold=True, name="Baslik")


def box(slide, x, y, w, h, fill, radius=True, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                               Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    if radius:
        s.adjustments[0] = 0.08
    if name:
        s.name = name
    return s


def circle_num(slide, x, y, d, n, fill=TEAL, fg=WHITE):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.name = BODY
    r.font.color.rgb = fg
    return c


def stat(slide, x, y, w, big, small, color=TEAL, sub=MUTED, bigsize=44):
    text(slide, x, y, w, 0.85, big, size=bigsize, color=color, font=HEAD, bold=True)
    text(slide, x, y + 0.85, w, 0.7, small, size=14, color=sub)


def picture(slide, path, x, y, w=None, h=None, name=None):
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    p = slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)
    if name:
        p.name = name
    return p


# ------------------------------------------------------------------ 1 baslik
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
text(s, 0.8, 1.2, 7.5, 1.2, "Burun3D", size=66, color=WHITE, font=HEAD, bold=True)
text(s, 0.8, 2.45, 7.0, 1.2, "Üç fotoğraftan kişiye özgü, fotoğraftan dokulu 3D kafa ve milimetrik burun simülasyonu",
     size=22, color=MINT)
for i, (b, sm) in enumerate([("34 sn", "fotoğraftan düzenlenebilir\nmodele (Kişi 1)"),
                              ("%100", "yerel: fotoğraf bu\nbilgisayardan çıkmaz"),
                              ("12", "burun aracı, mm ve\nderece birebir")]):
    stat(s, 0.8 + i * 2.45, 4.45, 2.3, b, sm, color=AMBER, sub=WHITE)
pf = IMG / "pafta.jpg"
# paftadan on gorunum karesi
import cv2  # noqa: E402

pa = cv2.imread(str(pf))
H, W = pa.shape[:2]
tw = W // 6
front = pa[105:590, 8:520]
cv2.imwrite(str(IMG / "_front_model.jpg"), front)
picture(s, IMG / "_front_model.jpg", 8.45, 1.3, w=4.3, name="Model on gorunum")
s.notes_slide.notes_text_frame.text = (
    "Burun3D: üç zorunlu fotoğraf (ön, sağ ve sol çapraz), isteğe bağlı profiller ve kısa video. "
    "Sonuç fotoğraftan dokulu, kişiye benzeyen bir 3D kafa ve üzerinde milimetre/derece birimli 12 burun aracı. "
    "Her şey bu dizüstünde çalışıyor; fotoğraflar hiçbir sunucuya gitmiyor (KVKK).")

# ------------------------------------------------------------------ 2 akis + sure
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Fotoğraftan düzenlenebilir modele 34 saniye")
steps = [("Kontrol", "yüz noktaları, açı,\nbulanıklık, ışık"), ("Kaba fit", "FLAME 2023 Open,\nçok açılı, fp32"),
         ("Derinlik", "VGGT (bf16),\nkalite kapılı"), ("Burun ayarı", "landmark + profil\nsilueti + VGGT"),
         ("Doku", "tek görüntü seçimi,\nMRF dikiş"), ("Çıktı", "GLB + meta.json\n→ tarayıcı")]
for i, (h_, d) in enumerate(steps):
    x = 0.6 + i * 2.05
    box(s, x, 1.55, 1.85, 1.75, TINT, name=f"Adim {i + 1}")
    circle_num(s, x + 0.15, 1.7, 0.45, i + 1)
    text(s, x + 0.15, 2.25, 1.6, 0.4, h_, size=16, bold=True)
    text(s, x + 0.15, 2.65, 1.6, 0.65, d, size=12, color=MUTED)
cd = CategoryChartData(number_format='General')
stages = [("Görünümler", 1.4), ("Kaba fit", 4.5), ("VGGT", 1.9), ("Burun", 2.9), ("Kulak", 0.7), ("Saç", 3.9),
          ("Doku", 9.7), ("Doğrulama", 4.1), ("GLB", 0.4), ("Pafta", 2.8)]
cd.categories = [a for a, _ in stages]
cd.add_series("Süre (sn)", [b for _, b in stages])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(3.6), Inches(8.2), Inches(3.5), cd)
ch = gf.chart
ch.has_legend = False
ch.has_title = True
ch.chart_title.text_frame.text = "Kişi 1 aşama süreleri (sn) — RTX 5070 Laptop, 5 foto + video"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = MUTED
pl = ch.plots[0]
pl.gap_width = 60
pl.has_data_labels = True
pl.data_labels.font.size = Pt(11)
pl.data_labels.font.color.rgb = INK
pl.data_labels.number_format = "General"
pl.data_labels.number_format_is_linked = False
pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
pl.series[0].format.fill.solid()
pl.series[0].format.fill.fore_color.rgb = TEAL
ch.category_axis.reverse_order = True
ch.category_axis.tick_labels.font.size = Pt(11)
ch.category_axis.tick_labels.font.color.rgb = MUTED
ch.value_axis.visible = False
from pptx.enum.chart import XL_TICK_LABEL_POSITION, XL_TICK_MARK
ch.value_axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE
ch.value_axis.major_tick_mark = XL_TICK_MARK.NONE
ch.value_axis.format.line.fill.background()
ch.value_axis.has_major_gridlines = False
box(s, 9.2, 3.75, 3.55, 3.2, NAVY, name="Sure kutusu")
stat(s, 9.5, 3.95, 3.1, "34,2 sn", "Kişi 1, yükleme → model\n(Kişi 2: 33,1 sn)", color=AMBER, sub=WHITE)
text(s, 9.5, 5.55, 3.1, 1.3, ["Sınır 45 sn, tepe VRAM 6,1 GB / 8 GB",
                               "Modeller açılışta bir kez ısıtılır (~24 sn, süreye dahil değil)"], size=13, color=MINT)
s.notes_slide.notes_text_frame.text = (
    "Akış altı adım. En uzun adım doku (~10 sn): her texel için en uygun fotoğrafı seçip dikişleri gizliyoruz. "
    "VGGT bir güçlendirici: kalite kapısından geçmezse otomatik atlanır, model yine çıkar. "
    "Kişi 1 toplam 34 saniye; 10 dakikalık sınırın çok altında, hız bonusunun 45 sn hedefinin de altında.")

# ------------------------------------------------------------------ 3 benzerlik
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Model, fotoğrafla aynı kamerada örtüşüyor")
picture(s, IMG / "val_front.jpg", 0.6, 1.45, w=6.1, name="On dogrulama")
picture(s, IMG / "val_right90.jpg", 0.6, 1.45 + 6.1 * 560 / 1260 + 0.1, w=6.1, name="Profil dogrulama")
text(s, 0.6, 7.05, 8.1, 0.3, "Her girdi açısı: fotoğraf | aynı kamerayla model | bindirme (yeşil = foto, kırmızı = model)",
     size=11, color=MUTED)
stat(s, 7.4, 1.6, 5.3, "0,6–1,1 mm", "profil burun konturu sapması\n(sağ / sol profil)")
stat(s, 7.4, 3.35, 5.3, "0,93", "ön görünüm siluet IoU\n(yanak–çene bandı)")
stat(s, 7.4, 5.1, 5.3, "≈3 px", "burun landmark hatası\n(1000 px genişlikte)")
s.notes_slide.notes_text_frame.text = (
    "Benzerliği her çalıştırmada kendimiz ölçüyoruz: model, fit edilen kamerayla her girdi açısından render edilip "
    "fotoğrafın üstüne bindiriliyor. Profil burun konturu ortalama 0,6–1,1 mm sapıyor. "
    "Burun ortalama burun değil: kişiye ait landmark, profil silueti ve VGGT derinliğiyle ayrıca ince ayarlanıyor.")

# ------------------------------------------------------------------ 4 doku
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Doku: her bölge tek ve en keskin fotoğraftan")
_d = cv2.imread(str(IMG / "doku_once_sonra.jpg"))
_hh, _ww = _d.shape[:2]
cv2.imwrite(str(IMG / "_doku_once.jpg"), _d[46:, :_ww // 2 - 4])
cv2.imwrite(str(IMG / "_doku_sonra.jpg"), _d[46:, _ww // 2 + 4:])
_r = (_hh - 46) / (_ww // 2 - 4)
for _k, (_f, _lab, _c) in enumerate([("_doku_once.jpg", "Önce: ağırlıklı ortalama", MUTED),
                                     ("_doku_sonra.jpg", "Sonra: tek görüntü + MRF dikiş + optik akış", TEAL)]):
    _y = 1.45 + _k * (0.4 + 7.4 * _r + 0.25)
    text(s, 0.6, _y, 7.6, 0.35, _lab, size=15, bold=True, color=_c)
    picture(s, IMG / _f, 0.6, _y + 0.4, w=7.4, name=f"Doku {_k + 1}")
cards = [("Tek görüntü seçimi", "Texel başına bakış açısı × piksel yoğunluğu en iyi fotoğraf; ağırlıklı ortalama "
          "yok, gözenek ve sakal üst üste binip bulanıklaşmıyor."),
         ("Görünmez dikiş", "Dikiş, iki fotoğrafın aynı göründüğü yere MRF (ICM) ile yerleşir; renk farkı alçak "
          "frekansta eşitlenir."),
         ("Hizalama + çözünürlük", "Fotoğraflar UV'de optik akışla hizalanır; 5,1 texel/mm ≥ fotoğrafın 4,7 px/mm'si, "
          "GLB'de 4:4:4 JPEG.")]
for i, (h_, d) in enumerate(cards):
    y = 1.45 + i * 1.9
    box(s, 8.75, y, 4.0, 1.7, TINT, name=f"Kart {i + 1}")
    text(s, 8.95, y + 0.15, 3.6, 0.4, h_, size=16, bold=True, color=TEAL)
    text(s, 8.95, y + 0.55, 3.6, 1.1, d, size=12, color=INK)
s.notes_slide.notes_text_frame.text = (
    "Fotoğrafları ortalamak bulanıklık ve hayalet kontur yapıyordu. Artık her yüzey noktası tek bir fotoğraftan, "
    "en dik ve en keskin bakandan geliyor. Dikişleri iki fotoğrafın en benzer olduğu yere koyuyoruz. "
    "FLAME'in ticari olmayan doku uzayını kullanmıyoruz; UV açılımı bizim.")

# ------------------------------------------------------------------ 5 araclar
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "12 burun aracı: kaydırıcı değeri modelde birebir")
tools = [("Sırt kemeri", "−4 / +2 mm"), ("Uç çıkıklığı", "±4 mm"), ("Uç kalkıklığı", "±15°"),
         ("Uç genişliği", "−3 / +1 mm"), ("Kanat tabanı genişliği", "−4 / +2 mm"), ("Sırt genişliği", "±2 mm"),
         ("Kök", "±3 mm"), ("Uzunluk", "±5 mm"), ("Kolumella", "±3 mm"), ("Kanat açıklığı", "±2 mm"),
         ("Eğrilik düzeltme", "%0–100"), ("Uç üstü çukurluğu", "±2 mm")]
rows, cols = 7, 4
tb = s.shapes.add_table(rows, cols, Inches(0.6), Inches(1.55), Inches(8.4), Inches(4.9)).table
tb.columns[0].width = Inches(2.7)
tb.columns[1].width = Inches(1.5)
tb.columns[2].width = Inches(2.7)
tb.columns[3].width = Inches(1.5)
hdr = ["Temel araç (24 puan)", "Aralık", "Ek araç (6 puan)", "Aralık"]
for c, h_ in enumerate(hdr):
    cell = tb.cell(0, c)
    cell.text = h_
    cell.fill.solid()
    cell.fill.fore_color.rgb = NAVY
    r = cell.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(14), True, WHITE, BODY
for i in range(6):
    for c, val in enumerate([tools[i][0], tools[i][1], tools[6 + i][0], tools[6 + i][1]]):
        cell = tb.cell(i + 1, c)
        cell.text = val
        cell.fill.solid()
        cell.fill.fore_color.rgb = TINT if i % 2 == 0 else WHITE
        r = cell.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.name, r.font.color.rgb = Pt(14), BODY, INK
        r.font.bold = c in (1, 3)
box(s, 9.4, 1.55, 3.35, 4.9, NAVY, name="Arac test kutusu")
stat(s, 9.7, 1.8, 2.9, "0,000 mm", "kaydırıcı değeri ile modelde\nölçülen fark", color=AMBER, sub=WHITE)
stat(s, 9.7, 3.45, 2.9, "52 / 52", "oturumda yırtılmasız, ters\nüçgensiz, simetrik", color=AMBER, sub=WHITE)
text(s, 9.7, 5.15, 2.9, 1.2, ["Yumuşak geçiş, araç seçilince kamera referans görünüme döner", "Geri al + sıfırla"],
     size=12, color=MINT)
text(s, 0.6, 6.65, 8.4, 0.5, "Otomatik test: iki köşe arası mesafe önce/sonra (tools/test_tools.py)", size=11, color=MUTED)
s.notes_slide.notes_text_frame.text = (
    "Altı temel ve altı ek araç; tarayıcıda köşe tamponunda gerçek zamanlı çalışıyor. "
    "Kaydırıcıda 2 mm yazıyorsa modelde iki referans köşe arası tam 2 mm değişiyor; bunu her oturum için otomatik "
    "test ediyoruz. Eğrilik düzeltme dışında hepsi simetrik.")

# ------------------------------------------------------------------ 6 karsilastirma
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
title(s, "Karşılaştırma ve teslim: önce / sonra aynı kamerada")
picture(s, IMG / "pafta.jpg", 0.6, 1.45, w=12.1, name="Pafta")
chips = ["6 sabit kamera", "Yan yana", "Perde", "Ölçüm çizgileri", "mm fark haritası", "Pafta PNG / PDF",
         "GLB + changes.json", "Kişi 1 → 2 → 3 kuyruk"]
for i, c in enumerate(chips):
    x = 0.6 + (i % 4) * 3.05
    y = 5.2 + (i // 4) * 0.85
    box(s, x, y, 2.85, 0.65, TINT, name=f"Ozellik {i + 1}")
    text(s, x, y, 2.85, 0.65, c, size=15, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
s.notes_slide.notes_text_frame.text = (
    "Karşılaştırma: aynı kamerada yan yana ve perde, ölçüm çizgileri ve milimetre fark haritası. "
    "Pafta altı görünümü ve ölçümleri tek sayfada veriyor; düzenlenmemiş GLB ve değişiklik listesi changes.json "
    "olarak dışa aktarılıyor. Üç kişi tek tıkla sırayla işleniyor.")

# ------------------------------------------------------------------ 7 sinirlar
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
title(s, "Dürüst sınırlar ve lisanslar", color=WHITE)
lim = [("Ölçek", "Mutlak ölçek göz bebekleri arası ~63 mm varsayımıyla (±%8)."),
       ("Görünmeyen bölgeler", "Çene altı ve kafa arkası fotoğrafta yok: dolgu. Baş silueti IoU 0,85–0,90."),
       ("Burun deliği", "Geometri FLAME'den; delik konumu kaybı yazıldı (34 → 13 px) ama araç testini "
        "Kişi 2'de bozduğu için kapalı."),
       ("Tıbbi değil", "Simülasyon ve iletişim aracıdır; klinik ölçüm iddiası yoktur.")]
for i, (h_, d) in enumerate(lim):
    y = 1.55 + i * 1.3
    circle_num(s, 0.6, y + 0.05, 0.5, i + 1, fill=AMBER, fg=NAVY)
    text(s, 1.35, y, 6.2, 0.4, h_, size=17, bold=True, color=WHITE)
    text(s, 1.35, y + 0.42, 6.2, 0.8, d, size=13, color=MINT)
box(s, 8.0, 1.55, 4.75, 4.6, RGBColor(0x12, 0x45, 0x55), name="Lisans kutusu")
text(s, 8.3, 1.75, 4.2, 0.45, "Lisanslar (README)", size=17, bold=True, color=WHITE)
text(s, 8.3, 2.3, 4.2, 4.3, [
    [("FLAME 2023 Open ", {"bold": True, "color": WHITE}), ("CC-BY-4.0", {"color": MINT})],
    [("MediaPipe ", {"bold": True, "color": WHITE}), ("Apache 2.0", {"color": MINT})],
    [("Three.js, xatlas ", {"bold": True, "color": WHITE}), ("MIT", {"color": MINT})],
    [("UV açılımı ", {"bold": True, "color": WHITE}), ("bize ait", {"color": MINT})],
    [("VGGT-1B ağırlığı ", {"bold": True, "color": WHITE}), ("ticari değil (işaretli)", {"color": AMBER, "bold": True})],
    [("FLAME doku uzayı ", {"bold": True, "color": WHITE}), ("kullanılmıyor (NC)", {"color": AMBER})],
    [("Fotoğraflar ", {"bold": True, "color": WHITE}), ("dışarı gitmez — KVKK", {"color": MINT})],
], size=17)
s.notes_slide.notes_text_frame.text = (
    "Sınırlarımızı açıkça söylüyoruz: ölçek göz bebekleri arası varsayımına dayanıyor, görünmeyen bölgeler dolgu. "
    "Ticari olmayan tek bileşen VGGT ağırlığı ve README'de işaretli; FLAME'in ticari olmayan doku uzayını "
    "hiç kullanmadık. Teşekkürler — canlı demoya geçiyoruz.")

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(str(OUT))
print(OUT)
